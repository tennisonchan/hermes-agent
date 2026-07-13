from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from hermes_constants import get_hermes_home

from .models import (
    CandidateItem,
    MeetingPacket,
    PlannedLinearIssue,
    ReviewItem,
    SinkWrite,
    SourceRecordingRef,
    SourceRef,
)


SCHEMA_VERSION = 4


class IntelligenceLedger:
    def __init__(self, path: Path | None = None):
        self.path = path or (get_hermes_home() / "intelligence" / "ledger.sqlite")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA busy_timeout = 5000")
        self._init_schema()

    def close(self) -> None:
        self.conn.close()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS meta (
              key TEXT PRIMARY KEY,
              value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS source_recordings (
              meeting_key TEXT PRIMARY KEY,
              provider TEXT NOT NULL,
              external_id TEXT NOT NULL,
              content_hash TEXT NOT NULL,
              duplicate_group_key TEXT,
              title TEXT,
              source_url TEXT,
              interpreted_at TEXT,
              status TEXT NOT NULL DEFAULT 'seen',
              UNIQUE(provider, external_id)
            );
            CREATE TABLE IF NOT EXISTS candidate_items (
              candidate_key TEXT NOT NULL,
              meeting_key TEXT NOT NULL,
              content_hash TEXT NOT NULL,
              stable_id TEXT,
              kind TEXT NOT NULL,
              title TEXT NOT NULL,
              summary TEXT NOT NULL,
              reason TEXT NOT NULL,
              confidence TEXT NOT NULL,
              sensitivity TEXT NOT NULL,
              source_refs_json TEXT NOT NULL,
              created_at TEXT NOT NULL,
              PRIMARY KEY(meeting_key, candidate_key)
            );
            CREATE TABLE IF NOT EXISTS sink_writes (
              sink TEXT NOT NULL,
              candidate_key TEXT NOT NULL,
              external_id TEXT NOT NULL,
              external_url TEXT,
              status TEXT NOT NULL,
              created_at TEXT NOT NULL,
              PRIMARY KEY(sink, candidate_key)
            );
            CREATE TABLE IF NOT EXISTS review_items (
              candidate_key TEXT PRIMARY KEY,
              plan_json TEXT NOT NULL,
              status TEXT NOT NULL,
              external_id TEXT,
              external_url TEXT,
              created_at TEXT NOT NULL,
              updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS observed_source_refs (
              provider TEXT NOT NULL,
              external_id TEXT NOT NULL,
              observed_at TEXT NOT NULL,
              PRIMARY KEY(provider, external_id)
            );
            CREATE TABLE IF NOT EXISTS source_poll_state (
              provider TEXT PRIMARY KEY,
              initialized_at TEXT NOT NULL
            );
            """
        )
        self.conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES('schema_version', ?)",
            (str(SCHEMA_VERSION),),
        )
        self._migrate_candidate_items_primary_key()
        self.conn.commit()

    def source_poll_initialized(self, provider: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM source_poll_state WHERE provider = ?",
            (provider,),
        ).fetchone()
        return row is not None

    def initialize_source_poll(self, provider: str, refs: list[SourceRecordingRef]) -> None:
        now = _now()
        with self.conn:
            for ref in refs:
                self.conn.execute(
                    """
                    INSERT OR IGNORE INTO observed_source_refs(provider, external_id, observed_at)
                    VALUES (?, ?, ?)
                    """,
                    (provider, ref.external_id, now),
                )
            self.conn.execute(
                """
                INSERT OR IGNORE INTO source_poll_state(provider, initialized_at)
                VALUES (?, ?)
                """,
                (provider, now),
            )

    def source_ref_observed(self, ref: SourceRecordingRef) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM observed_source_refs WHERE provider = ? AND external_id = ?",
            (ref.provider, ref.external_id),
        ).fetchone()
        return row is not None

    def mark_source_ref_observed(self, ref: SourceRecordingRef) -> None:
        self.conn.execute(
            """
            INSERT OR IGNORE INTO observed_source_refs(provider, external_id, observed_at)
            VALUES (?, ?, ?)
            """,
            (ref.provider, ref.external_id, _now()),
        )
        self.conn.commit()

    def _migrate_candidate_items_primary_key(self) -> None:
        rows = self.conn.execute("PRAGMA table_info(candidate_items)").fetchall()
        pk_columns = [row["name"] for row in sorted(rows, key=lambda row: row["pk"]) if row["pk"]]
        if pk_columns != ["candidate_key"]:
            return
        self.conn.executescript(
            """
            ALTER TABLE candidate_items RENAME TO candidate_items_v1;
            CREATE TABLE candidate_items (
              candidate_key TEXT NOT NULL,
              meeting_key TEXT NOT NULL,
              content_hash TEXT NOT NULL,
              stable_id TEXT,
              kind TEXT NOT NULL,
              title TEXT NOT NULL,
              summary TEXT NOT NULL,
              reason TEXT NOT NULL,
              confidence TEXT NOT NULL,
              sensitivity TEXT NOT NULL,
              source_refs_json TEXT NOT NULL,
              created_at TEXT NOT NULL,
              PRIMARY KEY(meeting_key, candidate_key)
            );
            INSERT OR IGNORE INTO candidate_items(
              candidate_key, meeting_key, content_hash, stable_id, kind, title, summary,
              reason, confidence, sensitivity, source_refs_json, created_at
            )
            SELECT
              candidate_key, meeting_key, content_hash, stable_id, kind, title, summary,
              reason, confidence, sensitivity, source_refs_json, created_at
            FROM candidate_items_v1;
            DROP TABLE candidate_items_v1;
            """
        )

    def record_packet(self, packet: MeetingPacket) -> None:
        self.conn.execute(
            """
            INSERT INTO source_recordings(
              meeting_key, provider, external_id, content_hash, duplicate_group_key, title, source_url, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'seen')
            ON CONFLICT(meeting_key) DO UPDATE SET
              interpreted_at=CASE
                WHEN source_recordings.content_hash = excluded.content_hash THEN source_recordings.interpreted_at
                ELSE NULL
              END,
              status=CASE
                WHEN source_recordings.content_hash = excluded.content_hash THEN source_recordings.status
                ELSE 'seen'
              END,
              content_hash=excluded.content_hash,
              duplicate_group_key=excluded.duplicate_group_key,
              title=excluded.title,
              source_url=excluded.source_url
            """,
            (
                packet.meeting_key,
                packet.provider,
                packet.external_id,
                packet.content_hash,
                packet.duplicate_group_key,
                packet.title,
                packet.source_url,
            ),
        )
        self.conn.commit()

    def has_completed_interpretation(self, packet: MeetingPacket) -> bool:
        row = self.conn.execute(
            """
            SELECT interpreted_at FROM source_recordings
            WHERE meeting_key = ? AND content_hash = ? AND interpreted_at IS NOT NULL
            """,
            (packet.meeting_key, packet.content_hash),
        ).fetchone()
        return row is not None

    def candidates_for_packet(self, packet: MeetingPacket) -> list[CandidateItem]:
        rows = self.conn.execute(
            """
            SELECT * FROM candidate_items
            WHERE meeting_key = ? AND content_hash = ?
            ORDER BY created_at, candidate_key
            """,
            (packet.meeting_key, packet.content_hash),
        ).fetchall()
        return [_candidate_from_row(row) for row in rows]

    def record_candidates(self, packet: MeetingPacket, keyed_candidates: list[tuple[str, CandidateItem]]) -> None:
        now = _now()
        with self.conn:
            for candidate_key, candidate in keyed_candidates:
                self.conn.execute(
                    """
                    INSERT INTO candidate_items(
                      candidate_key, meeting_key, content_hash, stable_id, kind, title, summary,
                      reason, confidence, sensitivity, source_refs_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(meeting_key, candidate_key) DO UPDATE SET
                      content_hash=excluded.content_hash,
                      stable_id=excluded.stable_id,
                      kind=excluded.kind,
                      title=excluded.title,
                      summary=excluded.summary,
                      reason=excluded.reason,
                      confidence=excluded.confidence,
                      sensitivity=excluded.sensitivity,
                      source_refs_json=excluded.source_refs_json,
                      created_at=excluded.created_at
                    """,
                    (
                        candidate_key,
                        packet.meeting_key,
                        packet.content_hash,
                        candidate.stable_id,
                        candidate.kind,
                        candidate.title,
                        candidate.summary,
                        candidate.reason,
                        candidate.confidence,
                        candidate.sensitivity,
                        json.dumps([asdict(ref) for ref in candidate.source_refs], sort_keys=True),
                        now,
                    ),
                )
            self.conn.execute(
                """
                UPDATE source_recordings
                SET interpreted_at = ?, status = 'interpreted'
                WHERE meeting_key = ? AND content_hash = ?
                """,
                (now, packet.meeting_key, packet.content_hash),
            )

    def sink_write_for(self, sink: str, candidate_key: str) -> SinkWrite | None:
        row = self.conn.execute(
            "SELECT * FROM sink_writes WHERE sink = ? AND candidate_key = ?",
            (sink, candidate_key),
        ).fetchone()
        if row is None:
            return None
        return _sink_write_from_row(row)

    def claim_review_creation(self, candidate_key: str) -> SinkWrite | None:
        """Atomically claim a pending review before making the external Linear call."""
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            existing = self.conn.execute(
                "SELECT * FROM sink_writes WHERE sink = 'linear' AND candidate_key = ?",
                (candidate_key,),
            ).fetchone()
            if existing is not None:
                self.conn.commit()
                return _sink_write_from_row(existing)
            row = self.conn.execute(
                "SELECT status FROM review_items WHERE candidate_key = ?",
                (candidate_key,),
            ).fetchone()
            if row is None:
                raise RuntimeError(f"Slack review item not found: {candidate_key}")
            status = row["status"]
            if status == "creating":
                raise RuntimeError(f"Slack review item is being created: {candidate_key}")
            if status == "rejected":
                raise RuntimeError(f"Slack review item was rejected: {candidate_key}")
            if status != "pending":
                raise RuntimeError(f"Slack review item is {status}: {candidate_key}")
            self.conn.execute(
                "UPDATE review_items SET status = 'creating', updated_at = ? WHERE candidate_key = ?",
                (_now(), candidate_key),
            )
            self.conn.commit()
            return None
        except Exception:
            self.conn.rollback()
            raise

    def release_review_creation(self, candidate_key: str) -> None:
        self.conn.execute(
            """
            UPDATE review_items SET status = 'pending', updated_at = ?
            WHERE candidate_key = ? AND status = 'creating'
            """,
            (_now(), candidate_key),
        )
        self.conn.commit()

    def record_sink_write(self, write: SinkWrite) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO sink_writes(sink, candidate_key, external_id, external_url, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (write.sink, write.candidate_key, write.external_id, write.external_url, write.status, _now()),
        )
        self.conn.commit()

    def review_item_for(self, candidate_key: str) -> ReviewItem | None:
        row = self.conn.execute(
            "SELECT * FROM review_items WHERE candidate_key = ?",
            (candidate_key,),
        ).fetchone()
        if row is None:
            return None
        return _review_from_row(row)

    def record_review_item(self, plan: PlannedLinearIssue, write: SinkWrite, *, status: str = "pending") -> None:
        now = _now()
        self.conn.execute(
            """
            INSERT INTO review_items(
              candidate_key, plan_json, status, external_id, external_url, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(candidate_key) DO UPDATE SET
              plan_json=excluded.plan_json,
              status=CASE
                WHEN review_items.status = 'created' THEN review_items.status
                ELSE excluded.status
              END,
              external_id=CASE
                WHEN review_items.status = 'created' THEN review_items.external_id
                ELSE excluded.external_id
              END,
              external_url=CASE
                WHEN review_items.status = 'created' THEN review_items.external_url
                ELSE excluded.external_url
              END,
              updated_at=excluded.updated_at
            """,
            (
                plan.candidate_key,
                json.dumps(asdict(plan), sort_keys=True),
                status,
                write.external_id,
                write.external_url,
                now,
                now,
            ),
        )
        self.conn.commit()

    def mark_review_created(self, candidate_key: str, write: SinkWrite) -> None:
        self.conn.execute(
            """
            UPDATE review_items
            SET status = 'created',
                external_id = ?,
                external_url = ?,
                updated_at = ?
            WHERE candidate_key = ?
            """,
            (write.external_id, write.external_url, _now(), candidate_key),
        )
        self.conn.commit()

    def mark_review_rejected(self, candidate_key: str) -> ReviewItem:
        review = self.review_item_for(candidate_key)
        if review is None:
            raise RuntimeError(f"Slack review item not found: {candidate_key}")
        if review.status == "created":
            raise RuntimeError(f"Slack review item already created: {candidate_key}")
        if review.status == "creating":
            raise RuntimeError(f"Slack review item is being created: {candidate_key}")
        if review.status == "rejected":
            return review
        self.conn.execute(
            "UPDATE review_items SET status = 'rejected', updated_at = ? WHERE candidate_key = ?",
            (_now(), candidate_key),
        )
        self.conn.commit()
        return self.review_item_for(candidate_key)

    def update_review_plan(self, plan: PlannedLinearIssue) -> ReviewItem:
        review = self.review_item_for(plan.candidate_key)
        if review is None:
            raise RuntimeError(f"Slack review item not found: {plan.candidate_key}")
        if review.status != "pending":
            raise RuntimeError(f"Slack review item is {review.status}: {plan.candidate_key}")
        self.conn.execute(
            "UPDATE review_items SET plan_json = ?, updated_at = ? WHERE candidate_key = ?",
            (json.dumps(asdict(plan), sort_keys=True), _now(), plan.candidate_key),
        )
        self.conn.commit()
        return self.review_item_for(plan.candidate_key)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sink_write_from_row(row: sqlite3.Row) -> SinkWrite:
    return SinkWrite(
        sink=row["sink"],
        candidate_key=row["candidate_key"],
        external_id=row["external_id"],
        external_url=row["external_url"],
        status=row["status"],
    )


def _candidate_from_row(row: sqlite3.Row) -> CandidateItem:
    refs = []
    for item in json.loads(row["source_refs_json"] or "[]"):
        refs.append(
            SourceRef(
                provider=item.get("provider", ""),
                external_id=item.get("external_id", ""),
                timestamp=item.get("timestamp"),
                span=item.get("span"),
                url=item.get("url"),
            )
        )
    return CandidateItem(
        kind=row["kind"],
        title=row["title"],
        summary=row["summary"],
        reason=row["reason"],
        source_refs=tuple(refs),
        confidence=row["confidence"],
        sensitivity=row["sensitivity"],
        stable_id=row["stable_id"],
    )


def _candidate_from_payload(payload: dict) -> CandidateItem:
    refs = []
    for item in payload.get("source_refs") or ():
        refs.append(
            SourceRef(
                provider=item.get("provider", ""),
                external_id=item.get("external_id", ""),
                timestamp=item.get("timestamp"),
                span=item.get("span"),
                url=item.get("url"),
            )
        )
    return CandidateItem(
        kind=payload["kind"],
        title=payload["title"],
        summary=payload["summary"],
        reason=payload["reason"],
        source_refs=tuple(refs),
        confidence=payload.get("confidence", "medium"),
        sensitivity=payload.get("sensitivity", "normal"),
        stable_id=payload.get("stable_id"),
    )


def _plan_from_payload(payload: dict) -> PlannedLinearIssue:
    return PlannedLinearIssue(
        candidate_key=payload["candidate_key"],
        title=payload["title"],
        body=payload["body"],
        labels=tuple(payload.get("labels") or ()),
        candidate=_candidate_from_payload(payload["candidate"]),
        source_provider=payload.get("source_provider", ""),
        source_external_id=payload.get("source_external_id", ""),
        meeting_title=payload.get("meeting_title", ""),
        source_url=payload.get("source_url"),
    )


def _review_from_row(row: sqlite3.Row) -> ReviewItem:
    return ReviewItem(
        candidate_key=row["candidate_key"],
        plan=_plan_from_payload(json.loads(row["plan_json"])),
        status=row["status"],
        external_id=row["external_id"],
        external_url=row["external_url"],
    )
