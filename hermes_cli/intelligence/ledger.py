from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from hermes_constants import get_hermes_home

from .models import (
    CandidateItem,
    MeetingPacket,
    MeetingParticipant,
    PlannedLinearIssue,
    ReviewItem,
    SinkWrite,
    SourceRecordingRef,
    SourceRef,
)
from .security import (
    candidate_contains_obvious_secret,
    contains_obvious_secret,
    planned_issue_contains_obvious_secret,
)


SCHEMA_VERSION = 6


@dataclass(frozen=True)
class UnsafeLedgerContent:
    source_meeting_keys: tuple[str, ...]
    candidate_rows: tuple[tuple[str, str, int, str], ...]
    review_keys: tuple[str, ...]
    sink_keys: tuple[tuple[str, str], ...]
    observed_refs: tuple[tuple[str, str], ...]
    external_artifacts: tuple[SinkWrite, ...]

    @property
    def found(self) -> bool:
        return bool(
            self.source_meeting_keys
            or self.candidate_rows
            or self.review_keys
            or self.sink_keys
            or self.observed_refs
        )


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
            PRAGMA secure_delete=ON;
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
              interpretation_version INTEGER NOT NULL DEFAULT 0,
              status TEXT NOT NULL DEFAULT 'seen',
              UNIQUE(provider, external_id)
            );
            CREATE TABLE IF NOT EXISTS candidate_items (
              candidate_key TEXT NOT NULL,
              meeting_key TEXT NOT NULL,
              content_hash TEXT NOT NULL,
              interpretation_version INTEGER NOT NULL,
              stable_id TEXT,
              kind TEXT NOT NULL,
              title TEXT NOT NULL,
              summary TEXT NOT NULL,
              reason TEXT NOT NULL,
              confidence TEXT NOT NULL,
              sensitivity TEXT NOT NULL,
              source_refs_json TEXT NOT NULL,
              created_at TEXT NOT NULL,
              PRIMARY KEY(meeting_key, content_hash, interpretation_version, candidate_key)
            );
            CREATE TABLE IF NOT EXISTS sink_writes (
              sink TEXT NOT NULL,
              candidate_key TEXT NOT NULL,
              meeting_key TEXT,
              content_hash TEXT,
              interpretation_version INTEGER,
              external_id TEXT NOT NULL,
              external_url TEXT,
              status TEXT NOT NULL,
              created_at TEXT NOT NULL,
              PRIMARY KEY(sink, candidate_key)
            );
            CREATE TABLE IF NOT EXISTS review_items (
              candidate_key TEXT PRIMARY KEY,
              meeting_key TEXT,
              content_hash TEXT,
              interpretation_version INTEGER,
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
        self._migrate_source_recording_version()
        self.conn.commit()
        self._migrate_candidate_items_primary_key()
        self._migrate_artifact_lineage()
        self.conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES('schema_version', ?)",
            (str(SCHEMA_VERSION),),
        )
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
                if contains_obvious_secret(provider, ref.provider, ref.external_id):
                    raise ValueError("source reference contains credential or secret material")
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
        if contains_obvious_secret(ref.provider, ref.external_id):
            raise ValueError("source reference contains credential or secret material")
        self.conn.execute(
            """
            INSERT OR IGNORE INTO observed_source_refs(provider, external_id, observed_at)
            VALUES (?, ?, ?)
            """,
            (ref.provider, ref.external_id, _now()),
        )
        self.conn.commit()

    def find_unsafe_content(self, is_unsafe: Callable[..., bool]) -> UnsafeLedgerContent:
        """Locate legacy secret-bearing rows without mutating their audit pointers."""
        source_meeting_keys: set[str] = set()
        candidate_rows: set[tuple[str, str, int, str]] = set()
        review_keys: set[str] = set()
        sink_keys: set[tuple[str, str]] = set()
        observed_refs: set[tuple[str, str]] = set()

        for row in self.conn.execute(
            "SELECT meeting_key, provider, external_id, title, source_url FROM source_recordings"
        ).fetchall():
            if is_unsafe(
                row["meeting_key"], row["provider"], row["external_id"], row["title"], row["source_url"]
            ):
                source_meeting_keys.add(str(row["meeting_key"]))

        for row in self.conn.execute(
            """
            SELECT meeting_key, content_hash, interpretation_version, candidate_key,
                   stable_id, kind, title, summary, reason, confidence, sensitivity,
                   source_refs_json, created_at
            FROM candidate_items
            """
        ).fetchall():
            linked_to_unsafe_source = str(row["meeting_key"]) in source_meeting_keys
            if linked_to_unsafe_source or is_unsafe(*tuple(row)):
                candidate_rows.add(
                    (
                        str(row["meeting_key"]),
                        str(row["content_hash"]),
                        int(row["interpretation_version"]),
                        str(row["candidate_key"]),
                    )
                )

        unsafe_lineages = {(row[0], row[1], row[2]) for row in candidate_rows}

        review_rows = self.conn.execute(
            """
            SELECT candidate_key, meeting_key, content_hash, interpretation_version,
                   plan_json, external_id, external_url
            FROM review_items
            """
        ).fetchall()
        unsafe_review_lineages: dict[str, tuple[str, str, int] | None] = {}
        for row in review_rows:
            lineage = _lineage_from_row(row)
            if is_unsafe(*tuple(row)) or (lineage is not None and lineage in unsafe_lineages):
                key = str(row["candidate_key"])
                review_keys.add(key)
                unsafe_review_lineages[key] = lineage

        sink_rows = self.conn.execute(
            """
            SELECT sink, candidate_key, meeting_key, content_hash, interpretation_version,
                   external_id, external_url, status
            FROM sink_writes
            """
        ).fetchall()
        for row in sink_rows:
            key = str(row["candidate_key"])
            lineage = _lineage_from_row(row)
            review_lineage = unsafe_review_lineages.get(key)
            linked_to_unsafe_review = key in unsafe_review_lineages and (
                lineage == review_lineage or lineage is None or review_lineage is None
            )
            if (
                is_unsafe(*tuple(row))
                or (lineage is not None and lineage in unsafe_lineages)
                or linked_to_unsafe_review
            ):
                sink_keys.add((str(row["sink"]), key))

        for row in self.conn.execute("SELECT provider, external_id FROM observed_source_refs").fetchall():
            if is_unsafe(row["provider"], row["external_id"]):
                observed_refs.add((str(row["provider"]), str(row["external_id"])))

        external_artifacts: dict[tuple[str, str, str], SinkWrite] = {}
        for row in sink_rows:
            if (str(row["sink"]), str(row["candidate_key"])) not in sink_keys:
                continue
            write = _sink_write_from_row(row)
            external_artifacts[(write.sink, write.candidate_key, write.external_id)] = write
        for row in review_rows:
            key = str(row["candidate_key"])
            external_id = str(row["external_id"] or "")
            if key not in review_keys or not external_id:
                continue
            write = SinkWrite("slack_review", key, external_id, row["external_url"], "existing")
            external_artifacts[(write.sink, write.candidate_key, write.external_id)] = write

        return UnsafeLedgerContent(
            source_meeting_keys=tuple(sorted(source_meeting_keys)),
            candidate_rows=tuple(sorted(candidate_rows)),
            review_keys=tuple(sorted(review_keys)),
            sink_keys=tuple(sorted(sink_keys)),
            observed_refs=tuple(sorted(observed_refs)),
            external_artifacts=tuple(external_artifacts[key] for key in sorted(external_artifacts)),
        )

    def secure_purge_unsafe_content(self, unsafe: UnsafeLedgerContent) -> None:
        """Physically scrub confirmed-remediated legacy content and its WAL traces."""
        if not unsafe.found:
            return
        current_interpretations: dict[str, tuple[str, int]] = {}
        for meeting_key in {row[0] for row in unsafe.candidate_rows}:
            row = self.conn.execute(
                """
                SELECT content_hash, interpretation_version
                FROM source_recordings WHERE meeting_key = ?
                """,
                (meeting_key,),
            ).fetchone()
            if row is not None:
                current_interpretations[meeting_key] = (
                    str(row["content_hash"]),
                    int(row["interpretation_version"]),
                )
        contaminated_current_meetings = {
            meeting_key
            for meeting_key, content_hash, version, _candidate_key in unsafe.candidate_rows
            if current_interpretations.get(meeting_key) == (content_hash, version)
        }
        self.conn.execute("PRAGMA secure_delete=ON")
        with self.conn:
            for meeting_key, content_hash, version, candidate_key in unsafe.candidate_rows:
                self.conn.execute(
                    """
                    DELETE FROM candidate_items
                    WHERE meeting_key = ? AND content_hash = ?
                      AND interpretation_version = ? AND candidate_key = ?
                    """,
                    (meeting_key, content_hash, version, candidate_key),
                )
            for key in unsafe.review_keys:
                self.conn.execute("DELETE FROM review_items WHERE candidate_key = ?", (key,))
            for sink, key in unsafe.sink_keys:
                self.conn.execute(
                    "DELETE FROM sink_writes WHERE sink = ? AND candidate_key = ?",
                    (sink, key),
                )
            for meeting_key in unsafe.source_meeting_keys:
                self.conn.execute("DELETE FROM source_recordings WHERE meeting_key = ?", (meeting_key,))
            for provider, external_id in unsafe.observed_refs:
                self.conn.execute(
                    "DELETE FROM observed_source_refs WHERE provider = ? AND external_id = ?",
                    (provider, external_id),
                )
            for meeting_key in contaminated_current_meetings - set(unsafe.source_meeting_keys):
                self.conn.execute(
                    """
                    UPDATE source_recordings
                    SET interpretation_version = 0,
                        interpreted_at = NULL,
                        status = 'seen'
                    WHERE meeting_key = ?
                    """,
                    (meeting_key,),
                )

        checkpoint = self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        if checkpoint and int(checkpoint[0]) != 0:
            raise RuntimeError("intelligence ledger WAL checkpoint remained busy during secure purge")
        self.conn.execute("VACUUM")
        checkpoint = self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        if checkpoint and int(checkpoint[0]) != 0:
            raise RuntimeError("intelligence ledger WAL checkpoint remained busy after secure purge")

    def _migrate_source_recording_version(self) -> None:
        columns = {row["name"] for row in self.conn.execute("PRAGMA table_info(source_recordings)").fetchall()}
        if "interpretation_version" not in columns:
            self.conn.execute(
                "ALTER TABLE source_recordings ADD COLUMN interpretation_version INTEGER NOT NULL DEFAULT 0"
            )
        self.conn.execute(
            """
            UPDATE source_recordings
            SET interpretation_version = 1
            WHERE interpreted_at IS NOT NULL AND interpretation_version = 0
            """
        )

    def _migrate_candidate_items_primary_key(self) -> None:
        target_pk = ["meeting_key", "content_hash", "interpretation_version", "candidate_key"]
        legacy_exists = self._table_exists("candidate_items_legacy")
        if not legacy_exists and self._primary_key_columns("candidate_items") == target_pk:
            return
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            if not legacy_exists:
                self.conn.execute("ALTER TABLE candidate_items RENAME TO candidate_items_legacy")
            elif self._primary_key_columns("candidate_items") != target_pk:
                raise RuntimeError("interrupted candidate migration has an invalid target table")
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS candidate_items (
                  candidate_key TEXT NOT NULL,
                  meeting_key TEXT NOT NULL,
                  content_hash TEXT NOT NULL,
                  interpretation_version INTEGER NOT NULL,
                  stable_id TEXT,
                  kind TEXT NOT NULL,
                  title TEXT NOT NULL,
                  summary TEXT NOT NULL,
                  reason TEXT NOT NULL,
                  confidence TEXT NOT NULL,
                  sensitivity TEXT NOT NULL,
                  source_refs_json TEXT NOT NULL,
                  created_at TEXT NOT NULL,
                  PRIMARY KEY(meeting_key, content_hash, interpretation_version, candidate_key)
                )
                """
            )
            legacy_columns = {
                row["name"]
                for row in self.conn.execute("PRAGMA table_info(candidate_items_legacy)").fetchall()
            }
            version_expression = "interpretation_version" if "interpretation_version" in legacy_columns else "1"
            self.conn.execute(
                f"""
                INSERT OR IGNORE INTO candidate_items(
                  candidate_key, meeting_key, content_hash, interpretation_version, stable_id, kind, title,
                  summary, reason, confidence, sensitivity, source_refs_json, created_at
                )
                SELECT candidate_key, meeting_key, content_hash, {version_expression}, stable_id, kind, title,
                       summary, reason, confidence, sensitivity, source_refs_json, created_at
                FROM candidate_items_legacy
                """
            )
            missing = self.conn.execute(
                f"""
                SELECT COUNT(*)
                FROM candidate_items_legacy AS legacy
                LEFT JOIN candidate_items AS current
                  ON current.meeting_key = legacy.meeting_key
                 AND current.content_hash = legacy.content_hash
                 AND current.interpretation_version = {('legacy.interpretation_version' if 'interpretation_version' in legacy_columns else '1')}
                 AND current.candidate_key = legacy.candidate_key
                WHERE current.candidate_key IS NULL
                """
            ).fetchone()[0]
            if missing:
                raise RuntimeError(f"candidate migration validation failed for {missing} row(s)")
            self.conn.execute("DROP TABLE candidate_items_legacy")
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise

    def _migrate_artifact_lineage(self) -> None:
        for table in ("sink_writes", "review_items"):
            columns = {row["name"] for row in self.conn.execute(f"PRAGMA table_info({table})").fetchall()}
            if "meeting_key" not in columns:
                self.conn.execute(f"ALTER TABLE {table} ADD COLUMN meeting_key TEXT")
            if "content_hash" not in columns:
                self.conn.execute(f"ALTER TABLE {table} ADD COLUMN content_hash TEXT")
            if "interpretation_version" not in columns:
                self.conn.execute(f"ALTER TABLE {table} ADD COLUMN interpretation_version INTEGER")

    def _table_exists(self, table: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (table,),
        ).fetchone()
        return row is not None

    def _primary_key_columns(self, table: str) -> list[str]:
        rows = self.conn.execute(f"PRAGMA table_info({table})").fetchall()
        return [row["name"] for row in sorted(rows, key=lambda row: row["pk"]) if row["pk"]]

    def _candidate_lineage(self, candidate_key: str) -> tuple[str, str, int] | None:
        row = self.conn.execute(
            """
            SELECT candidate_items.meeting_key, candidate_items.content_hash,
                   candidate_items.interpretation_version
            FROM candidate_items
            JOIN source_recordings
              ON source_recordings.meeting_key = candidate_items.meeting_key
             AND source_recordings.content_hash = candidate_items.content_hash
             AND source_recordings.interpretation_version = candidate_items.interpretation_version
            WHERE candidate_items.candidate_key = ?
            ORDER BY candidate_items.created_at DESC
            LIMIT 1
            """,
            (candidate_key,),
        ).fetchone()
        if row is None:
            row = self.conn.execute(
                """
                SELECT meeting_key, content_hash, interpretation_version
                FROM candidate_items WHERE candidate_key = ?
                ORDER BY interpretation_version DESC, created_at DESC
                LIMIT 1
                """,
                (candidate_key,),
            ).fetchone()
        return _lineage_from_row(row) if row is not None else None

    def _artifact_lineage(self, candidate_key: str) -> tuple[str, str, int] | None:
        row = self.conn.execute(
            """
            SELECT meeting_key, content_hash, interpretation_version
            FROM review_items WHERE candidate_key = ?
            """,
            (candidate_key,),
        ).fetchone()
        lineage = _lineage_from_row(row) if row is not None else None
        return lineage or self._candidate_lineage(candidate_key)

    def record_packet(self, packet: MeetingPacket) -> None:
        if contains_obvious_secret(packet.provider, packet.external_id, packet.title, packet.source_url):
            raise ValueError("meeting packet metadata contains credential or secret material")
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
              interpretation_version=CASE
                WHEN source_recordings.content_hash = excluded.content_hash
                  THEN source_recordings.interpretation_version
                ELSE 0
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
            SELECT candidate_items.* FROM candidate_items
            JOIN source_recordings
              ON source_recordings.meeting_key = candidate_items.meeting_key
             AND source_recordings.content_hash = candidate_items.content_hash
             AND source_recordings.interpretation_version = candidate_items.interpretation_version
            WHERE candidate_items.meeting_key = ? AND candidate_items.content_hash = ?
            ORDER BY created_at, candidate_key
            """,
            (packet.meeting_key, packet.content_hash),
        ).fetchall()
        return [_candidate_from_row(row) for row in rows]

    def record_candidates(self, packet: MeetingPacket, keyed_candidates: list[tuple[str, CandidateItem]]) -> None:
        if any(candidate_contains_obvious_secret(packet, candidate) for _, candidate in keyed_candidates):
            raise ValueError("candidate contains credential or secret material")
        now = _now()
        with self.conn:
            version_row = self.conn.execute(
                """
                SELECT COALESCE(MAX(interpretation_version), 0) AS version
                FROM candidate_items
                WHERE meeting_key = ? AND content_hash = ?
                """,
                (packet.meeting_key, packet.content_hash),
            ).fetchone()
            interpretation_version = int(version_row["version"] or 0) + 1
            for candidate_key, candidate in keyed_candidates:
                self.conn.execute(
                    """
                    INSERT INTO candidate_items(
                      candidate_key, meeting_key, content_hash, interpretation_version, stable_id, kind, title, summary,
                      reason, confidence, sensitivity, source_refs_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(meeting_key, content_hash, interpretation_version, candidate_key) DO UPDATE SET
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
                        interpretation_version,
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
                SET interpreted_at = ?, interpretation_version = ?, status = 'interpreted'
                WHERE meeting_key = ? AND content_hash = ?
                """,
                (now, interpretation_version, packet.meeting_key, packet.content_hash),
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
        if contains_obvious_secret(
            write.sink,
            write.candidate_key,
            write.external_id,
            write.external_url,
            write.status,
        ):
            raise ValueError("sink write contains credential or secret material")
        lineage = self._artifact_lineage(write.candidate_key)
        meeting_key, content_hash, interpretation_version = lineage or (None, None, None)
        self.conn.execute(
            """
            INSERT INTO sink_writes(
              sink, candidate_key, meeting_key, content_hash, interpretation_version,
              external_id, external_url, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(sink, candidate_key) DO UPDATE SET
              meeting_key=COALESCE(sink_writes.meeting_key, excluded.meeting_key),
              content_hash=COALESCE(sink_writes.content_hash, excluded.content_hash),
              interpretation_version=COALESCE(
                sink_writes.interpretation_version, excluded.interpretation_version
              ),
              external_id=excluded.external_id,
              external_url=excluded.external_url,
              status=excluded.status,
              created_at=excluded.created_at
            """,
            (
                write.sink,
                write.candidate_key,
                meeting_key,
                content_hash,
                interpretation_version,
                write.external_id,
                write.external_url,
                write.status,
                _now(),
            ),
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
        if planned_issue_contains_obvious_secret(plan) or contains_obvious_secret(status):
            raise ValueError("review plan contains credential or secret material")
        now = _now()
        lineage = self._candidate_lineage(plan.candidate_key)
        meeting_key, content_hash, interpretation_version = lineage or (None, None, None)
        self.conn.execute(
            """
            INSERT INTO review_items(
              candidate_key, meeting_key, content_hash, interpretation_version,
              plan_json, status, external_id, external_url, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(candidate_key) DO UPDATE SET
              meeting_key=CASE
                WHEN review_items.status = 'created' THEN review_items.meeting_key
                ELSE excluded.meeting_key
              END,
              content_hash=CASE
                WHEN review_items.status = 'created' THEN review_items.content_hash
                ELSE excluded.content_hash
              END,
              interpretation_version=CASE
                WHEN review_items.status = 'created' THEN review_items.interpretation_version
                ELSE excluded.interpretation_version
              END,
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
                meeting_key,
                content_hash,
                interpretation_version,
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
        sink_row = self.conn.execute(
            """
            SELECT meeting_key, content_hash, interpretation_version
            FROM sink_writes WHERE sink = ? AND candidate_key = ?
            """,
            (write.sink, candidate_key),
        ).fetchone()
        lineage = _lineage_from_row(sink_row) if sink_row is not None else None
        lineage = lineage or self._candidate_lineage(candidate_key)
        meeting_key, content_hash, interpretation_version = lineage or (None, None, None)
        self.conn.execute(
            """
            UPDATE review_items
            SET status = 'created',
                meeting_key = COALESCE(meeting_key, ?),
                content_hash = COALESCE(content_hash, ?),
                interpretation_version = COALESCE(interpretation_version, ?),
                external_id = ?,
                external_url = ?,
                updated_at = ?
            WHERE candidate_key = ?
            """,
            (
                meeting_key,
                content_hash,
                interpretation_version,
                write.external_id,
                write.external_url,
                _now(),
                candidate_key,
            ),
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
        if planned_issue_contains_obvious_secret(plan):
            raise ValueError("review plan contains credential or secret material")
        self.conn.execute(
            "UPDATE review_items SET plan_json = ?, updated_at = ? WHERE candidate_key = ?",
            (json.dumps(asdict(plan), sort_keys=True), _now(), plan.candidate_key),
        )
        self.conn.commit()
        return self.review_item_for(plan.candidate_key)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _lineage_from_row(row: sqlite3.Row) -> tuple[str, str, int] | None:
    meeting_key = row["meeting_key"]
    content_hash = row["content_hash"]
    interpretation_version = row["interpretation_version"]
    if meeting_key is None or content_hash is None or interpretation_version is None:
        return None
    return str(meeting_key), str(content_hash), int(interpretation_version)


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
    participants = tuple(
        MeetingParticipant(
            name=str(item.get("name") or ""),
            email=str(item.get("email") or ""),
        )
        for item in (payload.get("participants") or ())
        if isinstance(item, dict)
    )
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
        participants=participants,
    )


def _review_from_row(row: sqlite3.Row) -> ReviewItem:
    return ReviewItem(
        candidate_key=row["candidate_key"],
        plan=_plan_from_payload(json.loads(row["plan_json"])),
        status=row["status"],
        external_id=row["external_id"],
        external_url=row["external_url"],
    )
