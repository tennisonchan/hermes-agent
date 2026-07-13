from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Any

from .models import MeetingPacket, MeetingParticipant, SourceRecording, TextBlock, TranscriptBlock


def parse_datetime(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(float(value), tz=timezone.utc)
        except (OSError, ValueError):
            return None
    text = str(value).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed


def normalize_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def stable_hash(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def meeting_key(provider: str, external_id: str) -> str:
    return f"{normalize_text(provider).lower()}:{normalize_text(external_id)}"


def duplicate_group_key(title: str, started_at: datetime | None, participants: tuple[str, ...]) -> str | None:
    normalized_title = normalize_text(title).lower()
    if not normalized_title:
        return None
    bucket = ""
    if started_at is not None:
        utc = started_at.astimezone(timezone.utc)
        bucket_start = utc.replace(minute=(utc.minute // 5) * 5, second=0, microsecond=0)
        bucket = bucket_start.strftime("%Y-%m-%dT%H:%M")
    people = ",".join(sorted(normalize_text(p).lower() for p in participants if normalize_text(p)))
    if not bucket and not people:
        return None
    return stable_hash({"title": normalized_title, "time": bucket, "participants": people})[:24]


def _extract_transcript_blocks(raw: dict[str, Any]) -> tuple[TranscriptBlock, ...]:
    source = raw.get("transcript") or raw.get("transcript_blocks") or raw.get("entries") or []
    blocks = []
    if isinstance(source, str):
        return (TranscriptBlock(text=source),)
    if not isinstance(source, list):
        return ()
    for entry in source:
        if isinstance(entry, str):
            text = entry
            speaker = None
            start = None
        elif isinstance(entry, dict):
            text = entry.get("text") or entry.get("content") or entry.get("transcript") or ""
            speaker = entry.get("speaker") or entry.get("speaker_name") or entry.get("author")
            start = entry.get("start_time") or entry.get("start_seconds") or entry.get("timestamp")
        else:
            continue
        text = normalize_text(text)
        if not text:
            continue
        try:
            start_seconds = float(start) if start is not None and str(start).strip() else None
        except ValueError:
            start_seconds = None
        blocks.append(TranscriptBlock(text=text, speaker=normalize_text(speaker) or None, start_seconds=start_seconds))
    return tuple(blocks)


def _extract_note_blocks(raw: dict[str, Any]) -> tuple[TextBlock, ...]:
    source = raw.get("notes") or raw.get("summary") or raw.get("content") or []
    if isinstance(source, str):
        text = normalize_text(source)
        return (TextBlock(text=text),) if text else ()
    if not isinstance(source, list):
        return ()
    blocks = []
    for entry in source:
        if isinstance(entry, str):
            text = entry
            kind = "note"
        elif isinstance(entry, dict):
            text = entry.get("text") or entry.get("content") or entry.get("note") or ""
            kind = str(entry.get("kind") or entry.get("type") or "note")
        else:
            continue
        text = normalize_text(text)
        if text:
            blocks.append(TextBlock(text=text, kind=kind))
    return tuple(blocks)


def _extract_participant_identities(raw: dict[str, Any]) -> tuple[MeetingParticipant, ...]:
    source = raw.get("participants") or raw.get("attendees") or []
    items = list(source) if isinstance(source, list) else []
    owner = raw.get("owner")
    if isinstance(owner, (str, dict)):
        items.append(owner)
    identities = []
    seen = set()
    for item in items:
        if isinstance(item, str):
            value = normalize_text(item)
            name = "" if "@" in value else value
            email = value.lower() if "@" in value else ""
        elif isinstance(item, dict):
            name = normalize_text(item.get("name") or item.get("display_name"))
            email = normalize_text(item.get("email")).lower()
        else:
            continue
        if not name and not email:
            continue
        identity_key = ("email", email) if email else ("name", name.casefold())
        if identity_key in seen:
            continue
        seen.add(identity_key)
        identities.append(MeetingParticipant(name=name, email=email))
    return tuple(identities)


def _participant_labels(identities: tuple[MeetingParticipant, ...]) -> tuple[str, ...]:
    values = []
    for identity in identities:
        value = identity.name or identity.email
        if value:
            values.append(value)
    return tuple(dict.fromkeys(values))


def normalize_recording(recording: SourceRecording) -> MeetingPacket:
    raw = recording.raw
    external_id = normalize_text(
        raw.get("id") or raw.get("external_id") or raw.get("uuid") or recording.external_id
    )
    title = normalize_text(raw.get("title") or raw.get("name") or raw.get("meeting_title") or "Untitled meeting")
    started = parse_datetime(
        raw.get("started_at") or raw.get("start_datetime") or raw.get("start_time") or raw.get("created_at")
    )
    completed = parse_datetime(
        raw.get("completed_at") or raw.get("end_datetime") or raw.get("ended_at") or raw.get("updated_at")
    )
    participant_identities = _extract_participant_identities(raw)
    participants = _participant_labels(participant_identities)
    transcript = _extract_transcript_blocks(raw)
    notes = _extract_note_blocks(raw)
    source_url = normalize_text(
        raw.get("url") or raw.get("source_url") or raw.get("public_url") or raw.get("web_url")
    ) or None
    content_payload = {
        "title": title,
        "participants": participants,
        "participant_identities": [identity.__dict__ for identity in participant_identities],
        "transcript": [block.__dict__ for block in transcript],
        "notes": [block.__dict__ for block in notes],
    }
    return MeetingPacket(
        provider=recording.provider,
        external_id=external_id,
        title=title,
        completed_at=completed,
        started_at=started,
        participants=participants,
        source_url=source_url,
        transcript_blocks=transcript,
        note_blocks=notes,
        content_hash=stable_hash(content_payload),
        meeting_key=meeting_key(recording.provider, external_id),
        duplicate_group_key=duplicate_group_key(title, started or completed, participants),
        participant_identities=participant_identities,
    )
