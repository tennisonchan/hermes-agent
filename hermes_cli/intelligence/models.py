from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal


CandidateKind = Literal["action_item", "bug", "feature_request", "decision", "context", "reminder"]
Confidence = Literal["low", "medium", "high"]
Sensitivity = Literal["normal", "possibly_sensitive", "private"]


@dataclass(frozen=True)
class SourceRecordingRef:
    provider: str
    external_id: str
    completed_at: datetime | None = None
    title: str = ""


@dataclass(frozen=True)
class TranscriptBlock:
    text: str
    speaker: str | None = None
    start_seconds: float | None = None


@dataclass(frozen=True)
class TextBlock:
    text: str
    kind: str = "note"


@dataclass(frozen=True)
class SourceRecording:
    provider: str
    external_id: str
    raw: dict[str, Any]


@dataclass(frozen=True)
class MeetingParticipant:
    name: str = ""
    email: str = ""


@dataclass(frozen=True)
class MeetingPacket:
    provider: str
    external_id: str
    title: str
    completed_at: datetime | None
    started_at: datetime | None
    participants: tuple[str, ...]
    source_url: str | None
    transcript_blocks: tuple[TranscriptBlock, ...]
    note_blocks: tuple[TextBlock, ...]
    content_hash: str
    meeting_key: str
    duplicate_group_key: str | None
    participant_identities: tuple[MeetingParticipant, ...] = ()


@dataclass(frozen=True)
class SourceRef:
    provider: str
    external_id: str
    timestamp: float | None = None
    span: str | None = None
    url: str | None = None


@dataclass(frozen=True)
class CandidateItem:
    kind: CandidateKind
    title: str
    summary: str
    reason: str
    source_refs: tuple[SourceRef, ...]
    confidence: Confidence = "medium"
    sensitivity: Sensitivity = "normal"
    stable_id: str | None = None


@dataclass(frozen=True)
class PlannedLinearIssue:
    candidate_key: str
    title: str
    body: str
    labels: tuple[str, ...]
    candidate: CandidateItem
    source_provider: str = ""
    source_external_id: str = ""
    meeting_title: str = ""
    source_url: str | None = None
    participants: tuple[MeetingParticipant, ...] = ()


@dataclass(frozen=True)
class SinkWrite:
    sink: str
    candidate_key: str
    external_id: str
    external_url: str | None
    status: str = "created"


@dataclass(frozen=True)
class ReviewItem:
    candidate_key: str
    plan: PlannedLinearIssue
    status: str
    external_id: str | None = None
    external_url: str | None = None


@dataclass(frozen=True)
class RunResult:
    processed: int
    interpreted: int
    reused: int
    planned: int
    written: int
    skipped: int
    reviewed: int = 0
    errors: tuple[str, ...] = ()
