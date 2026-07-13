from __future__ import annotations

import re
from dataclasses import asdict
import json

from .models import CandidateItem, MeetingPacket, PlannedLinearIssue


_SECRET_PATTERNS = (
    re.compile(r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----", re.IGNORECASE),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{20,}\b"),
    re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    re.compile(r"\bAIza[A-Za-z0-9_-]{30,}\b"),
    re.compile(r"\b(?:grn_|lin_api_)[A-Za-z0-9_-]{20,}\b"),
    re.compile(
        r"\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|token|secret|password|passwd|authorization)\b"
        r"\s*[:=]\s*(?:bearer\s+)?[\"']?[A-Za-z0-9_./+=-]{16,}",
        re.IGNORECASE,
    ),
)


def contains_obvious_secret(*values: object) -> bool:
    text = "\n".join(str(value) for value in values if value is not None)
    return any(pattern.search(text) for pattern in _SECRET_PATTERNS)


def candidate_contains_obvious_secret(packet: MeetingPacket, candidate: CandidateItem) -> bool:
    ref_values = (
        value
        for ref in candidate.source_refs
        for value in (ref.provider, ref.external_id, ref.span, ref.url)
    )
    return contains_obvious_secret(
        packet.provider,
        packet.external_id,
        packet.title,
        packet.source_url,
        candidate.kind,
        candidate.title,
        candidate.summary,
        candidate.reason,
        candidate.confidence,
        candidate.sensitivity,
        candidate.stable_id,
        *ref_values,
    )


def planned_issue_contains_obvious_secret(plan: PlannedLinearIssue) -> bool:
    return contains_obvious_secret(json.dumps(asdict(plan), sort_keys=True))
