from __future__ import annotations

from dataclasses import replace

from .config import IntelligenceLinearConfig
from .models import CandidateItem, MeetingPacket, PlannedLinearIssue
from .normalizer import normalize_text, stable_hash
from .security import candidate_contains_obvious_secret, contains_obvious_secret


LINEAR_KINDS = {"action_item", "bug", "feature_request", "reminder"}


def candidate_key(packet: MeetingPacket, candidate: CandidateItem) -> str:
    if packet.duplicate_group_key:
        identity_scope = f"meeting-group:{packet.duplicate_group_key}"
        anchor = [{"timestamp": ref.timestamp, "span": ref.span} for ref in candidate.source_refs]
        stable_id = _provider_neutral_stable_id(candidate.stable_id)
    else:
        identity_scope = f"meeting:{packet.meeting_key}"
        anchor = [
            {
                "provider": ref.provider,
                "external_id": ref.external_id,
                "timestamp": ref.timestamp,
                "span": ref.span,
                "url": ref.url,
            }
            for ref in candidate.source_refs
        ]
        stable_id = candidate.stable_id
    mutable_content = {}
    if not stable_id:
        mutable_content = {
            "title": candidate.title.lower().strip(),
            "summary": candidate.summary.lower().strip(),
        }
    payload = {
        "identity_scope": identity_scope,
        "stable_id": stable_id,
        "kind": candidate.kind,
        **mutable_content,
        "source_refs": anchor,
    }
    return stable_hash(payload)[:32]


def _provider_neutral_stable_id(stable_id: str | None) -> str | None:
    text = normalize_text(stable_id).lower()
    if not text:
        return None
    for token in ("granola", "grain", "note", "recording", "meeting", "source"):
        text = text.replace(token, " ")
    normalized = normalize_text(text)
    return normalized or None


def plan_linear_issues(
    packet: MeetingPacket,
    candidates: list[CandidateItem],
    *,
    linear_config: IntelligenceLinearConfig,
) -> list[PlannedLinearIssue]:
    plans = []
    for candidate in candidates:
        if candidate.kind not in LINEAR_KINDS:
            continue
        if candidate.sensitivity == "private":
            continue
        if candidate_contains_obvious_secret(packet, candidate):
            continue
        if candidate.confidence == "low":
            continue
        key = candidate_key(packet, candidate)
        plans.append(
            PlannedLinearIssue(
                candidate_key=key,
                title=candidate.title,
                body=render_linear_body(packet, candidate, key),
                labels=linear_config.issue_label_names,
                candidate=candidate,
                source_provider=packet.provider,
                source_external_id=packet.external_id,
                meeting_title=packet.title,
                source_url=packet.source_url,
                participants=packet.participant_identities,
            )
        )
    return plans


def render_linear_body(packet: MeetingPacket, candidate: CandidateItem, key: str) -> str:
    return _render_linear_body(
        source_provider=packet.provider,
        source_external_id=packet.external_id,
        meeting_title=packet.title,
        source_url=packet.source_url,
        candidate=candidate,
        key=key,
    )


def revise_linear_issue(
    plan: PlannedLinearIssue,
    *,
    title: str,
    summary: str,
    reason: str,
) -> PlannedLinearIssue:
    revised_candidate = replace(
        plan.candidate,
        title=normalize_text(title),
        summary=normalize_text(summary),
        reason=normalize_text(reason),
    )
    if contains_obvious_secret(revised_candidate.title, revised_candidate.summary, revised_candidate.reason):
        raise ValueError("Review fields contain credential or secret material")
    return replace(
        plan,
        title=revised_candidate.title,
        body=_render_linear_body(
            source_provider=plan.source_provider,
            source_external_id=plan.source_external_id,
            meeting_title=plan.meeting_title,
            source_url=plan.source_url,
            candidate=revised_candidate,
            key=plan.candidate_key,
        ),
        candidate=revised_candidate,
    )


def _render_linear_body(
    *,
    source_provider: str,
    source_external_id: str,
    meeting_title: str,
    source_url: str | None,
    candidate: CandidateItem,
    key: str,
) -> str:
    source_link = source_url or "(no source URL)"
    refs = "\n".join(
        f"- {ref.provider}:{ref.external_id}"
        f"{f' @ {ref.timestamp:g}s' if ref.timestamp is not None else ''}"
        f"{f' {ref.span}' if ref.span else ''}"
        f"{f' ({ref.url})' if ref.url else ''}"
        for ref in candidate.source_refs
    )
    return (
        f"<!-- hermes-intel:candidate_key={key} -->\n"
        f"Source: {source_provider}:{source_external_id}\n"
        f"Meeting: {meeting_title}\n"
        f"Link: {source_link}\n\n"
        f"Summary:\n{candidate.summary}\n\n"
        f"Why this may matter:\n{candidate.reason}\n\n"
        f"Confidence: {candidate.confidence}\n"
        f"Sensitivity: {candidate.sensitivity}\n\n"
        f"Source refs:\n{refs or '- source ref unavailable'}\n"
    )
