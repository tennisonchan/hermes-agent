from __future__ import annotations

import logging
import time
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Iterable

from hermes_constants import get_hermes_home

from .adapters.base import MeetingSourceAdapter
from .config import IntelligenceConfig
from .interpreter import CandidateInterpreter, LLMInterpreter
from .ledger import IntelligenceLedger
from .models import MeetingParticipant, RunResult
from .normalizer import normalize_recording
from .normalizer import normalize_text
from .planner import candidate_key, plan_linear_issues, revise_linear_issue
from .security import (
    candidate_contains_obvious_secret,
    contains_obvious_secret,
    planned_issue_contains_obvious_secret,
)
from .sinks.linear import LinearSink
from .sinks.slack_review import SlackReviewSink


logger = logging.getLogger(__name__)


class IntelligenceRunner:
    def __init__(
        self,
        config: IntelligenceConfig,
        *,
        adapters: dict[str, MeetingSourceAdapter],
        interpreter: CandidateInterpreter | None = None,
        ledger: IntelligenceLedger | None = None,
        linear_sink: LinearSink | None = None,
        slack_review_sink: SlackReviewSink | None = None,
        model: str | None = None,
        provider: str | None = None,
    ):
        self.config = config
        self.adapters = adapters
        self.interpreter = interpreter or LLMInterpreter(config.interpreter, model=model, provider=provider)
        self.ledger = ledger or IntelligenceLedger()
        self.linear_sink = linear_sink or LinearSink(config.linear)
        self.slack_review_sink = slack_review_sink or SlackReviewSink(config.slack)

    def run_once(
        self,
        *,
        sources: Iterable[str],
        create_linear: bool = False,
        dry_run: bool = True,
        force_reinterpret: bool = False,
        limit: int = 20,
        review_slack: bool = False,
        new_only: bool = False,
    ) -> RunResult:
        processed = interpreted = reused = planned = written = skipped = reviewed = 0
        errors: list[str] = []
        remediation_error = self._remediate_unsafe_ledger_content()
        if remediation_error:
            return RunResult(
                processed=0,
                interpreted=0,
                reused=0,
                planned=0,
                written=0,
                skipped=0,
                reviewed=0,
                errors=(remediation_error,),
            )
        route_to_review = review_slack or (create_linear and self.config.slack.review_before_linear)
        for source in sources:
            adapter = self.adapters.get(source)
            if adapter is None:
                errors.append(f"source adapter not configured: {source}")
                continue
            try:
                refs = adapter.list_completed(limit=limit)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{source}: list failed: {exc}")
                continue
            for ref in refs:
                if new_only and self.ledger.source_ref_observed(ref):
                    continue
                if contains_obvious_secret(source, ref.provider, ref.external_id, ref.title):
                    errors.append(f"{source}: blocked secret-like source metadata")
                    if new_only and not contains_obvious_secret(source, ref.provider, ref.external_id):
                        self.ledger.mark_source_ref_observed(ref)
                    continue
                try:
                    packet = normalize_recording(adapter.fetch(ref))
                    if contains_obvious_secret(
                        packet.provider,
                        packet.external_id,
                        packet.title,
                        packet.source_url,
                    ):
                        errors.append(f"{source}: blocked secret-like packet metadata")
                        if new_only:
                            self.ledger.mark_source_ref_observed(ref)
                        continue
                    if not _participant_email_matches(packet.participant_identities, self.config.participant_emails):
                        if new_only:
                            self.ledger.mark_source_ref_observed(ref)
                        continue
                    self.ledger.record_packet(packet)
                    processed += 1
                    use_cache = (
                        not force_reinterpret
                        and not self.config.interpreter.force_reinterpret
                        and self.ledger.has_completed_interpretation(packet)
                    )
                    if use_cache:
                        candidates = self.ledger.candidates_for_packet(packet)
                        reused += 1
                    else:
                        candidates = self.interpreter.interpret(packet)
                        interpreted += 1
                    candidate_count_before_filter = len(candidates)
                    candidates = [
                        candidate
                        for candidate in candidates
                        if not candidate_contains_obvious_secret(packet, candidate)
                    ]
                    if not use_cache or len(candidates) != candidate_count_before_filter:
                        keyed = [(candidate_key(packet, candidate), candidate) for candidate in candidates]
                        self.ledger.record_candidates(packet, keyed)
                    issue_plans = plan_linear_issues(packet, candidates, linear_config=self.config.linear)
                    planned += len(issue_plans)
                    if (not create_linear and not route_to_review) or dry_run:
                        skipped += len(issue_plans)
                        if new_only:
                            self.ledger.mark_source_ref_observed(ref)
                        continue
                    for issue_plan in issue_plans:
                        existing = self.ledger.sink_write_for("linear", issue_plan.candidate_key)
                        if existing:
                            skipped += 1
                            continue
                        if route_to_review:
                            existing_review = self.ledger.review_item_for(issue_plan.candidate_key)
                            if existing_review:
                                skipped += 1
                                continue
                            write = self.slack_review_sink.post_review(issue_plan)
                            self.ledger.record_sink_write(write)
                            self.ledger.record_review_item(issue_plan, write)
                            reviewed += 1
                            continue
                        write = self.linear_sink.create_issue(issue_plan)
                        self.ledger.record_sink_write(write)
                        written += 1
                    if new_only:
                        self.ledger.mark_source_ref_observed(ref)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{source}:{ref.external_id}: {exc}")
        return RunResult(
            processed=processed,
            interpreted=interpreted,
            reused=reused,
            planned=planned,
            written=written,
            skipped=skipped,
            reviewed=reviewed,
            errors=tuple(errors),
        )

    def _remediate_unsafe_ledger_content(self) -> str | None:
        unsafe = self.ledger.find_unsafe_content(contains_obvious_secret)
        if not unsafe.found:
            return None
        try:
            for artifact in unsafe.external_artifacts:
                if artifact.sink == "slack_review":
                    self.slack_review_sink.sanitize_message(artifact.external_id)
                elif artifact.sink == "linear":
                    self.linear_sink.sanitize_issue(artifact.external_id)
                else:
                    raise RuntimeError(f"unsupported intelligence sink remediation: {artifact.sink}")
            self.ledger.secure_purge_unsafe_content(unsafe)
        except Exception as exc:  # noqa: BLE001 - fail closed before processing more recordings.
            return f"sensitive-content remediation failed: {exc}"
        return None

    def initialize_sources(self, sources: Iterable[str], *, limit: int) -> None:
        """Baseline existing provider items so daemon mode starts with future recordings."""
        for source in sources:
            if self.ledger.source_poll_initialized(source):
                continue
            adapter = self.adapters.get(source)
            if adapter is None:
                raise RuntimeError(f"source adapter not configured: {source}")
            try:
                refs = adapter.list_completed(limit=limit)
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(f"{source}: baseline failed: {exc}") from exc
            observable_refs = []
            blocked_count = 0
            for ref in refs:
                if contains_obvious_secret(source, ref.provider, ref.external_id, ref.title):
                    blocked_count += 1
                    if contains_obvious_secret(source, ref.provider, ref.external_id):
                        continue
                observable_refs.append(ref)
            if blocked_count:
                logger.warning(
                    "%s: skipped %d secret-like source reference(s) during baseline",
                    source,
                    blocked_count,
                )
            self.ledger.initialize_source_poll(source, observable_refs)

    def approve_review(self, candidate_key: str):
        review = self.ledger.review_item_for(candidate_key)
        if review is None:
            existing = self.ledger.sink_write_for("linear", candidate_key)
            if existing:
                return existing
            raise RuntimeError(f"Slack review item not found: {candidate_key}")
        if planned_issue_contains_obvious_secret(review.plan):
            raise ValueError("review plan contains credential or secret material")
        existing = self.ledger.sink_write_for("linear", candidate_key)
        if existing:
            self.ledger.mark_review_created(candidate_key, existing)
            return existing
        claimed_existing = self.ledger.claim_review_creation(candidate_key)
        if claimed_existing:
            self.ledger.mark_review_created(candidate_key, claimed_existing)
            return claimed_existing
        try:
            write = self.linear_sink.create_issue(review.plan)
            self.ledger.record_sink_write(write)
            self.ledger.mark_review_created(candidate_key, write)
            return write
        except Exception:
            self.ledger.release_review_creation(candidate_key)
            raise

    def reject_review(self, candidate_key: str):
        return self.ledger.mark_review_rejected(candidate_key)

    def edit_review(self, candidate_key: str, *, title: str, summary: str, reason: str):
        review = self.ledger.review_item_for(candidate_key)
        if review is None:
            raise RuntimeError(f"Slack review item not found: {candidate_key}")
        normalized = {
            "title": normalize_text(title),
            "summary": normalize_text(summary),
            "reason": normalize_text(reason),
        }
        missing = [name for name, value in normalized.items() if not value]
        if missing:
            raise ValueError(f"Review fields cannot be empty: {', '.join(missing)}")
        plan = revise_linear_issue(review.plan, **normalized)
        return self.ledger.update_review_plan(plan)


def _participant_email_matches(
    participants: tuple[MeetingParticipant, ...],
    configured_emails: tuple[str, ...],
) -> bool:
    allowed = {email.strip().casefold() for email in configured_emails if email.strip()}
    if not allowed:
        return True
    return any(
        participant.email.strip().casefold() in allowed
        for participant in participants
        if participant.email.strip()
    )


class FileLock(AbstractContextManager):
    def __init__(self, path: Path | None = None):
        self.path = path or (get_hermes_home() / "intelligence" / ".lock")
        self.handle = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a+", encoding="utf-8")
        try:
            import fcntl

            fcntl.flock(self.handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another hermes intelligence daemon is already running") from exc
        except ImportError:
            pass
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.handle is not None:
            try:
                import fcntl

                fcntl.flock(self.handle, fcntl.LOCK_UN)
            except Exception:
                pass
            self.handle.close()
        return False


def run_daemon(
    runner: IntelligenceRunner,
    *,
    sources: Iterable[str],
    interval_seconds: int,
    create_linear: bool,
    dry_run: bool,
    limit: int,
    review_slack: bool = False,
) -> None:
    source_names = tuple(sources)
    with FileLock():
        runner.initialize_sources(source_names, limit=limit)
        while True:
            runner.run_once(
                sources=source_names,
                create_linear=create_linear,
                dry_run=dry_run,
                limit=limit,
                review_slack=review_slack,
                new_only=True,
            )
            time.sleep(interval_seconds)
