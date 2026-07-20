from __future__ import annotations

import io
import json
import sqlite3
import sys
import urllib.error
from contextlib import nullcontext
from dataclasses import asdict, replace
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from hermes_cli.intelligence import cli as intelligence_cli
from hermes_cli.intelligence import runner as runner_module
from hermes_cli.intelligence.adapters.grain import GrainAdapter
from hermes_cli.intelligence.adapters.granola import GranolaAdapter
from hermes_cli.intelligence.cli import _resolve_sources
from hermes_cli.intelligence.config import (
    IntelligenceConfig,
    IntelligenceLinearConfig,
    IntelligenceSlackConfig,
    SourceConfig,
    load_intelligence_config,
)
from hermes_cli.intelligence.interpreter import LLMInterpreter
from hermes_cli.intelligence import interpreter_worker
from hermes_cli.intelligence.ledger import IntelligenceLedger
from hermes_cli.intelligence.models import (
    CandidateItem,
    MeetingParticipant,
    PlannedLinearIssue,
    RunResult,
    SinkWrite,
    SourceRecording,
    SourceRecordingRef,
    SourceRef,
)
from hermes_cli.intelligence.normalizer import normalize_recording
from hermes_cli.intelligence.planner import candidate_key, plan_linear_issues
from hermes_cli.intelligence.runner import IntelligenceRunner
from hermes_cli.intelligence.sinks.linear import LinearRateLimitError, LinearSink, _post_graphql
from hermes_cli.intelligence.sinks.slack_review import SlackReviewSink, build_resolved_blocks, build_review_blocks


def _fake_slack_secret() -> str:
    return "-".join(("xoxb", "123456789012", "123456789012", "abcdefghijklmnopqrstuvwx"))


def _fake_model_secret() -> str:
    return "".join(("sk-", "proj-", "abcdefghijklmnopqrstuvwxyz123456"))


class FakeAdapter:
    def __init__(self, provider: str, raw: dict):
        self.source_name = provider
        self.provider = provider
        self.raw = raw
        self.fetch_calls = 0

    def list_completed(self, *, limit: int):
        return (
            SourceRecordingRef(
                provider=self.provider,
                external_id=self.raw["id"],
                completed_at=datetime(2026, 7, 7, tzinfo=timezone.utc),
                title=self.raw["title"],
            ),
        )

    def fetch(self, ref: SourceRecordingRef):
        self.fetch_calls += 1
        return SourceRecording(provider=ref.provider, external_id=ref.external_id, raw=self.raw)


class FakeInterpreter:
    def __init__(self, candidates: list[CandidateItem]):
        self.candidates = candidates
        self.calls = 0

    def interpret(self, packet):
        self.calls += 1
        return self.candidates


class PacketAwareInterpreter:
    def __init__(self):
        self.calls = 0

    def interpret(self, packet):
        self.calls += 1
        return [
            CandidateItem(
                kind="action_item",
                title="Send migration plan",
                summary="Send the client the migration plan.",
                reason="This was committed as a follow-up.",
                confidence="high",
                sensitivity="normal",
                stable_id=f"{packet.provider}-stable-id",
                source_refs=(SourceRef(provider=packet.provider, external_id=packet.external_id, timestamp=18),),
            )
        ]


class SequenceInterpreter:
    def __init__(self, batches: list[list[CandidateItem]]):
        self.batches = batches
        self.calls = 0

    def interpret(self, packet):
        batch = self.batches[min(self.calls, len(self.batches) - 1)]
        self.calls += 1
        return batch


class FakeLinearSink:
    def __init__(self):
        self.created = []

    def create_issue(self, plan):
        from hermes_cli.intelligence.models import SinkWrite

        self.created.append(plan)
        return SinkWrite(
            sink="linear",
            candidate_key=plan.candidate_key,
            external_id=f"TRUE-{len(self.created)}",
            external_url=f"https://linear.app/truewindai/issue/TRUE-{len(self.created)}",
        )


class FakeSlackReviewSink:
    def __init__(self):
        self.posted = []

    def post_review(self, plan):
        from hermes_cli.intelligence.models import SinkWrite

        self.posted.append(plan)
        return SinkWrite(
            sink="slack_review",
            candidate_key=plan.candidate_key,
            external_id=f"C123:{len(self.posted)}.000000",
            external_url=None,
        )


class FailingSlackReviewSink:
    def post_review(self, plan):
        raise RuntimeError("slack unavailable")


class RecordingSourceClient:
    def __init__(self):
        self.calls = []

    def get_json(self, path, params=None):
        self.calls.append(("GET", path, params))
        if path.endswith("/transcript.json"):
            return [{"text": "Follow up.", "start_time": 12}]
        return {"items": [{"id": "note-1", "title": "Client call", "updated_at": "2026-07-07T12:00:00Z"}]}

    def post_json(self, path, body=None):
        self.calls.append(("POST", path, body))
        return {"items": [{"id": "rec-1", "title": "Client call", "end_datetime": "2026-07-07T12:00:00Z"}]}


def test_granola_adapter_uses_public_api_contract():
    client = RecordingSourceClient()
    adapter = GranolaAdapter(client=client)

    refs = adapter.list_completed(limit=1)
    recording = adapter.fetch(refs[0])

    assert refs[0].external_id == "note-1"
    assert recording.raw["items"][0]["id"] == "note-1"
    assert client.calls == [
        ("GET", "/notes", {}),
        ("GET", "/notes/note-1", {"include": "transcript"}),
    ]


def test_granola_adapter_does_not_treat_creation_time_as_completion():
    class Client:
        def get_json(self, path, params=None):
            return {
                "notes": [
                    {"id": "still-processing", "title": "Live meeting", "created_at": "2026-07-07T12:00:00Z"},
                    {
                        "id": "completed-note",
                        "title": "Completed meeting",
                        "created_at": "2026-07-07T12:00:00Z",
                        "updated_at": "2026-07-07T13:00:00Z",
                    },
                ]
            }

    refs = GranolaAdapter(client=Client()).list_completed(limit=20)

    assert [ref.external_id for ref in refs] == ["completed-note"]
    assert refs[0].completed_at == datetime(2026, 7, 7, 13, tzinfo=timezone.utc)


def test_grain_adapter_uses_public_api_contract_and_transcript_fetch():
    client = RecordingSourceClient()
    adapter = GrainAdapter(client=client)

    refs = adapter.list_completed(limit=1)
    recording = adapter.fetch(refs[0])

    assert refs[0].external_id == "rec-1"
    assert recording.raw["transcript"] == [{"text": "Follow up.", "speaker": None, "start_time": 12}]
    assert client.calls == [
        ("POST", "/recordings", {"include": {"participants": True}}),
        ("POST", "/recordings/rec-1", {"include": {"participants": True}}),
        ("GET", "/recordings/rec-1/transcript.json", None),
    ]


def test_grain_adapter_requires_end_datetime_before_returning_recording():
    class Client:
        def post_json(self, path, body=None):
            return {
                "recordings": [
                    {"id": "still-recording", "title": "Live meeting", "created_at": "2026-07-07T12:00:00Z"},
                    {
                        "id": "completed-recording",
                        "title": "Completed meeting",
                        "start_datetime": "2026-07-07T12:00:00Z",
                        "end_datetime": "2026-07-07T13:00:00Z",
                    },
                ]
            }

    refs = GrainAdapter(client=Client()).list_completed(limit=20)

    assert [ref.external_id for ref in refs] == ["completed-recording"]
    assert refs[0].completed_at == datetime(2026, 7, 7, 13, tzinfo=timezone.utc)


def test_recurring_grain_meetings_use_public_start_datetime_for_distinct_identity():
    common = {
        "title": "Weekly integration review",
        "participants": ["client@example.com", "pm@example.com"],
        "transcript": [{"text": "Configure the integration.", "start_time": 18}],
    }
    first = normalize_recording(
        SourceRecording(
            "grain",
            "grain-recording-1",
            {
                "id": "grain-recording-1",
                "start_datetime": "2026-07-07T12:00:00Z",
                "end_datetime": "2026-07-07T13:00:00Z",
                **common,
            },
        )
    )
    second = normalize_recording(
        SourceRecording(
            "grain",
            "grain-recording-2",
            {
                "id": "grain-recording-2",
                "start_datetime": "2026-07-14T12:00:00Z",
                "end_datetime": "2026-07-14T13:00:00Z",
                **common,
            },
        )
    )
    candidate = CandidateItem(
        kind="action_item",
        title="Configure integration",
        summary="Configure the integration.",
        reason="Meeting follow-up.",
        confidence="high",
        sensitivity="normal",
        stable_id="integration-action",
        source_refs=(SourceRef(provider="grain", external_id="recording", timestamp=18),),
    )

    assert first.started_at == datetime(2026, 7, 7, 12, tzinfo=timezone.utc)
    assert second.started_at == datetime(2026, 7, 14, 12, tzinfo=timezone.utc)
    assert first.duplicate_group_key != second.duplicate_group_key
    assert candidate_key(first, candidate) != candidate_key(second, candidate)


def test_linear_plan_preserves_participant_name_and_email_for_later_approval(tmp_path):
    packet = normalize_recording(
        SourceRecording(
            "grain",
            "grain-recording-1",
            {
                "id": "grain-recording-1",
                "title": "Planning call",
                "participants": [
                    {"name": "Melody Example", "email": "melody@example.com"},
                    {"name": "External Guest", "email": "guest@outside.example"},
                ],
                "transcript": [{"text": "Please file the follow-up ticket."}],
            },
        )
    )
    candidate = CandidateItem(
        kind="action_item",
        title="File follow-up ticket",
        summary="File the follow-up ticket.",
        reason="The team explicitly requested it.",
        confidence="high",
        sensitivity="normal",
        source_refs=(SourceRef(provider="grain", external_id="grain-recording-1"),),
    )

    plan = plan_linear_issues(
        packet,
        [candidate],
        linear_config=IntelligenceLinearConfig(team_key="TRUE"),
    )[0]

    ledger = IntelligenceLedger(tmp_path / "ledger.sqlite")
    ledger.record_review_item(
        plan,
        SinkWrite(
            sink="slack_review",
            candidate_key=plan.candidate_key,
            external_id="C123:1.0",
            external_url=None,
        ),
    )
    persisted = ledger.review_item_for(plan.candidate_key)

    assert persisted is not None
    assert asdict(persisted.plan)["participants"] == (
        {"name": "Melody Example", "email": "melody@example.com"},
        {"name": "External Guest", "email": "guest@outside.example"},
    )


def test_granola_participants_include_owner_omitted_from_attendees():
    packet = normalize_recording(
        SourceRecording(
            "granola",
            "granola-note-1",
            {
                "id": "granola-note-1",
                "title": "Planning call",
                "attendees": [
                    {"name": "Melody Example", "email": "melody@example.com"},
                ],
                "owner": {"name": "Tennison Example", "email": "tennison@example.com"},
            },
        )
    )

    assert tuple(asdict(identity) for identity in packet.participant_identities) == (
        {"name": "Melody Example", "email": "melody@example.com"},
        {"name": "Tennison Example", "email": "tennison@example.com"},
    )


def test_runner_reuses_sanitized_candidates_for_unchanged_recording(tmp_path):
    raw = {
        "id": "granola-note-1",
        "title": "Client kickoff",
        "completed_at": "2026-07-07T12:00:00Z",
        "public_url": "https://granola.ai/notes/granola-note-1",
        "transcript": [{"text": "Please follow up on the import bug.", "start_time": 12}],
    }
    candidate = CandidateItem(
        kind="bug",
        title="Investigate import bug",
        summary="Client reported an import bug that needs follow-up.",
        reason="This may affect onboarding.",
        confidence="high",
        sensitivity="normal",
        source_refs=(SourceRef(provider="granola", external_id="granola-note-1", timestamp=12),),
    )
    interpreter = FakeInterpreter([candidate])
    runner = IntelligenceRunner(
        IntelligenceConfig(linear=IntelligenceLinearConfig(team_key="TRUE")),
        adapters={"granola": FakeAdapter("granola", raw)},
        interpreter=interpreter,
        ledger=IntelligenceLedger(tmp_path / "ledger.sqlite"),
        linear_sink=FakeLinearSink(),
    )

    first = runner.run_once(sources=("granola",), create_linear=False, dry_run=True)
    second = runner.run_once(sources=("granola",), create_linear=False, dry_run=True)

    assert first.processed == 1
    assert first.interpreted == 1
    assert first.planned == 1
    assert first.skipped == 1
    assert second.processed == 1
    assert second.reused == 1
    assert second.interpreted == 0
    assert second.planned == 1
    assert interpreter.calls == 1


def test_forced_reinterpretation_preserves_prior_candidate_version_and_sink_record(tmp_path):
    raw = {
        "id": "granola-note-1",
        "title": "Integration review",
        "completed_at": "2026-07-07T12:00:00Z",
        "transcript": [{"text": "Configure the integration."}],
    }
    refs = (SourceRef(provider="granola", external_id="granola-note-1", timestamp=4),)
    versions = [
        [
            CandidateItem(
                kind="action_item",
                title="Configure integration",
                summary="Configure the first integration scope.",
                reason="Meeting follow-up.",
                confidence="high",
                sensitivity="normal",
                stable_id="integration-action",
                source_refs=refs,
            )
        ],
        [
            CandidateItem(
                kind="action_item",
                title="Configure integration",
                summary="Configure the corrected integration scope.",
                reason="Operator-requested reinterpretation.",
                confidence="high",
                sensitivity="normal",
                stable_id="integration-action",
                source_refs=refs,
            )
        ],
    ]
    ledger = IntelligenceLedger(tmp_path / "ledger.sqlite")
    interpreter = SequenceInterpreter(versions)
    runner = IntelligenceRunner(
        IntelligenceConfig(linear=IntelligenceLinearConfig(team_key="TRUE")),
        adapters={"granola": FakeAdapter("granola", raw)},
        interpreter=interpreter,
        ledger=ledger,
    )

    runner.run_once(sources=("granola",), dry_run=True)
    packet = normalize_recording(SourceRecording("granola", "granola-note-1", raw))
    first_key = candidate_key(packet, versions[0][0])
    ledger.record_sink_write(
        SinkWrite("linear", first_key, "TRUE-123", "https://linear/TRUE-123", "created")
    )
    runner.run_once(sources=("granola",), dry_run=True, force_reinterpret=True)

    rows = ledger.conn.execute(
        "SELECT summary FROM candidate_items WHERE meeting_key = ? ORDER BY interpretation_version",
        (packet.meeting_key,),
    ).fetchall()
    assert [row["summary"] for row in rows] == [
        "Configure the first integration scope.",
        "Configure the corrected integration scope.",
    ]
    assert ledger.sink_write_for("linear", first_key).external_id == "TRUE-123"
    assert ledger.candidates_for_packet(packet)[0].summary == "Configure the corrected integration scope."


def test_daemon_baseline_skips_existing_recordings_and_processes_only_new_ones(tmp_path):
    existing = {
        "id": "note-existing",
        "title": "Existing meeting",
        "completed_at": "2026-07-07T12:00:00Z",
        "transcript": "Existing follow-up.",
    }
    new = {
        "id": "note-new",
        "title": "New meeting",
        "completed_at": "2026-07-08T12:00:00Z",
        "transcript": "New follow-up.",
    }
    adapter = FakeAdapter("granola", existing)
    interpreter = PacketAwareInterpreter()
    runner = IntelligenceRunner(
        IntelligenceConfig(linear=IntelligenceLinearConfig(team_key="TRUE")),
        adapters={"granola": adapter},
        interpreter=interpreter,
        ledger=IntelligenceLedger(tmp_path / "ledger.sqlite"),
        linear_sink=FakeLinearSink(),
    )

    runner.initialize_sources(("granola",), limit=20)
    baseline = runner.run_once(sources=("granola",), dry_run=True, new_only=True)
    adapter.raw = new
    current = runner.run_once(sources=("granola",), dry_run=True, new_only=True)
    repeated = runner.run_once(sources=("granola",), dry_run=True, new_only=True)

    assert baseline.processed == 0
    assert current.processed == 1
    assert current.interpreted == 1
    assert repeated.processed == 0
    assert adapter.fetch_calls == 1
    assert interpreter.calls == 1


def test_daemon_baseline_skips_unsafe_title_without_blocking_startup_or_repoll(tmp_path):
    leaked = _fake_slack_secret()
    raw = {
        "id": "note-unsafe-title",
        "title": f"Integration credentials {leaked}",
        "completed_at": "2026-07-07T12:00:00Z",
        "transcript": "Do not process this meeting.",
    }
    adapter = FakeAdapter("granola", raw)
    ledger = IntelligenceLedger(tmp_path / "ledger.sqlite")
    runner = IntelligenceRunner(
        IntelligenceConfig(linear=IntelligenceLinearConfig(team_key="TRUE")),
        adapters={"granola": adapter},
        interpreter=FakeInterpreter([]),
        ledger=ledger,
    )

    runner.initialize_sources(("granola",), limit=20)
    first_poll = runner.run_once(sources=("granola",), dry_run=True, new_only=True)
    second_poll = runner.run_once(sources=("granola",), dry_run=True, new_only=True)

    assert ledger.source_poll_initialized("granola") is True
    assert first_poll.processed == 0
    assert first_poll.errors == ()
    assert second_poll.errors == ()
    assert adapter.fetch_calls == 0
    database_dump = "\n".join(ledger.conn.iterdump())
    assert leaked not in database_dump


@pytest.mark.parametrize(
    ("provider", "participant_field"),
    [
        ("granola", {"attendees": [{"name": "Someone Else", "email": "else@example.com"}]}),
        ("grain", {"participants": [{"name": "Someone Else", "email": "else@example.com"}]}),
        ("granola", {"attendees": [{"name": "Someone Without Email"}]}),
        ("grain", {"participants": [{"name": "Someone Without Email"}]}),
    ],
)
@pytest.mark.parametrize("review_before_linear", [False, True])
def test_runner_filters_unattended_meetings_before_interpretation_and_all_sinks(
    tmp_path,
    provider,
    participant_field,
    review_before_linear,
):
    raw = {
        "id": f"{provider}-unattended",
        "title": "Someone else's meeting",
        "completed_at": "2026-07-07T12:00:00Z",
        "transcript": "Create a follow-up ticket.",
        **participant_field,
    }
    adapter = FakeAdapter(provider, raw)
    interpreter = PacketAwareInterpreter()
    linear_sink = FakeLinearSink()
    slack_sink = FakeSlackReviewSink()
    runner = IntelligenceRunner(
        IntelligenceConfig(
            participant_emails=("me@example.com",),
            linear=IntelligenceLinearConfig(team_key="TRUE"),
            slack=IntelligenceSlackConfig(channel="C123", review_before_linear=review_before_linear),
        ),
        adapters={provider: adapter},
        interpreter=interpreter,
        ledger=IntelligenceLedger(tmp_path / "ledger.sqlite"),
        linear_sink=linear_sink,
        slack_review_sink=slack_sink,
    )

    first = runner.run_once(
        sources=(provider,),
        create_linear=True,
        dry_run=False,
        new_only=True,
    )
    second = runner.run_once(
        sources=(provider,),
        create_linear=True,
        dry_run=False,
        new_only=True,
    )

    assert first.processed == 0
    assert first.interpreted == 0
    assert second.processed == 0
    assert adapter.fetch_calls == 1
    assert interpreter.calls == 0
    assert linear_sink.created == []
    assert slack_sink.posted == []


@pytest.mark.parametrize("provider,participant_key", [("granola", "attendees"), ("grain", "participants")])
def test_runner_accepts_attended_meetings_with_trimmed_case_insensitive_email(
    tmp_path,
    provider,
    participant_key,
):
    raw = {
        "id": f"{provider}-attended",
        "title": "My client meeting",
        "completed_at": "2026-07-07T12:00:00Z",
        "transcript": "Create a follow-up ticket.",
        participant_key: [{"name": "Me", "email": "me@example.com"}],
    }
    interpreter = PacketAwareInterpreter()
    runner = IntelligenceRunner(
        IntelligenceConfig(
            participant_emails=("  ME@EXAMPLE.COM  ",),
            linear=IntelligenceLinearConfig(team_key="TRUE"),
        ),
        adapters={provider: FakeAdapter(provider, raw)},
        interpreter=interpreter,
        ledger=IntelligenceLedger(tmp_path / "ledger.sqlite"),
        linear_sink=FakeLinearSink(),
    )

    result = runner.run_once(sources=(provider,), dry_run=True)

    assert result.processed == 1
    assert result.interpreted == 1
    assert interpreter.calls == 1


def test_run_daemon_initializes_sources_before_new_only_polling(monkeypatch):
    calls = []

    class StopDaemon(Exception):
        pass

    class FakeDaemonRunner:
        def initialize_sources(self, sources, *, limit):
            calls.append(("initialize", tuple(sources), limit))

        def run_once(self, **kwargs):
            calls.append(("poll", kwargs))

    monkeypatch.setattr(runner_module, "FileLock", nullcontext)
    monkeypatch.setattr(
        runner_module.time,
        "sleep",
        lambda interval: (_ for _ in ()).throw(StopDaemon),
    )

    with pytest.raises(StopDaemon):
        runner_module.run_daemon(
            FakeDaemonRunner(),
            sources=("granola",),
            interval_seconds=60,
            create_linear=False,
            dry_run=False,
            limit=20,
            review_slack=True,
        )

    assert calls == [
        ("initialize", ("granola",), 20),
        (
            "poll",
            {
                "sources": ("granola",),
                "create_linear": False,
                "dry_run": False,
                "limit": 20,
                "review_slack": True,
                "new_only": True,
            },
        ),
    ]


def test_runner_records_linear_write_and_skips_duplicate_write_from_ledger(tmp_path):
    raw = {
        "id": "grain-recording-1",
        "title": "Product feedback",
        "completed_at": "2026-07-07T12:00:00Z",
        "url": "https://grain.com/share/grain-recording-1",
        "transcript": [{"text": "Can you remind us to send the mockups?", "start_time": 30}],
    }
    candidate = CandidateItem(
        kind="reminder",
        title="Send mockups",
        summary="The team needs a reminder to send mockups.",
        reason="This is a follow-up from the meeting.",
        confidence="high",
        sensitivity="normal",
        source_refs=(SourceRef(provider="grain", external_id="grain-recording-1", timestamp=30),),
    )
    sink = FakeLinearSink()
    runner = IntelligenceRunner(
        IntelligenceConfig(linear=IntelligenceLinearConfig(team_key="TRUE")),
        adapters={"granola": FakeAdapter("granola", raw)},
        interpreter=FakeInterpreter([candidate]),
        ledger=IntelligenceLedger(tmp_path / "ledger.sqlite"),
        linear_sink=sink,
    )

    first = runner.run_once(sources=("granola",), create_linear=True, dry_run=False)
    second = runner.run_once(sources=("granola",), create_linear=True, dry_run=False)

    assert first.written == 1
    assert second.written == 0
    assert second.skipped == 1
    assert len(sink.created) == 1


def test_runner_routes_linear_candidates_to_slack_review_when_required(tmp_path):
    raw = {
        "id": "granola-note-1",
        "title": "Client kickoff",
        "completed_at": "2026-07-07T12:00:00Z",
        "public_url": "https://granola.ai/notes/granola-note-1",
        "transcript": [{"text": "Please file the follow-up ticket.", "start_time": 12}],
    }
    candidate = CandidateItem(
        kind="action_item",
        title="File follow-up ticket",
        summary="A follow-up ticket should be filed from the meeting.",
        reason="The team explicitly asked for a ticket.",
        confidence="high",
        sensitivity="normal",
        source_refs=(SourceRef(provider="granola", external_id="granola-note-1", timestamp=12),),
    )
    linear_sink = FakeLinearSink()
    slack_review_sink = FakeSlackReviewSink()
    ledger = IntelligenceLedger(tmp_path / "ledger.sqlite")
    runner = IntelligenceRunner(
        IntelligenceConfig(
            linear=IntelligenceLinearConfig(team_key="TRUE"),
            slack=IntelligenceSlackConfig(channel="C123", review_before_linear=True),
        ),
        adapters={"granola": FakeAdapter("granola", raw)},
        interpreter=FakeInterpreter([candidate]),
        ledger=ledger,
        linear_sink=linear_sink,
        slack_review_sink=slack_review_sink,
    )

    result = runner.run_once(sources=("granola",), create_linear=True, dry_run=False)

    assert result.written == 0
    assert result.reviewed == 1
    assert result.skipped == 0
    assert len(linear_sink.created) == 0
    assert len(slack_review_sink.posted) == 1
    queued = ledger.review_item_for(slack_review_sink.posted[0].candidate_key)
    assert queued is not None
    assert queued.status == "pending"
    assert queued.plan.title == "File follow-up ticket"


def test_approve_pending_review_creates_linear_once(tmp_path):
    raw = {
        "id": "granola-note-1",
        "title": "Client kickoff",
        "completed_at": "2026-07-07T12:00:00Z",
        "public_url": "https://granola.ai/notes/granola-note-1",
        "transcript": [{"text": "Please file the follow-up ticket.", "start_time": 12}],
    }
    candidate = CandidateItem(
        kind="action_item",
        title="File follow-up ticket",
        summary="A follow-up ticket should be filed from the meeting.",
        reason="The team explicitly asked for a ticket.",
        confidence="high",
        sensitivity="normal",
        source_refs=(SourceRef(provider="granola", external_id="granola-note-1", timestamp=12),),
    )
    linear_sink = FakeLinearSink()
    slack_review_sink = FakeSlackReviewSink()
    ledger = IntelligenceLedger(tmp_path / "ledger.sqlite")
    runner = IntelligenceRunner(
        IntelligenceConfig(
            linear=IntelligenceLinearConfig(team_key="TRUE"),
            slack=IntelligenceSlackConfig(channel="C123", review_before_linear=True),
        ),
        adapters={"granola": FakeAdapter("granola", raw)},
        interpreter=FakeInterpreter([candidate]),
        ledger=ledger,
        linear_sink=linear_sink,
        slack_review_sink=slack_review_sink,
    )
    runner.run_once(sources=("granola",), create_linear=True, dry_run=False)
    candidate_key = slack_review_sink.posted[0].candidate_key

    first = runner.approve_review(candidate_key)
    second = runner.approve_review(candidate_key)

    assert first.external_id == "TRUE-1"
    assert second.external_id == "TRUE-1"
    assert len(linear_sink.created) == 1
    assert ledger.review_item_for(candidate_key).status == "created"
    lineage = ledger.conn.execute(
        "SELECT meeting_key, content_hash, interpretation_version FROM review_items WHERE candidate_key = ?",
        (candidate_key,),
    ).fetchone()
    assert all(value is not None for value in lineage)


def test_approve_review_rejects_legacy_secret_plan_before_linear_write(tmp_path):
    packet = normalize_recording(
        SourceRecording(
            provider="granola",
            external_id="legacy-note",
            raw={"id": "legacy-note", "title": "Legacy note", "transcript": "Create a ticket."},
        )
    )
    candidate = CandidateItem(
        kind="action_item",
        title="Create ticket",
        summary="Create the approved ticket.",
        reason="Meeting follow-up.",
        confidence="high",
        sensitivity="normal",
        source_refs=(SourceRef(provider="granola", external_id="legacy-note"),),
    )
    plan = plan_linear_issues(packet, [candidate], linear_config=IntelligenceLinearConfig(team_key="TRUE"))[0]
    ledger = IntelligenceLedger(tmp_path / "ledger.sqlite")
    review_write = SinkWrite("slack_review", plan.candidate_key, "C123:1.0", None)
    ledger.record_review_item(plan, review_write)
    payload = asdict(plan)
    payload["body"] = f"api_key={_fake_model_secret()}"
    payload["candidate"]["summary"] = f"api_key={_fake_model_secret()}"
    ledger.conn.execute(
        "UPDATE review_items SET plan_json = ? WHERE candidate_key = ?",
        (json.dumps(payload, sort_keys=True), plan.candidate_key),
    )
    ledger.conn.commit()
    linear = FakeLinearSink()
    runner = IntelligenceRunner(
        IntelligenceConfig(linear=IntelligenceLinearConfig(team_key="TRUE")),
        adapters={},
        ledger=ledger,
        linear_sink=linear,
    )

    with pytest.raises(ValueError, match="review plan contains credential or secret material"):
        runner.approve_review(plan.candidate_key)

    assert linear.created == []
    assert ledger.review_item_for(plan.candidate_key).status == "pending"
    assert ledger.sink_write_for("linear", plan.candidate_key) is None


def test_approve_review_claim_blocks_overlapping_cross_instance_creation(tmp_path):
    packet = normalize_recording(
        SourceRecording(
            provider="granola",
            external_id="note-claim",
            raw={"id": "note-claim", "title": "Claim test", "transcript": "Create one ticket."},
        )
    )
    candidate = CandidateItem(
        kind="action_item",
        title="Create one ticket",
        summary="Only one issue should be created.",
        reason="The meeting requested it.",
        confidence="high",
        sensitivity="normal",
        source_refs=(SourceRef(provider="granola", external_id="note-claim"),),
    )
    plan = plan_linear_issues(packet, [candidate], linear_config=IntelligenceLinearConfig(team_key="TRUE"))[0]
    ledger_path = tmp_path / "ledger.sqlite"
    first_ledger = IntelligenceLedger(ledger_path)
    first_ledger.record_review_item(
        plan,
        SinkWrite(sink="slack_review", candidate_key=plan.candidate_key, external_id="C123:1.0", external_url=None),
    )
    second_runner = IntelligenceRunner(
        IntelligenceConfig(linear=IntelligenceLinearConfig(team_key="TRUE")),
        adapters={},
        ledger=IntelligenceLedger(ledger_path),
        linear_sink=FakeLinearSink(),
    )

    class ReentrantLinearSink(FakeLinearSink):
        def create_issue(self, issue_plan):
            with pytest.raises(RuntimeError, match="being created"):
                second_runner.approve_review(issue_plan.candidate_key)
            return super().create_issue(issue_plan)

    sink = ReentrantLinearSink()
    first_runner = IntelligenceRunner(
        IntelligenceConfig(linear=IntelligenceLinearConfig(team_key="TRUE")),
        adapters={},
        ledger=first_ledger,
        linear_sink=sink,
    )

    write = first_runner.approve_review(plan.candidate_key)

    assert write.external_id == "TRUE-1"
    assert len(sink.created) == 1
    assert second_runner.ledger.review_item_for(plan.candidate_key).status == "created"


def test_approve_review_reuses_existing_linear_write_when_review_row_is_missing(tmp_path):
    ledger = IntelligenceLedger(tmp_path / "ledger.sqlite")
    write = SinkWrite("linear", "candidate-existing", "TRUE-123", "https://linear/TRUE-123")
    ledger.record_sink_write(write)
    linear = FakeLinearSink()
    runner = IntelligenceRunner(
        IntelligenceConfig(linear=IntelligenceLinearConfig(team_key="TRUE")),
        adapters={},
        ledger=ledger,
        linear_sink=linear,
    )

    result = runner.approve_review("candidate-existing")

    assert result == write
    assert linear.created == []


def test_reject_pending_review_prevents_linear_creation(tmp_path):
    packet = normalize_recording(
        SourceRecording(
            provider="granola",
            external_id="note-1",
            raw={"id": "note-1", "title": "Client call", "transcript": "File a follow-up ticket."},
        )
    )
    candidate = CandidateItem(
        kind="action_item",
        title="File follow-up ticket",
        summary="A follow-up ticket should be filed.",
        reason="The team requested it.",
        confidence="high",
        sensitivity="normal",
        source_refs=(SourceRef(provider="granola", external_id="note-1"),),
    )
    plan = plan_linear_issues(packet, [candidate], linear_config=IntelligenceLinearConfig(team_key="TRUE"))[0]
    ledger = IntelligenceLedger(tmp_path / "ledger.sqlite")
    ledger.record_review_item(
        plan,
        SinkWrite(sink="slack_review", candidate_key=plan.candidate_key, external_id="C123:1.0", external_url=None),
    )
    linear_sink = FakeLinearSink()
    runner = IntelligenceRunner(
        IntelligenceConfig(linear=IntelligenceLinearConfig(team_key="TRUE")),
        adapters={},
        ledger=ledger,
        linear_sink=linear_sink,
    )

    rejected = runner.reject_review(plan.candidate_key)

    assert rejected.status == "rejected"
    assert ledger.review_item_for(plan.candidate_key).status == "rejected"
    with pytest.raises(RuntimeError, match="rejected"):
        runner.approve_review(plan.candidate_key)
    assert linear_sink.created == []


def test_edit_pending_review_updates_the_eventual_linear_issue(tmp_path):
    packet = normalize_recording(
        SourceRecording(
            provider="granola",
            external_id="note-1",
            raw={
                "id": "note-1",
                "title": "Client call",
                "public_url": "https://granola.ai/notes/note-1",
                "transcript": "File a follow-up ticket.",
            },
        )
    )
    candidate = CandidateItem(
        kind="action_item",
        title="File follow-up ticket",
        summary="A follow-up ticket should be filed.",
        reason="The team requested it.",
        confidence="high",
        sensitivity="normal",
        source_refs=(SourceRef(provider="granola", external_id="note-1"),),
    )
    plan = plan_linear_issues(packet, [candidate], linear_config=IntelligenceLinearConfig(team_key="TRUE"))[0]
    ledger = IntelligenceLedger(tmp_path / "ledger.sqlite")
    ledger.record_review_item(
        plan,
        SinkWrite(sink="slack_review", candidate_key=plan.candidate_key, external_id="C123:1.0", external_url=None),
    )
    linear_sink = FakeLinearSink()
    runner = IntelligenceRunner(
        IntelligenceConfig(linear=IntelligenceLinearConfig(team_key="TRUE")),
        adapters={},
        ledger=ledger,
        linear_sink=linear_sink,
    )

    edited = runner.edit_review(
        plan.candidate_key,
        title="Clarify follow-up scope",
        summary="Clarify the scope before implementation.",
        reason="The meeting identified an unresolved scope question.",
    )
    write = runner.approve_review(plan.candidate_key)

    assert edited.status == "pending"
    assert edited.plan.title == "Clarify follow-up scope"
    assert edited.plan.candidate.summary == "Clarify the scope before implementation."
    assert edited.plan.candidate.reason == "The meeting identified an unresolved scope question."
    assert "Meeting: Client call" in edited.plan.body
    assert "https://granola.ai/notes/note-1" in edited.plan.body
    assert "Clarify the scope before implementation." in edited.plan.body
    assert write.external_id == "TRUE-1"
    assert linear_sink.created[0] == edited.plan


def test_runner_records_slack_review_failure_without_linear_write(tmp_path):
    raw = {
        "id": "granola-note-1",
        "title": "Client kickoff",
        "completed_at": "2026-07-07T12:00:00Z",
        "transcript": [{"text": "Please file the follow-up ticket.", "start_time": 12}],
    }
    candidate = CandidateItem(
        kind="action_item",
        title="File follow-up ticket",
        summary="A follow-up ticket should be filed from the meeting.",
        reason="The team explicitly asked for a ticket.",
        confidence="high",
        sensitivity="normal",
        source_refs=(SourceRef(provider="granola", external_id="granola-note-1", timestamp=12),),
    )
    linear_sink = FakeLinearSink()
    runner = IntelligenceRunner(
        IntelligenceConfig(
            linear=IntelligenceLinearConfig(team_key="TRUE"),
            slack=IntelligenceSlackConfig(channel="C123", review_before_linear=True),
        ),
        adapters={"granola": FakeAdapter("granola", raw)},
        interpreter=FakeInterpreter([candidate]),
        ledger=IntelligenceLedger(tmp_path / "ledger.sqlite"),
        linear_sink=linear_sink,
        slack_review_sink=FailingSlackReviewSink(),
    )

    result = runner.run_once(sources=("granola",), create_linear=True, dry_run=False)

    assert result.written == 0
    assert result.reviewed == 0
    assert len(linear_sink.created) == 0
    assert any("slack unavailable" in error for error in result.errors)


def test_runner_records_source_list_errors_without_writes(tmp_path):
    class FailingAdapter:
        def list_completed(self, *, limit: int):
            raise RuntimeError("provider unavailable")

    linear_sink = FakeLinearSink()
    runner = IntelligenceRunner(
        IntelligenceConfig(linear=IntelligenceLinearConfig(team_key="TRUE")),
        adapters={"granola": FailingAdapter()},
        interpreter=FakeInterpreter([]),
        ledger=IntelligenceLedger(tmp_path / "ledger.sqlite"),
        linear_sink=linear_sink,
    )

    result = runner.run_once(sources=("granola",), create_linear=True, dry_run=False)

    assert result.processed == 0
    assert result.written == 0
    assert len(linear_sink.created) == 0
    assert result.errors == ("granola: list failed: provider unavailable",)


def test_runner_dedupes_equivalent_granola_and_grain_meetings(tmp_path):
    common = {
        "title": "Migration review",
        "started_at": "2026-07-07T12:00:00Z",
        "participants": ["client@example.com", "pm@example.com"],
        "transcript": [{"text": "Please send the migration plan.", "start_time": 18}],
    }
    granola = {"id": "granola-note-1", "public_url": "https://granola.ai/notes/1", **common}
    grain = {"id": "grain-recording-1", "url": "https://grain.com/share/1", **common}
    sink = FakeLinearSink()
    interpreter = PacketAwareInterpreter()
    runner = IntelligenceRunner(
        IntelligenceConfig(linear=IntelligenceLinearConfig(team_key="TRUE")),
        adapters={
            "granola": FakeAdapter("granola", granola),
            "grain": FakeAdapter("grain", grain),
        },
        interpreter=interpreter,
        ledger=IntelligenceLedger(tmp_path / "ledger.sqlite"),
        linear_sink=sink,
    )

    result = runner.run_once(sources=("granola", "grain"), create_linear=True, dry_run=False)

    assert result.processed == 2
    assert result.planned == 2
    assert result.written == 1
    assert result.skipped == 1
    assert interpreter.calls == 2
    assert len(sink.created) == 1


def test_cross_provider_dedupe_tolerates_nearby_provider_start_times(tmp_path):
    common = {
        "title": "Migration review",
        "participants": ["client@example.com", "pm@example.com"],
        "transcript": [{"text": "Please send the migration plan.", "start_time": 18}],
    }
    granola = {"id": "granola-note-1", "started_at": "2026-07-07T12:00:59Z", **common}
    grain = {"id": "grain-recording-1", "started_at": "2026-07-07T12:01:01Z", **common}
    sink = FakeLinearSink()
    runner = IntelligenceRunner(
        IntelligenceConfig(linear=IntelligenceLinearConfig(team_key="TRUE")),
        adapters={
            "granola": FakeAdapter("granola", granola),
            "grain": FakeAdapter("grain", grain),
        },
        interpreter=PacketAwareInterpreter(),
        ledger=IntelligenceLedger(tmp_path / "ledger.sqlite"),
        linear_sink=sink,
    )

    result = runner.run_once(sources=("granola", "grain"), create_linear=True, dry_run=False)

    assert result.planned == 2
    assert result.written == 1
    assert result.skipped == 1
    assert len(sink.created) == 1


def test_cross_provider_duplicate_candidates_remain_cached_per_meeting(tmp_path):
    common = {
        "title": "Migration review",
        "started_at": "2026-07-07T12:00:00Z",
        "participants": ["client@example.com", "pm@example.com"],
        "transcript": [{"text": "Please send the migration plan.", "start_time": 18}],
    }
    runner = IntelligenceRunner(
        IntelligenceConfig(linear=IntelligenceLinearConfig(team_key="TRUE")),
        adapters={
            "granola": FakeAdapter("granola", {"id": "granola-note-1", **common}),
            "grain": FakeAdapter("grain", {"id": "grain-recording-1", **common}),
        },
        interpreter=PacketAwareInterpreter(),
        ledger=IntelligenceLedger(tmp_path / "ledger.sqlite"),
        linear_sink=FakeLinearSink(),
    )

    first = runner.run_once(sources=("granola", "grain"), create_linear=False, dry_run=True)
    second = runner.run_once(sources=("granola", "grain"), create_linear=False, dry_run=True)

    assert first.interpreted == 2
    assert first.planned == 2
    assert second.reused == 2
    assert second.interpreted == 0
    assert second.planned == 2


def test_ledger_migrates_old_global_candidate_key_schema(tmp_path):
    path = tmp_path / "ledger.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE candidate_items (
          candidate_key TEXT PRIMARY KEY,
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
          created_at TEXT NOT NULL
        );
        INSERT INTO candidate_items VALUES (
          'candidate-1', 'granola:note-1', 'hash-1', NULL, 'action_item',
          'Follow up', 'Follow up with client.', 'Meeting follow-up.',
          'high', 'normal', '[]', '2026-07-07T00:00:00+00:00'
        );
        """
    )
    conn.commit()
    conn.close()

    ledger = IntelligenceLedger(path)
    rows = ledger.conn.execute("PRAGMA table_info(candidate_items)").fetchall()
    pk_columns = [row["name"] for row in sorted(rows, key=lambda row: row["pk"]) if row["pk"]]

    assert pk_columns == ["meeting_key", "content_hash", "interpretation_version", "candidate_key"]
    assert ledger.conn.execute("SELECT COUNT(*) FROM candidate_items").fetchone()[0] == 1
    assert ledger.conn.execute("SELECT interpretation_version FROM candidate_items").fetchone()[0] == 1


def test_ledger_recovers_interrupted_candidate_table_migration(tmp_path):
    path = tmp_path / "ledger.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE candidate_items_legacy (
          candidate_key TEXT PRIMARY KEY,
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
          created_at TEXT NOT NULL
        );
        INSERT INTO candidate_items_legacy VALUES (
          'candidate-1', 'granola:note-1', 'hash-1', NULL, 'action_item',
          'Follow up', 'Follow up with client.', 'Meeting follow-up.',
          'high', 'normal', '[]', '2026-07-07T00:00:00+00:00'
        );
        CREATE TABLE candidate_items (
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
        """
    )
    conn.commit()
    conn.close()

    ledger = IntelligenceLedger(path)

    assert ledger.conn.execute("SELECT COUNT(*) FROM candidate_items").fetchone()[0] == 1
    assert ledger.conn.execute("SELECT interpretation_version FROM candidate_items").fetchone()[0] == 1
    assert ledger.conn.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'candidate_items_legacy'"
    ).fetchone()[0] == 0


def test_candidate_cache_updates_when_content_hash_changes_but_candidate_key_stays_stable(tmp_path):
    raw = {
        "id": "granola-note-1",
        "title": "Migration review",
        "started_at": "2026-07-07T12:00:00Z",
        "participants": ["client@example.com"],
        "transcript": [{"text": "Please send the migration plan.", "start_time": 18}],
    }
    adapter = FakeAdapter("granola", raw)
    candidate = CandidateItem(
        kind="action_item",
        title="Send migration plan",
        summary="Send the client the migration plan.",
        reason="This was committed as a follow-up.",
        confidence="high",
        sensitivity="normal",
        source_refs=(SourceRef(provider="granola", external_id="granola-note-1", timestamp=18),),
    )
    interpreter = FakeInterpreter([candidate])
    runner = IntelligenceRunner(
        IntelligenceConfig(linear=IntelligenceLinearConfig(team_key="TRUE")),
        adapters={"granola": adapter},
        interpreter=interpreter,
        ledger=IntelligenceLedger(tmp_path / "ledger.sqlite"),
        linear_sink=FakeLinearSink(),
    )

    first = runner.run_once(sources=("granola",), create_linear=False, dry_run=True)
    adapter.raw = {
        **raw,
        "transcript": [
            {"text": "Please send the migration plan.", "start_time": 18},
            {"text": "Thanks everyone.", "start_time": 42},
        ],
    }
    second = runner.run_once(sources=("granola",), create_linear=False, dry_run=True)
    third = runner.run_once(sources=("granola",), create_linear=False, dry_run=True)

    assert first.interpreted == 1
    assert second.interpreted == 1
    assert third.reused == 1
    assert third.planned == 1
    assert interpreter.calls == 2


def test_reworded_stable_candidate_after_content_change_does_not_duplicate_linear_write(tmp_path):
    raw = {
        "id": "granola-note-1",
        "title": "Migration review",
        "started_at": "2026-07-07T12:00:00Z",
        "participants": ["client@example.com"],
        "transcript": [{"text": "Please send the migration plan.", "start_time": 18}],
    }
    adapter = FakeAdapter("granola", raw)
    first_candidate = CandidateItem(
        kind="action_item",
        title="Send migration plan",
        summary="Send the client the migration plan.",
        reason="This was committed as a follow-up.",
        confidence="high",
        sensitivity="normal",
        stable_id="send-migration-plan",
        source_refs=(SourceRef(provider="granola", external_id="granola-note-1", timestamp=18),),
    )
    reworded_candidate = CandidateItem(
        kind="action_item",
        title="Share migration plan with client",
        summary="The client should receive the migration plan.",
        reason="The follow-up was repeated in the updated notes.",
        confidence="high",
        sensitivity="normal",
        stable_id="send-migration-plan",
        source_refs=(SourceRef(provider="granola", external_id="granola-note-1", timestamp=18),),
    )
    sink = FakeLinearSink()
    runner = IntelligenceRunner(
        IntelligenceConfig(linear=IntelligenceLinearConfig(team_key="TRUE")),
        adapters={"granola": adapter},
        interpreter=SequenceInterpreter([[first_candidate], [reworded_candidate]]),
        ledger=IntelligenceLedger(tmp_path / "ledger.sqlite"),
        linear_sink=sink,
    )

    first = runner.run_once(sources=("granola",), create_linear=True, dry_run=False)
    adapter.raw = {
        **raw,
        "transcript": [
            {"text": "Please send the migration plan.", "start_time": 18},
            {"text": "Confirm it goes to the client.", "start_time": 45},
        ],
    }
    second = runner.run_once(sources=("granola",), create_linear=True, dry_run=False)

    assert first.written == 1
    assert second.interpreted == 1
    assert second.written == 0
    assert second.skipped == 1
    assert len(sink.created) == 1


def test_distinct_unstable_candidates_with_same_anchor_do_not_collapse(tmp_path):
    raw = {
        "id": "granola-note-1",
        "title": "Planning",
        "transcript": [{"text": "Please send the plan and schedule the review.", "start_time": 18}],
    }
    candidates = [
        CandidateItem(
            kind="action_item",
            title="Send plan",
            summary="Send the plan to the client.",
            reason="Meeting follow-up.",
            confidence="high",
            sensitivity="normal",
            source_refs=(SourceRef(provider="granola", external_id="granola-note-1", timestamp=18),),
        ),
        CandidateItem(
            kind="action_item",
            title="Schedule review",
            summary="Schedule the review with the client.",
            reason="Meeting follow-up.",
            confidence="high",
            sensitivity="normal",
            source_refs=(SourceRef(provider="granola", external_id="granola-note-1", timestamp=18),),
        ),
    ]
    sink = FakeLinearSink()
    runner = IntelligenceRunner(
        IntelligenceConfig(linear=IntelligenceLinearConfig(team_key="TRUE")),
        adapters={"granola": FakeAdapter("granola", raw)},
        interpreter=FakeInterpreter(candidates),
        ledger=IntelligenceLedger(tmp_path / "ledger.sqlite"),
        linear_sink=sink,
    )

    result = runner.run_once(sources=("granola",), create_linear=True, dry_run=False)

    assert result.planned == 2
    assert result.written == 2
    assert len({plan.candidate_key for plan in sink.created}) == 2


def test_planner_only_creates_safe_candidate_linear_issues():
    packet = normalize_recording(
        SourceRecording(
            provider="granola",
            external_id="note-1",
            raw={"id": "note-1", "title": "Roadmap", "transcript": "Ship the dashboard."},
        )
    )
    candidates = [
        CandidateItem(
            kind="feature_request",
            title="Build dashboard",
            summary="Client wants a dashboard.",
            reason="Potential product request.",
            confidence="high",
            sensitivity="normal",
            source_refs=(SourceRef(provider="granola", external_id="note-1", timestamp=4),),
        ),
        CandidateItem(
            kind="context",
            title="Client likes CSVs",
            summary="Context only.",
            reason="Useful knowledge.",
            confidence="high",
            sensitivity="normal",
            source_refs=(SourceRef(provider="granola", external_id="note-1", timestamp=5),),
        ),
        CandidateItem(
            kind="bug",
            title="Private bug",
            summary="Private detail.",
            reason="Sensitive.",
            confidence="high",
            sensitivity="private",
            source_refs=(SourceRef(provider="granola", external_id="note-1", timestamp=6),),
        ),
        CandidateItem(
            kind="action_item",
            title="Maybe do this",
            summary="Unclear ask.",
            reason="Low confidence.",
            confidence="low",
            sensitivity="normal",
            source_refs=(SourceRef(provider="granola", external_id="note-1", timestamp=7),),
        ),
    ]

    plans = plan_linear_issues(packet, candidates, linear_config=IntelligenceLinearConfig(team_key="TRUE"))

    assert [plan.title for plan in plans] == ["Build dashboard"]
    assert "https://" not in plans[0].body
    assert "<!-- hermes-intel:candidate_key=" in plans[0].body


@pytest.mark.parametrize(
    "leaked_text",
    [
        f"Slack token {_fake_slack_secret()}",
        f"api_key={_fake_model_secret()}",
        "Authorization: Bearer abcdefghijklmnopqrstuvwxyz123456",
        "-----BEGIN PRIVATE KEY-----\nsecret material\n-----END PRIVATE KEY-----",
    ],
)
def test_planner_blocks_obvious_secret_leakage_even_when_model_marks_normal(leaked_text):
    packet = normalize_recording(
        SourceRecording(
            provider="granola",
            external_id="note-1",
            raw={"id": "note-1", "title": "Roadmap", "transcript": "Discuss the migration."},
        )
    )
    candidate = CandidateItem(
        kind="action_item",
        title="Configure integration",
        summary=leaked_text,
        reason="Meeting follow-up.",
        confidence="high",
        sensitivity="normal",
        source_refs=(SourceRef(provider="granola", external_id="note-1", timestamp=4),),
    )

    plans = plan_linear_issues(packet, [candidate], linear_config=IntelligenceLinearConfig(team_key="TRUE"))

    assert plans == []


def test_runner_does_not_persist_candidate_with_obvious_secret(tmp_path):
    raw = {
        "id": "granola-note-1",
        "title": "Integration review",
        "completed_at": "2026-07-07T12:00:00Z",
        "transcript": [{"text": "Configure the integration."}],
    }
    candidate = CandidateItem(
        kind="action_item",
        title="Configure integration",
        summary=f"Use Slack token {_fake_slack_secret()}",
        reason="Meeting follow-up.",
        confidence="high",
        sensitivity="normal",
        source_refs=(SourceRef(provider="granola", external_id="granola-note-1", timestamp=4),),
    )
    ledger = IntelligenceLedger(tmp_path / "ledger.sqlite")
    runner = IntelligenceRunner(
        IntelligenceConfig(linear=IntelligenceLinearConfig(team_key="TRUE")),
        adapters={"granola": FakeAdapter("granola", raw)},
        interpreter=FakeInterpreter([candidate]),
        ledger=ledger,
    )

    result = runner.run_once(sources=("granola",), dry_run=True)

    assert result.planned == 0
    assert ledger.candidates_for_packet(normalize_recording(SourceRecording("granola", "granola-note-1", raw))) == []


def test_runner_rejects_secret_bearing_packet_metadata_before_ledger_write(tmp_path):
    leaked = _fake_slack_secret()
    raw = {
        "id": "granola-note-1",
        "title": "Integration review",
        "url": f"https://example.invalid/meeting?token={leaked}",
        "completed_at": "2026-07-07T12:00:00Z",
        "transcript": [{"text": "Configure the integration."}],
    }
    ledger = IntelligenceLedger(tmp_path / "ledger.sqlite")
    runner = IntelligenceRunner(
        IntelligenceConfig(linear=IntelligenceLinearConfig(team_key="TRUE")),
        adapters={"granola": FakeAdapter("granola", raw)},
        interpreter=FakeInterpreter([]),
        ledger=ledger,
    )

    result = runner.run_once(sources=("granola",), dry_run=True)

    assert result.processed == 0
    assert result.interpreted == 0
    assert result.errors == ("granola: blocked secret-like packet metadata",)
    rows = ledger.conn.execute("SELECT title, source_url FROM source_recordings").fetchall()
    assert rows == []


def test_runner_rejects_secret_bearing_external_id_before_any_sink_or_ledger_write(tmp_path):
    leaked_id = _fake_slack_secret()
    raw = {
        "id": leaked_id,
        "title": "Integration review",
        "completed_at": "2026-07-07T12:00:00Z",
        "transcript": [{"text": "Configure the integration."}],
    }
    candidate = CandidateItem(
        kind="action_item",
        title="Configure integration",
        summary="Configure the approved integration.",
        reason="Meeting follow-up.",
        confidence="high",
        sensitivity="normal",
        source_refs=(SourceRef(provider="granola", external_id="safe-ref", timestamp=4),),
    )
    ledger = IntelligenceLedger(tmp_path / "ledger.sqlite")
    slack = FakeSlackReviewSink()
    runner = IntelligenceRunner(
        IntelligenceConfig(
            linear=IntelligenceLinearConfig(team_key="TRUE"),
            slack=IntelligenceSlackConfig(channel="C123", review_before_linear=True),
        ),
        adapters={"granola": FakeAdapter("granola", raw)},
        interpreter=FakeInterpreter([candidate]),
        ledger=ledger,
        slack_review_sink=slack,
    )

    result = runner.run_once(sources=("granola",), review_slack=True, dry_run=False, new_only=True)

    assert result.processed == 0
    assert result.reviewed == 0
    assert slack.posted == []
    assert ledger.conn.execute("SELECT COUNT(*) FROM source_recordings").fetchone()[0] == 0
    assert ledger.conn.execute("SELECT COUNT(*) FROM observed_source_refs").fetchone()[0] == 0


def test_runner_removes_unsafe_candidate_rows_from_existing_cache(tmp_path):
    raw = {
        "id": "granola-note-1",
        "title": "Integration review",
        "completed_at": "2026-07-07T12:00:00Z",
        "transcript": [{"text": "Configure the integration."}],
    }
    packet = normalize_recording(SourceRecording("granola", "granola-note-1", raw))
    unsafe = CandidateItem(
        kind="action_item",
        title="Configure integration",
        summary=f"api_key={_fake_model_secret()}",
        reason="Meeting follow-up.",
        confidence="high",
        sensitivity="normal",
        source_refs=(SourceRef(provider="granola", external_id="granola-note-1", timestamp=4),),
    )
    ledger = IntelligenceLedger(tmp_path / "ledger.sqlite")
    ledger.record_packet(packet)
    ledger.conn.execute(
        """
        INSERT INTO candidate_items(
          candidate_key, meeting_key, content_hash, interpretation_version, stable_id, kind, title,
          summary, reason, confidence, sensitivity, source_refs_json, created_at
        ) VALUES (?, ?, ?, 1, NULL, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "legacy-unsafe-key",
            packet.meeting_key,
            packet.content_hash,
            unsafe.kind,
            unsafe.title,
            unsafe.summary,
            unsafe.reason,
            unsafe.confidence,
            unsafe.sensitivity,
            json.dumps([asdict(ref) for ref in unsafe.source_refs], sort_keys=True),
            "2026-07-07T00:00:00+00:00",
        ),
    )
    ledger.conn.execute(
        """
        UPDATE source_recordings
        SET interpreted_at = '2026-07-07T00:00:00+00:00', interpretation_version = 1,
            status = 'interpreted'
        WHERE meeting_key = ?
        """,
        (packet.meeting_key,),
    )
    ledger.conn.commit()
    interpreter = FakeInterpreter([])
    runner = IntelligenceRunner(
        IntelligenceConfig(linear=IntelligenceLinearConfig(team_key="TRUE")),
        adapters={"granola": FakeAdapter("granola", raw)},
        interpreter=interpreter,
        ledger=ledger,
    )

    result = runner.run_once(sources=("granola",), dry_run=True)

    assert result.interpreted == 1
    assert result.reused == 0
    assert interpreter.calls == 1
    assert ledger.conn.execute("SELECT COUNT(*) FROM candidate_items").fetchone()[0] == 0


def test_runner_purges_preexisting_secret_material_from_ledger(tmp_path):
    leaked_token = _fake_slack_secret()
    leaked_key = _fake_model_secret()
    legacy_packet = normalize_recording(
        SourceRecording(
            "granola",
            "legacy-note",
            {
                "id": "legacy-note",
                "title": f"Legacy integration {leaked_token}",
                "url": f"https://example.invalid/meeting?token={leaked_token}",
                "transcript": "Legacy meeting.",
            },
        )
    )
    safe_raw = {
        "id": "granola-note-1",
        "title": "Integration review",
        "completed_at": "2026-07-07T12:00:00Z",
        "transcript": [{"text": "Configure the integration."}],
    }
    safe_packet = normalize_recording(SourceRecording("granola", "granola-note-1", safe_raw))
    unsafe_candidate = CandidateItem(
        kind="action_item",
        title="Configure integration",
        summary=f"api_key={leaked_key}",
        reason="Meeting follow-up.",
        confidence="high",
        sensitivity="normal",
        source_refs=(SourceRef(provider="granola", external_id="granola-note-1", timestamp=4),),
    )
    path = tmp_path / "ledger.sqlite"
    ledger = IntelligenceLedger(path)
    ledger.conn.execute(
        """
        INSERT INTO source_recordings(
          meeting_key, provider, external_id, content_hash, duplicate_group_key, title,
          source_url, interpreted_at, interpretation_version, status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, 0, 'seen')
        """,
        (
            legacy_packet.meeting_key,
            legacy_packet.provider,
            legacy_packet.external_id,
            legacy_packet.content_hash,
            legacy_packet.duplicate_group_key,
            legacy_packet.title,
            legacy_packet.source_url,
        ),
    )
    ledger.record_packet(safe_packet)
    ledger.conn.execute(
        """
        INSERT INTO candidate_items(
          candidate_key, meeting_key, content_hash, interpretation_version, stable_id, kind, title,
          summary, reason, confidence, sensitivity, source_refs_json, created_at
        ) VALUES (?, ?, ?, 1, NULL, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "legacy-unsafe-key",
            safe_packet.meeting_key,
            safe_packet.content_hash,
            unsafe_candidate.kind,
            unsafe_candidate.title,
            unsafe_candidate.summary,
            unsafe_candidate.reason,
            unsafe_candidate.confidence,
            unsafe_candidate.sensitivity,
            json.dumps([asdict(ref) for ref in unsafe_candidate.source_refs], sort_keys=True),
            "2026-07-07T00:00:00+00:00",
        ),
    )
    ledger.conn.commit()
    runner = IntelligenceRunner(
        IntelligenceConfig(linear=IntelligenceLinearConfig(team_key="TRUE")),
        adapters={"granola": FakeAdapter("granola", safe_raw)},
        interpreter=FakeInterpreter([]),
        ledger=ledger,
    )

    result = runner.run_once(sources=("granola",), dry_run=True)

    assert result.errors == ()
    ledger.close()
    assert leaked_token.encode() not in path.read_bytes()
    assert leaked_key.encode() not in path.read_bytes()
    wal_path = path.with_name(f"{path.name}-wal")
    if wal_path.exists():
        wal_bytes = wal_path.read_bytes()
        assert leaked_token.encode() not in wal_bytes
        assert leaked_key.encode() not in wal_bytes


def test_runner_sanitizes_external_artifacts_before_secure_local_purge(tmp_path):
    class RemediationSlackSink(FakeSlackReviewSink):
        def __init__(self):
            super().__init__()
            self.sanitized = []

        def sanitize_message(self, external_id):
            self.sanitized.append(external_id)

    class RemediationLinearSink(FakeLinearSink):
        def __init__(self):
            super().__init__()
            self.sanitized = []

        def sanitize_issue(self, external_id):
            self.sanitized.append(external_id)

    raw = {
        "id": "granola-note-1",
        "title": "Integration review",
        "completed_at": "2026-07-07T12:00:00Z",
        "transcript": [{"text": "Configure the integration."}],
    }
    packet = normalize_recording(SourceRecording("granola", "granola-note-1", raw))
    candidate = CandidateItem(
        kind="action_item",
        title="Configure integration",
        summary="Configure the approved integration.",
        reason="Meeting follow-up.",
        confidence="high",
        sensitivity="normal",
        stable_id="integration-action",
        source_refs=(SourceRef(provider="granola", external_id="granola-note-1", timestamp=4),),
    )
    plan = plan_linear_issues(packet, [candidate], linear_config=IntelligenceLinearConfig(team_key="TRUE"))[0]
    ledger = IntelligenceLedger(tmp_path / "ledger.sqlite")
    ledger.record_packet(packet)
    ledger.record_candidates(packet, [(plan.candidate_key, candidate)])
    slack_write = SinkWrite("slack_review", plan.candidate_key, "C123:1712345678.000100", None, "created")
    ledger.record_sink_write(slack_write)
    ledger.record_review_item(plan, slack_write)
    ledger.record_sink_write(
        SinkWrite("linear", plan.candidate_key, "TRUE-123", "https://linear/TRUE-123", "created")
    )
    leaked = _fake_slack_secret()
    ledger.conn.execute(
        "UPDATE candidate_items SET summary = ? WHERE candidate_key = ?",
        (leaked, plan.candidate_key),
    )
    ledger.conn.execute(
        "UPDATE review_items SET plan_json = ? WHERE candidate_key = ?",
        (json.dumps({"summary": leaked}), plan.candidate_key),
    )
    ledger.conn.commit()
    slack = RemediationSlackSink()
    linear = RemediationLinearSink()
    runner = IntelligenceRunner(
        IntelligenceConfig(linear=IntelligenceLinearConfig(team_key="TRUE")),
        adapters={"granola": FakeAdapter("granola", raw)},
        interpreter=FakeInterpreter([]),
        ledger=ledger,
        linear_sink=linear,
        slack_review_sink=slack,
    )

    runner.run_once(sources=("granola",), dry_run=True)

    assert slack.sanitized == ["C123:1712345678.000100"]
    assert linear.sanitized == ["TRUE-123"]
    assert ledger.conn.execute("SELECT COUNT(*) FROM review_items").fetchone()[0] == 0
    assert ledger.conn.execute("SELECT COUNT(*) FROM sink_writes").fetchone()[0] == 0
    assert ledger.conn.execute("SELECT COUNT(*) FROM candidate_items WHERE summary = ?", (leaked,)).fetchone()[0] == 0


def test_remediation_preserves_safe_prior_artifacts_and_forces_current_reinterpretation(tmp_path):
    class RemediationSlackSink(FakeSlackReviewSink):
        def __init__(self):
            super().__init__()
            self.sanitized = []

        def sanitize_message(self, external_id):
            self.sanitized.append(external_id)

    class RemediationLinearSink(FakeLinearSink):
        def __init__(self):
            super().__init__()
            self.sanitized = []

        def sanitize_issue(self, external_id):
            self.sanitized.append(external_id)

    raw = {
        "id": "granola-note-1",
        "title": "Integration review",
        "completed_at": "2026-07-07T12:00:00Z",
        "transcript": [{"text": "Configure the integration."}],
    }
    packet = normalize_recording(SourceRecording("granola", "granola-note-1", raw))
    safe_candidate = CandidateItem(
        kind="action_item",
        title="Configure integration",
        summary="Configure the approved integration.",
        reason="Meeting follow-up.",
        confidence="high",
        sensitivity="normal",
        stable_id="integration-action",
        source_refs=(SourceRef(provider="granola", external_id="granola-note-1", timestamp=4),),
    )
    key = candidate_key(packet, safe_candidate)
    plan = plan_linear_issues(packet, [safe_candidate], linear_config=IntelligenceLinearConfig(team_key="TRUE"))[0]
    ledger = IntelligenceLedger(tmp_path / "ledger.sqlite")
    ledger.record_packet(packet)
    ledger.record_candidates(packet, [(key, safe_candidate)])
    slack_write = SinkWrite("slack_review", key, "C123:1712345678.000100", None, "created")
    ledger.record_sink_write(slack_write)
    ledger.record_review_item(plan, slack_write)
    ledger.record_sink_write(SinkWrite("linear", key, "TRUE-123", "https://linear/TRUE-123", "created"))

    leaked = _fake_slack_secret()
    ledger.conn.execute(
        """
        INSERT INTO candidate_items(
          candidate_key, meeting_key, content_hash, interpretation_version, stable_id, kind, title,
          summary, reason, confidence, sensitivity, source_refs_json, created_at
        ) VALUES (?, ?, ?, 2, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            key,
            packet.meeting_key,
            packet.content_hash,
            safe_candidate.stable_id,
            safe_candidate.kind,
            safe_candidate.title,
            leaked,
            safe_candidate.reason,
            safe_candidate.confidence,
            safe_candidate.sensitivity,
            json.dumps([asdict(ref) for ref in safe_candidate.source_refs], sort_keys=True),
            "2026-07-07T01:00:00+00:00",
        ),
    )
    ledger.conn.execute(
        """
        UPDATE source_recordings
        SET interpreted_at = '2026-07-07T01:00:00+00:00', interpretation_version = 2,
            status = 'interpreted'
        WHERE meeting_key = ?
        """,
        (packet.meeting_key,),
    )
    ledger.conn.commit()
    slack = RemediationSlackSink()
    linear = RemediationLinearSink()
    remediation_runner = IntelligenceRunner(
        IntelligenceConfig(linear=IntelligenceLinearConfig(team_key="TRUE")),
        adapters={},
        interpreter=FakeInterpreter([]),
        ledger=ledger,
        linear_sink=linear,
        slack_review_sink=slack,
    )

    remediation = remediation_runner.run_once(sources=(), dry_run=True)

    assert remediation.errors == ()
    assert slack.sanitized == []
    assert linear.sanitized == []
    assert ledger.conn.execute("SELECT COUNT(*) FROM candidate_items").fetchone()[0] == 1
    assert ledger.conn.execute("SELECT interpretation_version FROM candidate_items").fetchone()[0] == 1
    assert ledger.review_item_for(key) is not None
    assert ledger.sink_write_for("slack_review", key).external_id == "C123:1712345678.000100"
    assert ledger.sink_write_for("linear", key).external_id == "TRUE-123"
    source = ledger.conn.execute(
        "SELECT interpretation_version, interpreted_at, status FROM source_recordings WHERE meeting_key = ?",
        (packet.meeting_key,),
    ).fetchone()
    assert tuple(source) == (0, None, "seen")

    interpreter = FakeInterpreter([safe_candidate])
    rerun = IntelligenceRunner(
        IntelligenceConfig(linear=IntelligenceLinearConfig(team_key="TRUE")),
        adapters={"granola": FakeAdapter("granola", raw)},
        interpreter=interpreter,
        ledger=ledger,
    ).run_once(sources=("granola",), dry_run=True)

    assert rerun.interpreted == 1
    assert rerun.reused == 0
    assert interpreter.calls == 1


def test_remediation_links_unsafe_legacy_review_to_populated_sink_lineage(tmp_path):
    class RemediationSlackSink(FakeSlackReviewSink):
        def __init__(self):
            super().__init__()
            self.sanitized = []

        def sanitize_message(self, external_id):
            self.sanitized.append(external_id)

    class RemediationLinearSink(FakeLinearSink):
        def __init__(self):
            super().__init__()
            self.sanitized = []

        def sanitize_issue(self, external_id):
            self.sanitized.append(external_id)

    raw = {
        "id": "granola-note-1",
        "title": "Integration review",
        "completed_at": "2026-07-07T12:00:00Z",
        "transcript": [{"text": "Configure the integration."}],
    }
    packet = normalize_recording(SourceRecording("granola", "granola-note-1", raw))
    candidate = CandidateItem(
        kind="action_item",
        title="Configure integration",
        summary="Configure the approved integration.",
        reason="Meeting follow-up.",
        confidence="high",
        sensitivity="normal",
        stable_id="integration-action",
        source_refs=(SourceRef(provider="granola", external_id="granola-note-1", timestamp=4),),
    )
    plan = plan_linear_issues(packet, [candidate], linear_config=IntelligenceLinearConfig(team_key="TRUE"))[0]
    ledger = IntelligenceLedger(tmp_path / "ledger.sqlite")
    ledger.record_packet(packet)
    ledger.record_candidates(packet, [(plan.candidate_key, candidate)])
    slack_write = SinkWrite("slack_review", plan.candidate_key, "C123:1712345678.000100", None, "created")
    ledger.record_sink_write(slack_write)
    ledger.record_review_item(plan, slack_write)
    ledger.record_sink_write(
        SinkWrite("linear", plan.candidate_key, "TRUE-123", "https://linear/TRUE-123", "created")
    )
    leaked = _fake_slack_secret()
    ledger.conn.execute(
        """
        UPDATE review_items
        SET meeting_key = NULL, content_hash = NULL, interpretation_version = NULL,
            plan_json = ?
        WHERE candidate_key = ?
        """,
        (json.dumps({"summary": leaked}), plan.candidate_key),
    )
    ledger.conn.commit()
    slack = RemediationSlackSink()
    linear = RemediationLinearSink()
    runner = IntelligenceRunner(
        IntelligenceConfig(linear=IntelligenceLinearConfig(team_key="TRUE")),
        adapters={},
        interpreter=FakeInterpreter([]),
        ledger=ledger,
        linear_sink=linear,
        slack_review_sink=slack,
    )

    result = runner.run_once(sources=(), dry_run=True)

    assert result.errors == ()
    assert slack.sanitized == ["C123:1712345678.000100"]
    assert linear.sanitized == ["TRUE-123"]
    assert ledger.conn.execute("SELECT COUNT(*) FROM review_items").fetchone()[0] == 0
    assert ledger.conn.execute("SELECT COUNT(*) FROM sink_writes").fetchone()[0] == 0
    assert ledger.conn.execute("SELECT COUNT(*) FROM candidate_items").fetchone()[0] == 1


def test_runner_preserves_local_audit_pointers_when_external_remediation_fails(tmp_path):
    class FailingSlackSink(FakeSlackReviewSink):
        def sanitize_message(self, external_id):
            raise RuntimeError("Slack unavailable")

    raw = {
        "id": "granola-note-1",
        "title": "Integration review",
        "completed_at": "2026-07-07T12:00:00Z",
        "transcript": [{"text": "Configure the integration."}],
    }
    packet = normalize_recording(SourceRecording("granola", "granola-note-1", raw))
    candidate = CandidateItem(
        kind="action_item",
        title="Configure integration",
        summary="Configure the approved integration.",
        reason="Meeting follow-up.",
        confidence="high",
        sensitivity="normal",
        stable_id="integration-action",
        source_refs=(SourceRef(provider="granola", external_id="granola-note-1", timestamp=4),),
    )
    plan = plan_linear_issues(packet, [candidate], linear_config=IntelligenceLinearConfig(team_key="TRUE"))[0]
    ledger = IntelligenceLedger(tmp_path / "ledger.sqlite")
    ledger.record_packet(packet)
    ledger.record_candidates(packet, [(plan.candidate_key, candidate)])
    write = SinkWrite("slack_review", plan.candidate_key, "C123:1712345678.000100", None, "created")
    ledger.record_sink_write(write)
    ledger.record_review_item(plan, write)
    leaked = _fake_slack_secret()
    ledger.conn.execute(
        "UPDATE candidate_items SET summary = ? WHERE candidate_key = ?",
        (leaked, plan.candidate_key),
    )
    ledger.conn.commit()
    runner = IntelligenceRunner(
        IntelligenceConfig(linear=IntelligenceLinearConfig(team_key="TRUE")),
        adapters={"granola": FakeAdapter("granola", raw)},
        interpreter=FakeInterpreter([]),
        ledger=ledger,
        slack_review_sink=FailingSlackSink(),
    )

    result = runner.run_once(sources=("granola",), dry_run=True)

    assert result.processed == 0
    assert result.errors == ("sensitive-content remediation failed: Slack unavailable",)
    assert ledger.conn.execute("SELECT COUNT(*) FROM candidate_items").fetchone()[0] == 1
    assert ledger.conn.execute("SELECT COUNT(*) FROM review_items").fetchone()[0] == 1
    assert ledger.conn.execute("SELECT COUNT(*) FROM sink_writes").fetchone()[0] == 1


def test_linear_sink_resolves_target_by_team_key_and_fails_closed_on_missing_state():
    calls = []

    def transport(api_key, query, variables):
        calls.append((query, variables))
        return {
            "teams": {
                "nodes": [
                    {
                        "id": "team-id",
                        "key": "TRUE",
                        "states": {"nodes": [{"id": "state-id", "name": "Triage"}]},
                        "projects": {"nodes": [{"id": "project-id", "name": "Symphony"}]},
                    }
                ]
            }
        }

    sink = LinearSink(
        IntelligenceLinearConfig(team_key="TRUE", project_name="Symphony", state_name="Triage"),
        api_key="linear-key",
        transport=transport,
    )

    target = sink.validate_target()

    assert target == {"team_id": "team-id", "state_id": "state-id", "project_id": "project-id"}
    assert calls[0][1] == {"teamKey": "TRUE", "stateName": "Triage"}
    assert "teams(filter: { key: { eq: $teamKey } }" in calls[0][0]

    missing_state = LinearSink(
        IntelligenceLinearConfig(team_key="TRUE", state_name="Triage"),
        api_key="linear-key",
        transport=lambda *_: {"teams": {"nodes": [{"id": "team-id", "states": {"nodes": []}}]}},
    )
    with pytest.raises(RuntimeError, match="Linear state not found"):
        missing_state.validate_target()


def test_linear_sink_retries_only_typed_rate_limits_with_bounded_delays():
    attempts = 0
    sleeps = []

    def transport(api_key, query, variables):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise LinearRateLimitError("Linear GraphQL rate limited")
        return {
            "teams": {
                "nodes": [
                    {
                        "id": "team-id",
                        "states": {"nodes": [{"id": "state-id", "name": "Triage"}]},
                        "projects": {"nodes": []},
                    }
                ]
            }
        }

    sink = LinearSink(
        IntelligenceLinearConfig(team_key="TRUE"),
        api_key="linear-key",
        transport=transport,
        sleeper=sleeps.append,
    )

    assert sink.validate_target()["team_id"] == "team-id"
    assert attempts == 3
    assert sleeps == [1.0, 2.0]


def test_linear_sink_does_not_retry_non_rate_limit_failures():
    attempts = 0

    def transport(*_):
        nonlocal attempts
        attempts += 1
        raise RuntimeError("invalid request")

    sink = LinearSink(
        IntelligenceLinearConfig(team_key="TRUE"),
        api_key="linear-key",
        transport=transport,
        sleeper=lambda _: pytest.fail("non-rate-limit failure must not sleep"),
    )

    with pytest.raises(RuntimeError, match="invalid request"):
        sink.validate_target()
    assert attempts == 1


def test_linear_sink_stops_after_three_rate_limit_attempts():
    attempts = 0
    sleeps = []

    def transport(*_):
        nonlocal attempts
        attempts += 1
        raise LinearRateLimitError("Linear GraphQL rate limited")

    sink = LinearSink(
        IntelligenceLinearConfig(team_key="TRUE"),
        api_key="linear-key",
        transport=transport,
        sleeper=sleeps.append,
    )

    with pytest.raises(LinearRateLimitError):
        sink.validate_target()
    assert attempts == 3
    assert sleeps == [1.0, 2.0]


def test_linear_transport_classifies_http_rate_limit_errors(monkeypatch):
    error_payload = json.dumps({"errors": [{"extensions": {"code": "RATELIMITED"}}]}).encode()
    http_error = urllib.error.HTTPError(
        "https://api.linear.app/graphql",
        400,
        "Bad Request",
        {},
        io.BytesIO(error_payload),
    )
    monkeypatch.setattr(
        "hermes_cli.intelligence.sinks.linear.urllib.request.urlopen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(http_error),
    )

    with pytest.raises(LinearRateLimitError):
        _post_graphql("linear-key", "query Test { viewer { id } }", {})


def test_linear_transport_classifies_graphql_rate_limit_errors(monkeypatch):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            return json.dumps({"errors": [{"extensions": {"code": "RATELIMITED"}}]}).encode()

    monkeypatch.setattr(
        "hermes_cli.intelligence.sinks.linear.urllib.request.urlopen",
        lambda *_args, **_kwargs: Response(),
    )

    with pytest.raises(LinearRateLimitError):
        _post_graphql("linear-key", "query Test { viewer { id } }", {})


def test_linear_sink_uses_existing_marker_before_creating_issue():
    calls = []

    def transport(api_key, query, variables):
        calls.append((query, variables))
        if "HermesIntelExisting" in query:
            return {
                "issues": {
                    "nodes": [
                        {
                            "identifier": "TRUE-122",
                            "url": "https://linear/TRUE-122",
                            "description": "Unrelated Hermes issue",
                        },
                        {
                            "identifier": "TRUE-123",
                            "url": "https://linear/TRUE-123",
                            "description": "<!-- hermes-intel:candidate_key=candidate-1 -->",
                        },
                    ]
                }
            }
        raise AssertionError("create path should not be called when marker already exists")

    sink = LinearSink(IntelligenceLinearConfig(team_key="TRUE"), api_key="linear-key", transport=transport)

    write = sink.existing_issue_for_marker("candidate-1")

    assert write is not None
    assert write.status == "existing"
    assert write.external_id == "TRUE-123"
    assert calls[0][1] == {"marker": "hermes-intel:candidate_key=candidate-1"}
    assert "issues(filter: { description: { contains: $marker } }" in calls[0][0]
    assert "description" in calls[0][0]


def test_linear_sink_attaches_configured_labels_when_creating_issue():
    calls = []

    def transport(api_key, query, variables):
        calls.append((query, variables))
        if "HermesIntelExisting" in query:
            return {"issues": {"nodes": []}}
        if "HermesIntelTarget" in query:
            return {
                "teams": {
                    "nodes": [
                        {
                            "id": "team-id",
                            "states": {"nodes": [{"id": "state-id", "name": "Triage"}]},
                            "projects": {"nodes": []},
                        }
                    ]
                }
            }
        if "HermesIntelLabels" in query:
            return {"team": {"labels": {"nodes": [{"id": "label-id", "name": "hermes-intelligence"}]}}}
        if "HermesIntelCreate" in query:
            assert variables["input"]["labelIds"] == ["label-id"]
            return {"issueCreate": {"issue": {"identifier": "TRUE-124", "url": "https://linear/TRUE-124"}}}
        raise AssertionError(query)

    packet = normalize_recording(
        SourceRecording(
            provider="granola",
            external_id="note-1",
            raw={"id": "note-1", "title": "Roadmap", "transcript": "Ship the dashboard."},
        )
    )
    plan = plan_linear_issues(
        packet,
        [
            CandidateItem(
                kind="action_item",
                title="Ship dashboard",
                summary="Ship the dashboard.",
                reason="Meeting follow-up.",
                confidence="high",
                sensitivity="normal",
                source_refs=(SourceRef(provider="granola", external_id="note-1"),),
            )
        ],
        linear_config=IntelligenceLinearConfig(team_key="TRUE"),
    )[0]

    write = LinearSink(IntelligenceLinearConfig(team_key="TRUE"), api_key="linear-key", transport=transport).create_issue(plan)

    assert write.external_id == "TRUE-124"
    assert len(calls) == 4


def test_linear_sink_subscribes_email_and_unique_name_matches_only():
    calls = []

    def transport(api_key, query, variables):
        calls.append((query, variables))
        if "HermesIntelExisting" in query:
            return {"issues": {"nodes": []}}
        if "HermesIntelTarget" in query:
            return {
                "teams": {
                    "nodes": [
                        {
                            "id": "team-id",
                            "states": {"nodes": [{"id": "state-id", "name": "Triage"}]},
                            "projects": {"nodes": []},
                        }
                    ]
                }
            }
        if "HermesIntelUsers" in query:
            return {
                "users": {
                    "nodes": [
                        {
                            "id": "user-email",
                            "name": "Different Display Name",
                            "displayName": "Different",
                            "email": "melody@example.com",
                            "active": True,
                        },
                        {
                            "id": "user-name",
                            "name": "Noah Example",
                            "displayName": "Noah Example",
                            "email": "noah@workspace.example",
                            "active": True,
                        },
                        {
                            "id": "user-short-name",
                            "name": "Taylor",
                            "displayName": "Taylor",
                            "email": "taylor@workspace.example",
                            "active": True,
                        },
                        {
                            "id": "user-ambiguous-1",
                            "name": "Alex Example",
                            "displayName": "Alex Example",
                            "email": "alex1@workspace.example",
                            "active": True,
                        },
                        {
                            "id": "user-ambiguous-2",
                            "name": "Alex Example",
                            "displayName": "Alex Example",
                            "email": "alex2@workspace.example",
                            "active": True,
                        },
                    ]
                }
            }
        if "HermesIntelCreate" in query:
            assert variables["input"]["subscriberIds"] == [
                "user-email",
                "user-name",
                "user-short-name",
            ]
            return {
                "issueCreate": {
                    "issue": {
                        "id": "issue-id",
                        "identifier": "TRUE-125",
                        "url": "https://linear/TRUE-125",
                    }
                }
            }
        raise AssertionError(query)

    packet = normalize_recording(
        SourceRecording(
            provider="grain",
            external_id="recording-1",
            raw={
                "id": "recording-1",
                "title": "Planning call",
                "participants": [
                    {"name": "Melody Example", "email": "melody@example.com"},
                    {"name": "  noah   example  "},
                    {"name": "Taylor Example"},
                    {"name": "Alex Example"},
                    {"name": "External Guest", "email": "guest@outside.example"},
                ],
            },
        )
    )
    candidate = CandidateItem(
        kind="action_item",
        title="File follow-up ticket",
        summary="File the follow-up ticket.",
        reason="The team explicitly requested it.",
        confidence="high",
        sensitivity="normal",
        source_refs=(SourceRef(provider="grain", external_id="recording-1"),),
    )
    config = IntelligenceLinearConfig(team_key="TRUE", issue_label_names=())
    plan = plan_linear_issues(packet, [candidate], linear_config=config)[0]

    write = LinearSink(config, api_key="linear-key", transport=transport).create_issue(plan)

    assert write.external_id == "TRUE-125"
    assert any("HermesIntelUsers" in query for query, _ in calls)


def test_linear_sink_does_not_create_issue_when_subscriber_lookup_fails():
    create_called = False

    def transport(api_key, query, variables):
        nonlocal create_called
        if "HermesIntelExisting" in query:
            return {"issues": {"nodes": []}}
        if "HermesIntelTarget" in query:
            return {
                "teams": {
                    "nodes": [
                        {
                            "id": "team-id",
                            "states": {"nodes": [{"id": "state-id", "name": "Triage"}]},
                            "projects": {"nodes": []},
                        }
                    ]
                }
            }
        if "HermesIntelUsers" in query:
            raise RuntimeError("Linear users unavailable")
        if "HermesIntelCreate" in query:
            create_called = True
        raise AssertionError(query)

    packet = normalize_recording(
        SourceRecording(
            provider="grain",
            external_id="recording-1",
            raw={
                "id": "recording-1",
                "title": "Planning call",
                "participants": [{"name": "Melody Example", "email": "melody@example.com"}],
            },
        )
    )
    candidate = CandidateItem(
        kind="action_item",
        title="File follow-up ticket",
        summary="File the follow-up ticket.",
        reason="The team explicitly requested it.",
        confidence="high",
        sensitivity="normal",
        source_refs=(SourceRef(provider="grain", external_id="recording-1"),),
    )
    config = IntelligenceLinearConfig(team_key="TRUE", issue_label_names=())
    plan = plan_linear_issues(packet, [candidate], linear_config=config)[0]

    with pytest.raises(RuntimeError, match="Linear users unavailable"):
        LinearSink(config, api_key="linear-key", transport=transport).create_issue(plan)

    assert create_called is False


def test_linear_sink_does_not_use_short_name_fallback_when_participant_has_email():
    def transport(api_key, query, variables):
        assert "HermesIntelUsers" in query
        return {
            "users": {
                "nodes": [
                    {
                        "id": "user-taylor",
                        "name": "Taylor",
                        "displayName": "Taylor",
                        "email": "taylor@workspace.example",
                        "active": True,
                    }
                ]
            }
        }

    sink = LinearSink(IntelligenceLinearConfig(team_key="TRUE"), api_key="linear-key", transport=transport)

    matched = sink.resolve_subscriber_ids(
        (MeetingParticipant(name="Taylor External", email="taylor@outside.example"),)
    )

    assert matched == []


def test_linear_sink_paginates_workspace_users_before_matching_participants():
    after_values = []

    def transport(api_key, query, variables):
        assert "HermesIntelUsers" in query
        after_values.append(variables["after"])
        if variables["after"] is None:
            return {
                "users": {
                    "nodes": [],
                    "pageInfo": {"hasNextPage": True, "endCursor": "users-page-2"},
                }
            }
        return {
            "users": {
                "nodes": [
                    {
                        "id": "user-melody",
                        "name": "Melody Example",
                        "displayName": "Melody",
                        "email": "melody@workspace.example",
                        "active": True,
                    }
                ],
                "pageInfo": {"hasNextPage": False, "endCursor": None},
            }
        }

    sink = LinearSink(IntelligenceLinearConfig(team_key="TRUE"), api_key="linear-key", transport=transport)

    matched = sink.resolve_subscriber_ids(
        (MeetingParticipant(name="Melody Example", email="melody@workspace.example"),)
    )

    assert matched == ["user-melody"]
    assert after_values == [None, "users-page-2"]


def test_linear_sink_fails_closed_when_user_pagination_cursor_is_missing():
    sink = LinearSink(
        IntelligenceLinearConfig(team_key="TRUE"),
        api_key="linear-key",
        transport=lambda *_: {
            "users": {
                "nodes": [],
                "pageInfo": {"hasNextPage": True, "endCursor": None},
            }
        },
    )

    with pytest.raises(RuntimeError, match="user pagination did not return an end cursor"):
        sink.resolve_subscriber_ids((MeetingParticipant(name="Melody Example"),))


def test_linear_sink_idempotently_enriches_existing_marker_issue_subscribers():
    subscriber_ids = ["user-existing"]
    update_inputs = []
    update_attempts = 0

    def transport(api_key, query, variables):
        nonlocal update_attempts
        if "HermesIntelExisting" in query:
            return {
                "issues": {
                    "nodes": [
                        {
                            "id": "issue-id",
                            "identifier": "TRUE-126",
                            "url": "https://linear/TRUE-126",
                            "description": "<!-- hermes-intel:candidate_key=candidate-existing -->",
                            "subscribers": {"nodes": [{"id": user_id} for user_id in subscriber_ids]},
                        }
                    ]
                }
            }
        if "HermesIntelUsers" in query:
            return {
                "users": {
                    "nodes": [
                        {
                            "id": "user-melody",
                            "name": "Melody Example",
                            "displayName": "Melody Example",
                            "email": "melody@example.com",
                            "active": True,
                        }
                    ]
                }
            }
        if "HermesIntelSubscribers" in query:
            update_attempts += 1
            if update_attempts == 1:
                raise RuntimeError("subscriber update unavailable")
            update_inputs.append(variables["input"])
            subscriber_ids[:] = variables["input"]["subscriberIds"]
            return {"issueUpdate": {"success": True, "issue": {"id": "issue-id"}}}
        raise AssertionError(query)

    packet = normalize_recording(
        SourceRecording(
            provider="granola",
            external_id="note-1",
            raw={
                "id": "note-1",
                "title": "Planning call",
                "attendees": [{"name": "Melody Example", "email": "melody@example.com"}],
            },
        )
    )
    candidate = CandidateItem(
        kind="action_item",
        title="File follow-up ticket",
        summary="File the follow-up ticket.",
        reason="The team explicitly requested it.",
        confidence="high",
        sensitivity="normal",
        source_refs=(SourceRef(provider="granola", external_id="note-1"),),
    )
    config = IntelligenceLinearConfig(team_key="TRUE", issue_label_names=())
    original = plan_linear_issues(packet, [candidate], linear_config=config)[0]
    plan = replace(original, candidate_key="candidate-existing")
    sink = LinearSink(config, api_key="linear-key", transport=transport)

    with pytest.raises(RuntimeError, match="subscriber update unavailable"):
        sink.create_issue(plan)
    first = sink.create_issue(plan)
    second = sink.create_issue(plan)

    assert first.status == "existing"
    assert second.status == "existing"
    assert update_attempts == 2
    assert update_inputs == [{"subscriberIds": ["user-existing", "user-melody"]}]


def test_linear_sink_paginates_existing_subscribers_before_merging():
    update_input = None

    def transport(api_key, query, variables):
        nonlocal update_input
        if "HermesIntelExisting" in query:
            return {
                "issues": {
                    "nodes": [
                        {
                            "id": "issue-id",
                            "identifier": "TRUE-127",
                            "url": "https://linear/TRUE-127",
                            "description": "<!-- hermes-intel:candidate_key=candidate-existing -->",
                            "subscribers": {
                                "nodes": [{"id": "user-page-1"}],
                                "pageInfo": {"hasNextPage": True, "endCursor": "subscribers-page-2"},
                            },
                        }
                    ]
                }
            }
        if "HermesIntelIssueSubscribers" in query:
            assert variables == {"id": "issue-id", "after": "subscribers-page-2"}
            return {
                "issue": {
                    "subscribers": {
                        "nodes": [{"id": "user-page-2"}],
                        "pageInfo": {"hasNextPage": False, "endCursor": None},
                    }
                }
            }
        if "HermesIntelUsers" in query:
            return {
                "users": {
                    "nodes": [
                        {
                            "id": "user-melody",
                            "name": "Melody Example",
                            "displayName": "Melody",
                            "email": "melody@example.com",
                            "active": True,
                        }
                    ],
                    "pageInfo": {"hasNextPage": False, "endCursor": None},
                }
            }
        if "HermesIntelSubscribers" in query:
            update_input = variables["input"]
            return {"issueUpdate": {"success": True, "issue": {"id": "issue-id"}}}
        raise AssertionError(query)

    config = IntelligenceLinearConfig(team_key="TRUE", issue_label_names=())
    participant = MeetingParticipant(name="Melody Example", email="melody@example.com")
    candidate = CandidateItem(
        kind="action_item",
        title="File follow-up ticket",
        summary="File the follow-up ticket.",
        reason="The team explicitly requested it.",
        confidence="high",
        sensitivity="normal",
        source_refs=(SourceRef(provider="granola", external_id="note-1"),),
    )
    plan = plan_linear_issues(
        normalize_recording(SourceRecording("granola", "note-1", {"id": "note-1"})),
        [candidate],
        linear_config=config,
    )[0]
    plan = replace(plan, candidate_key="candidate-existing", participants=(participant,))

    LinearSink(config, api_key="linear-key", transport=transport).create_issue(plan)

    assert update_input == {
        "subscriberIds": ["user-page-1", "user-page-2", "user-melody"]
    }


def test_linear_sink_fails_closed_when_subscriber_pagination_cursor_is_missing():
    participant = MeetingParticipant(name="Melody Example", email="melody@example.com")
    candidate = CandidateItem(
        kind="action_item",
        title="File follow-up ticket",
        summary="File the follow-up ticket.",
        reason="The team explicitly requested it.",
        confidence="high",
        sensitivity="normal",
        source_refs=(SourceRef(provider="granola", external_id="note-1"),),
    )
    plan = PlannedLinearIssue(
        candidate_key="candidate-existing",
        title=candidate.title,
        body="<!-- hermes-intel:candidate_key=candidate-existing -->",
        labels=(),
        candidate=candidate,
        participants=(participant,),
    )

    def transport(api_key, query, variables):
        if "HermesIntelExisting" in query:
            return {
                "issues": {
                    "nodes": [
                        {
                            "id": "issue-id",
                            "identifier": "TRUE-128",
                            "url": "https://linear/TRUE-128",
                            "description": plan.body,
                            "subscribers": {
                                "nodes": [],
                                "pageInfo": {"hasNextPage": True, "endCursor": None},
                            },
                        }
                    ]
                }
            }
        if "HermesIntelUsers" in query:
            return {
                "users": {
                    "nodes": [
                        {
                            "id": "user-melody",
                            "name": "Melody Example",
                            "displayName": "Melody",
                            "email": "melody@example.com",
                            "active": True,
                        }
                    ],
                    "pageInfo": {"hasNextPage": False, "endCursor": None},
                }
            }
        raise AssertionError(query)

    with pytest.raises(RuntimeError, match="subscriber pagination did not return"):
        LinearSink(
            IntelligenceLinearConfig(team_key="TRUE"),
            api_key="linear-key",
            transport=transport,
        ).create_issue(plan)


def test_linear_sink_sanitizes_and_archives_existing_issue_before_local_purge():
    calls = []

    def transport(api_key, query, variables):
        calls.append((query, variables))
        if "HermesIntelIssueForSanitize" in query:
            return {"issue": {"id": "issue-uuid", "identifier": "TRUE-123"}}
        if "HermesIntelSanitize" in query:
            return {"issueUpdate": {"success": True}}
        if "HermesIntelArchive" in query:
            return {"issueArchive": {"success": True}}
        raise AssertionError(query)

    sink = LinearSink(IntelligenceLinearConfig(team_key="TRUE"), api_key="linear-key", transport=transport)

    sink.sanitize_issue("TRUE-123")

    assert calls[0][1] == {"id": "TRUE-123"}
    assert calls[1][1] == {
        "id": "issue-uuid",
        "input": {
            "title": "[Removed sensitive meeting candidate]",
            "description": "Hermes removed this issue because it contained sensitive credential material.",
        },
    }
    assert calls[2][1] == {"id": "issue-uuid"}


def test_linear_sink_treats_missing_issue_as_already_sanitized():
    calls = []

    def transport(api_key, query, variables):
        calls.append((query, variables))
        return {"issue": None}

    sink = LinearSink(
        IntelligenceLinearConfig(team_key="TRUE"),
        api_key="linear-test",
        transport=transport,
    )

    sink.sanitize_issue("TRUE-404")

    assert len(calls) == 1


def test_slack_review_sink_posts_interactive_review_message():
    calls = []
    candidate = CandidateItem(
        kind="action_item",
        title="File follow-up ticket",
        summary="A follow-up ticket should be filed from the meeting.",
        reason="The team explicitly asked for a ticket.",
        confidence="high",
        sensitivity="normal",
        source_refs=(SourceRef(provider="granola", external_id="note-1", timestamp=12),),
    )
    packet = normalize_recording(
        SourceRecording(
            provider="granola",
            external_id="note-1",
            raw={
                "id": "note-1",
                "title": "Client call",
                "web_url": "https://app.granola.ai/t/notes/note-1",
                "transcript": [{"text": "Follow up.", "start_time": 12}],
            },
        )
    )
    plan = plan_linear_issues(
        packet,
        [candidate],
        linear_config=IntelligenceLinearConfig(team_key="TRUE"),
    )[0]

    def transport(token, method, payload):
        calls.append((token, method, payload))
        return {"channel": "C123", "ts": "1712345678.000100"}

    write = SlackReviewSink(
        IntelligenceSlackConfig(channel="C123"),
        bot_token="xoxb-test",
        transport=transport,
    ).post_review(plan)

    assert write.sink == "slack_review"
    assert write.external_id == "C123:1712345678.000100"
    assert calls[0][0] == "xoxb-test"
    assert calls[0][1] == "chat.postMessage"
    assert calls[0][2]["channel"] == "C123"
    blocks = calls[0][2]["blocks"]
    assert len(blocks) == 3
    assert blocks[0]["text"]["text"].splitlines()[0] == (
        "*Recording:* <https://app.granola.ai/t/notes/note-1|Client call>"
    )
    assert blocks[1]["type"] == "actions"
    assert [element["action_id"] for element in blocks[1]["elements"]] == [
        "hermes_intelligence_approve",
        "hermes_intelligence_edit",
        "hermes_intelligence_reject",
    ]
    assert all(element["value"] == plan.candidate_key for element in blocks[1]["elements"])
    assert f"hermes intelligence approve {plan.candidate_key}" in blocks[2]["elements"][0]["text"]


def test_slack_review_blocks_fall_back_to_source_reference_without_valid_url():
    candidate = CandidateItem(
        kind="action_item",
        title="File follow-up ticket",
        summary="File the requested follow-up ticket.",
        reason="The team explicitly requested it.",
        confidence="high",
        sensitivity="normal",
        source_refs=(SourceRef(provider="granola", external_id="note-1"),),
    )
    packet = normalize_recording(
        SourceRecording(
            provider="granola",
            external_id="note-1",
            raw={"id": "note-1", "title": "Client call", "url": "javascript:alert(1)"},
        )
    )
    plan = plan_linear_issues(
        packet,
        [candidate],
        linear_config=IntelligenceLinearConfig(team_key="TRUE"),
    )[0]

    text = build_review_blocks(plan)[0]["text"]["text"]

    assert text.splitlines()[0] == "*Recording:* Client call (granola:note-1; link unavailable)"
    assert "javascript:" not in text


def test_slack_review_blocks_encode_link_metacharacters_and_reject_oversized_urls():
    candidate = CandidateItem(
        kind="action_item",
        title="File follow-up ticket",
        summary="File the requested follow-up ticket.",
        reason="The team explicitly requested it.",
        confidence="high",
        sensitivity="normal",
        source_refs=(SourceRef(provider="granola", external_id="note-1"),),
    )

    def rendered_recording_line(url, external_id="note-1"):
        packet = normalize_recording(
            SourceRecording(
                provider="granola",
                external_id=external_id,
                raw={"id": external_id, "title": "Client call", "url": url},
            )
        )
        plan = plan_linear_issues(
            packet,
            [candidate],
            linear_config=IntelligenceLinearConfig(team_key="TRUE"),
        )[0]
        return build_review_blocks(plan)[0]["text"]["text"].splitlines()[0]

    encoded = rendered_recording_line("https://notes.example/note-1|<https://evil.example|click>")
    oversized = rendered_recording_line("https://notes.example/" + "x" * 800, "note`break")

    assert encoded == (
        "*Recording:* "
        "<https://notes.example/note-1%7C%3Chttps://evil.example%7Cclick%3E|Client call>"
    )
    assert oversized == "*Recording:* Client call (granola:note'break; link unavailable)"


def test_slack_resolved_blocks_reject_unsafe_linear_url_and_keep_plain_issue_id():
    blocks = build_resolved_blocks(
        {"blocks": []},
        "Approved by Tennison; created",
        link_url="javascript:alert(1)",
        link_label="TRUE-42",
    )

    assert blocks[-1]["elements"][0]["text"] == "Approved by Tennison; created TRUE-42"
    assert "javascript:" not in blocks[-1]["elements"][0]["text"]


def test_slack_resolved_blocks_encode_link_label_delimiter():
    blocks = build_resolved_blocks(
        {"blocks": []},
        "Approved by Tennison; created",
        link_url="https://linear.example/issue/TRUE-42",
        link_label="TRUE-42|unexpected",
    )

    assert blocks[-1]["elements"][0]["text"] == (
        "Approved by Tennison; created "
        "<https://linear.example/issue/TRUE-42|TRUE-42&#124;unexpected>"
    )


def test_slack_review_sink_requires_configured_channel():
    candidate = CandidateItem(
        kind="action_item",
        title="File follow-up ticket",
        summary="A follow-up ticket should be filed from the meeting.",
        reason="The team explicitly asked for a ticket.",
        confidence="high",
        sensitivity="normal",
        source_refs=(SourceRef(provider="granola", external_id="note-1", timestamp=12),),
    )
    packet = normalize_recording(
        SourceRecording(
            provider="granola",
            external_id="note-1",
            raw={"id": "note-1", "title": "Client call", "transcript": [{"text": "Follow up.", "start_time": 12}]},
        )
    )
    plan = plan_linear_issues(
        packet,
        [candidate],
        linear_config=IntelligenceLinearConfig(team_key="TRUE"),
    )[0]

    with pytest.raises(RuntimeError, match="intelligence.slack.channel is required"):
        SlackReviewSink(IntelligenceSlackConfig(), bot_token="xoxb-test").post_review(plan)


def test_slack_review_sink_sanitizes_existing_message_before_local_purge():
    calls = []

    def transport(api_key, method, payload):
        calls.append((method, payload))
        return {"ok": True, "channel": payload["channel"], "ts": payload["ts"]}

    sink = SlackReviewSink(
        IntelligenceSlackConfig(channel="C123"),
        bot_token="xoxb-test",
        transport=transport,
    )

    sink.sanitize_message("C123:1712345678.000100")

    assert calls == [
        (
            "chat.update",
            {
                "channel": "C123",
                "ts": "1712345678.000100",
                "text": "Hermes removed this meeting candidate because it contained sensitive credential material.",
                "blocks": [
                    {
                        "type": "context",
                        "elements": [
                            {
                                "type": "mrkdwn",
                                "text": "Hermes removed this meeting candidate because it contained sensitive credential material.",
                            }
                        ],
                    }
                ],
            },
        )
    ]


def test_slack_review_sink_treats_missing_message_as_already_sanitized():
    def transport(token, method, payload):
        raise RuntimeError("Slack API chat.update failed: message_not_found")

    sink = SlackReviewSink(
        IntelligenceSlackConfig(channel="C123"),
        bot_token="xoxb-test",
        transport=transport,
    )

    sink.sanitize_message("C123:1712345678.000100")


def test_llm_interpreter_invokes_internal_worker_with_prompt_on_stdin(monkeypatch):
    calls = []
    monkeypatch.setenv("HERMES_KANBAN_TASK", "TRUE-1")

    def runner(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(
            returncode=0,
            stdout=(
                '{"items":[{"stable_id":"a1","kind":"action_item","title":"Follow up",'
                '"summary":"Follow up with the client.","reason":"Meeting follow-up.",'
                '"confidence":"high","sensitivity":"normal","source_refs":[{"timestamp":12}]}]}'
            ),
            stderr="",
        )

    packet = normalize_recording(
        SourceRecording(
            provider="granola",
            external_id="note-1",
            raw={"id": "note-1", "title": "Client call", "transcript": [{"text": "Follow up.", "start_time": 12}]},
        )
    )

    items = LLMInterpreter(load_intelligence_config({}).interpreter, runner=runner).interpret(packet)

    assert items[0].title == "Follow up"
    assert calls[0][0][1:3] == ["-m", "hermes_cli.intelligence.interpreter_worker"]
    assert "Follow up." in calls[0][1]["input"]
    assert "HERMES_KANBAN_TASK" not in calls[0][1]["env"]


def test_interpreter_worker_requests_ephemeral_isolated_cli(monkeypatch):
    calls = []
    monkeypatch.setattr(sys, "stdin", io.StringIO("meeting transcript"))
    monkeypatch.setattr(sys, "argv", ["interpreter_worker", "--model", "gpt-test", "--provider", "test-provider"])

    import cli as root_cli

    monkeypatch.setattr(root_cli, "main", lambda **kwargs: calls.append(kwargs))

    assert interpreter_worker.main() == 0
    assert calls == [
        {
            "query": "meeting transcript",
            "toolsets": "none",
            "model": "gpt-test",
            "provider": "test-provider",
            "quiet": True,
            "ephemeral": True,
        }
    ]


def test_hermes_cli_ephemeral_mode_disables_session_context_and_persistence(monkeypatch):
    import cli as root_cli
    import hermes_state

    class ForbiddenSessionDB:
        def __init__(self):
            raise AssertionError("ephemeral interpretation must not initialize SessionDB")

    captured = {}

    class CapturingAgent:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    def forbidden_prefill_load(_path):
        raise AssertionError("ephemeral interpretation must not load configured prefill files")

    monkeypatch.setattr(hermes_state, "SessionDB", ForbiddenSessionDB)
    monkeypatch.setattr(root_cli, "AIAgent", CapturingAgent)
    monkeypatch.setattr(root_cli, "_load_prefill_messages", forbidden_prefill_load)

    cli = root_cli.HermesCLI(
        model="gpt-test",
        toolsets=[],
        provider="openrouter",
        api_key="test-key",
        ephemeral=True,
    )
    monkeypatch.setattr(cli, "_ensure_runtime_credentials", lambda: True)

    assert cli._session_db is None
    assert cli._init_agent(
        model_override="gpt-test",
        runtime_override={
            "api_key": "test-key",
            "base_url": "https://example.invalid/v1",
            "provider": "openrouter",
            "api_mode": "chat_completions",
            "command": None,
            "args": [],
        },
    )
    assert captured["session_db"] is None
    assert captured["skip_memory"] is True
    assert captured["skip_context_files"] is True
    assert captured["persist_session"] is False
    assert captured["ephemeral_system_prompt"] is None
    assert captured["prefill_messages"] is None


def test_llm_interpreter_sends_large_meeting_prompt_via_stdin():
    calls = []
    long_text = "Discuss import migration. " * 6000

    def runner(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(
            returncode=0,
            stdout=(
                '{"items":[{"stable_id":"a1","kind":"action_item","title":"Follow up",'
                '"summary":"Follow up with the client.","reason":"Meeting follow-up.",'
                '"confidence":"high","sensitivity":"normal","source_refs":[{"timestamp":12}]}]}'
            ),
            stderr="",
        )

    packet = normalize_recording(
        SourceRecording(
            provider="granola",
            external_id="note-1",
            raw={"id": "note-1", "title": "Long client call", "transcript": [{"text": long_text, "start_time": 12}]},
        )
    )

    items = LLMInterpreter(load_intelligence_config({}).interpreter, runner=runner).interpret(packet)

    assert items[0].title == "Follow up"
    command, kwargs = calls[0]
    assert command[1:3] == ["-m", "hermes_cli.intelligence.interpreter_worker"]
    assert all(len(arg) < 1000 for arg in command)
    assert len(kwargs["input"]) > 100000
    assert "[TRUNCATED]" in kwargs["input"]


def test_config_defaults_and_source_resolution_are_fail_closed():
    cfg = load_intelligence_config({})

    assert cfg.enabled is False
    assert cfg.create_linear is False
    assert cfg.linear.team_key is None
    assert cfg.slack.channel is None
    assert cfg.slack.review_before_linear is False
    assert cfg.participant_emails == ()
    assert cfg.poll_interval_seconds == 600
    assert _resolve_sources(SimpleNamespace(source="granola"), cfg, daemon=False) == ("granola",)
    assert _resolve_sources(SimpleNamespace(source=None, all=True), cfg, daemon=False) == ()

    enabled_cfg = IntelligenceConfig(sources={"granola": SourceConfig(enabled=True), "grain": SourceConfig(enabled=False)})
    assert _resolve_sources(SimpleNamespace(source=None, all=True), enabled_cfg, daemon=False) == ("granola",)

    review_cfg = load_intelligence_config(
        {"intelligence": {"slack": {"channel": "C123", "review_before_linear": True}}}
    )
    assert review_cfg.slack.channel == "C123"
    assert review_cfg.slack.review_before_linear is True

    participant_cfg = load_intelligence_config(
        {"intelligence": {"participant_emails": [" Me@Example.com ", "me@example.com", ""]}}
    )
    assert participant_cfg.participant_emails == ("me@example.com",)

    yaml_boolean_cfg = load_intelligence_config({"intelligence": {"linear": {"team_key": True}}})
    assert yaml_boolean_cfg.linear.team_key == "TRUE"


def test_cli_run_create_linear_dry_run_keeps_runner_in_dry_run(monkeypatch):
    calls = []

    class FakeRunner:
        def __init__(self, *args, **kwargs):
            pass

        def run_once(self, **kwargs):
            calls.append(kwargs)
            return RunResult(processed=1, interpreted=1, reused=0, planned=1, written=0, skipped=1)

    monkeypatch.setattr(intelligence_cli, "load_intelligence_config", lambda: IntelligenceConfig())
    monkeypatch.setattr(intelligence_cli, "_build_adapters", lambda cfg, sources: {})
    monkeypatch.setattr(intelligence_cli, "_warn_model_egress", lambda sources: None)
    monkeypatch.setattr(intelligence_cli, "IntelligenceRunner", FakeRunner)

    code = intelligence_cli.cmd_intelligence(
        SimpleNamespace(
            intelligence_command="run",
            source="granola",
            create_linear=True,
            dry_run=True,
            force_reinterpret=False,
            limit=20,
            model=None,
            provider=None,
        )
    )

    assert code == 0
    assert calls == [
        {
            "sources": ("granola",),
            "create_linear": True,
            "dry_run": True,
            "force_reinterpret": False,
            "limit": 20,
            "review_slack": False,
        }
    ]


def test_cli_run_review_slack_keeps_linear_writes_off(monkeypatch):
    calls = []

    class FakeRunner:
        def __init__(self, *args, **kwargs):
            pass

        def run_once(self, **kwargs):
            calls.append(kwargs)
            return RunResult(processed=1, interpreted=1, reused=0, planned=1, written=0, skipped=0, reviewed=1)

    monkeypatch.setattr(intelligence_cli, "load_intelligence_config", lambda: IntelligenceConfig())
    monkeypatch.setattr(intelligence_cli, "_build_adapters", lambda cfg, sources: {})
    monkeypatch.setattr(intelligence_cli, "_warn_model_egress", lambda sources: None)
    monkeypatch.setattr(intelligence_cli, "IntelligenceRunner", FakeRunner)

    code = intelligence_cli.cmd_intelligence(
        SimpleNamespace(
            intelligence_command="run",
            source="granola",
            create_linear=False,
            review_slack=True,
            dry_run=False,
            force_reinterpret=False,
            limit=20,
            model=None,
            provider=None,
        )
    )

    assert code == 0
    assert calls == [
        {
            "sources": ("granola",),
            "create_linear": False,
            "dry_run": False,
            "force_reinterpret": False,
            "limit": 20,
            "review_slack": True,
        }
    ]


def test_cli_daemon_routes_to_configured_slack_review_without_linear_writes(monkeypatch):
    calls = []
    cfg = IntelligenceConfig(
        enabled=True,
        create_linear=False,
        slack=IntelligenceSlackConfig(channel="C123", review_before_linear=True),
        sources={"granola": SourceConfig(enabled=True), "grain": SourceConfig(enabled=False)},
    )

    monkeypatch.setattr(intelligence_cli, "load_intelligence_config", lambda: cfg)
    monkeypatch.setattr(intelligence_cli, "_build_adapters", lambda config, sources: {})
    monkeypatch.setattr(intelligence_cli, "_warn_model_egress", lambda sources: None)
    monkeypatch.setattr(intelligence_cli, "IntelligenceRunner", lambda *args, **kwargs: object())
    monkeypatch.setattr(intelligence_cli, "run_daemon", lambda runner, **kwargs: calls.append(kwargs))

    code = intelligence_cli.cmd_intelligence(
        SimpleNamespace(
            intelligence_command="daemon",
            source=None,
            all=True,
            create_linear=False,
            review_slack=False,
            dry_run=False,
            interval=60,
            limit=20,
            model=None,
            provider=None,
        )
    )

    assert code == 0
    assert calls == [
        {
            "sources": ("granola",),
            "interval_seconds": 60,
            "create_linear": False,
            "dry_run": False,
            "limit": 20,
            "review_slack": True,
        }
    ]


@pytest.mark.parametrize(
    ("config_write_enabled", "flag_enabled", "expected_create", "expected_dry_run"),
    [
        (True, True, True, False),
        (True, False, False, True),
        (False, True, False, True),
    ],
)
def test_cli_daemon_direct_linear_requires_both_config_and_flag(
    monkeypatch,
    config_write_enabled,
    flag_enabled,
    expected_create,
    expected_dry_run,
):
    calls = []
    cfg = IntelligenceConfig(
        enabled=True,
        create_linear=config_write_enabled,
        slack=IntelligenceSlackConfig(review_before_linear=False),
        sources={"granola": SourceConfig(enabled=True), "grain": SourceConfig(enabled=False)},
    )

    monkeypatch.setattr(intelligence_cli, "load_intelligence_config", lambda: cfg)
    monkeypatch.setattr(intelligence_cli, "_build_adapters", lambda config, sources: {})
    monkeypatch.setattr(intelligence_cli, "_warn_model_egress", lambda sources: None)
    monkeypatch.setattr(intelligence_cli, "IntelligenceRunner", lambda *args, **kwargs: object())
    monkeypatch.setattr(intelligence_cli, "run_daemon", lambda runner, **kwargs: calls.append(kwargs))

    code = intelligence_cli.cmd_intelligence(
        SimpleNamespace(
            intelligence_command="daemon",
            source=None,
            all=True,
            create_linear=flag_enabled,
            review_slack=False,
            dry_run=False,
            interval=60,
            limit=20,
            model=None,
            provider=None,
        )
    )

    assert code == 0
    assert calls[0]["create_linear"] is expected_create
    assert calls[0]["review_slack"] is False
    assert calls[0]["dry_run"] is expected_dry_run
