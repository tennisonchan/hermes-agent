from __future__ import annotations

import sqlite3
from contextlib import nullcontext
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
from hermes_cli.intelligence.ledger import IntelligenceLedger
from hermes_cli.intelligence.models import CandidateItem, RunResult, SinkWrite, SourceRecording, SourceRecordingRef, SourceRef
from hermes_cli.intelligence.normalizer import normalize_recording
from hermes_cli.intelligence.planner import plan_linear_issues
from hermes_cli.intelligence.runner import IntelligenceRunner
from hermes_cli.intelligence.sinks.linear import LinearSink
from hermes_cli.intelligence.sinks.slack_review import SlackReviewSink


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

    assert pk_columns == ["meeting_key", "candidate_key"]
    assert ledger.conn.execute("SELECT COUNT(*) FROM candidate_items").fetchone()[0] == 1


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


def test_linear_sink_uses_existing_marker_before_creating_issue():
    calls = []

    def transport(api_key, query, variables):
        calls.append((query, variables))
        if "issueSearch" in query:
            return {"issueSearch": {"nodes": [{"identifier": "TRUE-123", "url": "https://linear/TRUE-123"}]}}
        raise AssertionError("create path should not be called when marker already exists")

    sink = LinearSink(IntelligenceLinearConfig(team_key="TRUE"), api_key="linear-key", transport=transport)

    write = sink.existing_issue_for_marker("candidate-1")

    assert write is not None
    assert write.status == "existing"
    assert write.external_id == "TRUE-123"
    assert calls[0][1] == {"term": "hermes-intel:candidate_key=candidate-1"}


def test_linear_sink_attaches_configured_labels_when_creating_issue():
    calls = []

    def transport(api_key, query, variables):
        calls.append((query, variables))
        if "issueSearch" in query:
            return {"issueSearch": {"nodes": []}}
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
            raw={"id": "note-1", "title": "Client call", "transcript": [{"text": "Follow up.", "start_time": 12}]},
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
    assert blocks[1]["type"] == "actions"
    assert [element["action_id"] for element in blocks[1]["elements"]] == [
        "hermes_intelligence_approve",
        "hermes_intelligence_edit",
        "hermes_intelligence_reject",
    ]
    assert all(element["value"] == plan.candidate_key for element in blocks[1]["elements"])
    assert f"hermes intelligence approve {plan.candidate_key}" in blocks[2]["elements"][0]["text"]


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
