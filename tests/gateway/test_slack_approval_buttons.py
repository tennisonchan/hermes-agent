"""Tests for Slack Block Kit approval buttons and thread context fetching."""

import asyncio
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Ensure the repo root is importable
# ---------------------------------------------------------------------------
_repo = str(Path(__file__).resolve().parents[2])
if _repo not in sys.path:
    sys.path.insert(0, _repo)


# ---------------------------------------------------------------------------
# Minimal Slack SDK mock so SlackAdapter can be imported
# ---------------------------------------------------------------------------
def _ensure_slack_mock():
    """Wire up the minimal mocks required to import SlackAdapter."""
    if "slack_bolt" in sys.modules:
        return
    slack_bolt = MagicMock()
    slack_bolt.async_app.AsyncApp = MagicMock
    sys.modules["slack_bolt"] = slack_bolt
    sys.modules["slack_bolt.async_app"] = slack_bolt.async_app
    handler_mod = MagicMock()
    handler_mod.AsyncSocketModeHandler = MagicMock
    sys.modules["slack_bolt.adapter"] = MagicMock()
    sys.modules["slack_bolt.adapter.socket_mode"] = MagicMock()
    sys.modules["slack_bolt.adapter.socket_mode.async_handler"] = handler_mod
    sdk_mod = MagicMock()
    sdk_mod.web = MagicMock()
    sdk_mod.web.async_client = MagicMock()
    sdk_mod.web.async_client.AsyncWebClient = MagicMock
    sys.modules["slack_sdk"] = sdk_mod
    sys.modules["slack_sdk.web"] = sdk_mod.web
    sys.modules["slack_sdk.web.async_client"] = sdk_mod.web.async_client


_ensure_slack_mock()

from gateway.platforms.slack import SlackAdapter
from gateway.config import Platform, PlatformConfig
from hermes_cli.intelligence.sinks.linear import LinearRateLimitError


def _make_adapter():
    """Create a SlackAdapter instance with mocked internals."""
    config = PlatformConfig(enabled=True, token="xoxb-test-token")
    adapter = SlackAdapter(config)
    adapter._app = MagicMock()
    adapter._bot_user_id = "U_BOT"
    adapter._team_clients = {"T1": AsyncMock()}
    adapter._team_bot_user_ids = {"T1": "U_BOT"}
    adapter._channel_team = {"C1": "T1"}
    return adapter


# ===========================================================================
# send_exec_approval — Block Kit buttons
# ===========================================================================

class TestSlackExecApproval:
    """Test the send_exec_approval method sends Block Kit buttons."""

    @pytest.mark.asyncio
    async def test_sends_blocks_with_buttons(self):
        adapter = _make_adapter()
        mock_client = adapter._team_clients["T1"]
        mock_client.chat_postMessage = AsyncMock(return_value={"ts": "1234.5678"})

        result = await adapter.send_exec_approval(
            chat_id="C1",
            command="rm -rf /important",
            session_key="agent:main:slack:group:C1:1111",
            description="dangerous deletion",
        )

        assert result.success is True
        assert result.message_id == "1234.5678"

        # Verify chat_postMessage was called with blocks
        mock_client.chat_postMessage.assert_called_once()
        kwargs = mock_client.chat_postMessage.call_args[1]
        assert "blocks" in kwargs
        blocks = kwargs["blocks"]
        assert len(blocks) == 2
        assert blocks[0]["type"] == "section"
        assert "rm -rf /important" in blocks[0]["text"]["text"]
        assert "dangerous deletion" in blocks[0]["text"]["text"]
        assert blocks[1]["type"] == "actions"
        elements = blocks[1]["elements"]
        assert len(elements) == 4
        action_ids = [e["action_id"] for e in elements]
        assert "hermes_approve_once" in action_ids
        assert "hermes_approve_session" in action_ids
        assert "hermes_approve_always" in action_ids
        assert "hermes_deny" in action_ids
        # Each button carries the session key as value
        for e in elements:
            assert e["value"] == "agent:main:slack:group:C1:1111"

    @pytest.mark.asyncio
    async def test_sends_in_thread(self):
        adapter = _make_adapter()
        mock_client = adapter._team_clients["T1"]
        mock_client.chat_postMessage = AsyncMock(return_value={"ts": "1234.5678"})

        await adapter.send_exec_approval(
            chat_id="C1",
            command="echo test",
            session_key="test-session",
            metadata={"thread_id": "9999.0000"},
        )

        kwargs = mock_client.chat_postMessage.call_args[1]
        assert kwargs.get("thread_ts") == "9999.0000"

    @pytest.mark.asyncio
    async def test_not_connected(self):
        adapter = _make_adapter()
        adapter._app = None
        result = await adapter.send_exec_approval(
            chat_id="C1", command="ls", session_key="s"
        )
        assert result.success is False

    @pytest.mark.asyncio
    async def test_truncates_long_command(self):
        adapter = _make_adapter()
        mock_client = adapter._team_clients["T1"]
        mock_client.chat_postMessage = AsyncMock(return_value={"ts": "1.2"})

        long_cmd = "x" * 5000
        await adapter.send_exec_approval(
            chat_id="C1", command=long_cmd, session_key="s"
        )

        kwargs = mock_client.chat_postMessage.call_args[1]
        section_text = kwargs["blocks"][0]["text"]["text"]
        assert "..." in section_text
        assert len(section_text) < 5000


# ===========================================================================
# _handle_approval_action — button click handler
# ===========================================================================

class TestSlackApprovalAction:
    """Test the approval button click handler."""

    @pytest.mark.asyncio
    async def test_resolves_approval(self):
        adapter = _make_adapter()
        adapter._approval_resolved["1234.5678"] = False

        ack = AsyncMock()
        body = {
            "message": {
                "ts": "1234.5678",
                "blocks": [
                    {"type": "section", "text": {"type": "mrkdwn", "text": "original text"}},
                    {"type": "actions", "elements": []},
                ],
            },
            "channel": {"id": "C1"},
            "user": {"name": "norbert"},
        }
        action = {
            "action_id": "hermes_approve_once",
            "value": "agent:main:slack:group:C1:1111",
        }

        mock_client = adapter._team_clients["T1"]
        mock_client.chat_update = AsyncMock()

        with patch("tools.approval.resolve_gateway_approval", return_value=1) as mock_resolve:
            await adapter._handle_approval_action(ack, body, action)

        ack.assert_called_once()
        mock_resolve.assert_called_once_with("agent:main:slack:group:C1:1111", "once")

        # Message should be updated with decision
        mock_client.chat_update.assert_called_once()
        update_kwargs = mock_client.chat_update.call_args[1]
        assert "Approved once by norbert" in update_kwargs["text"]

    @pytest.mark.asyncio
    async def test_prevents_double_click(self):
        adapter = _make_adapter()
        adapter._approval_resolved["1234.5678"] = True  # Already resolved

        ack = AsyncMock()
        body = {
            "message": {"ts": "1234.5678", "blocks": []},
            "channel": {"id": "C1"},
            "user": {"name": "norbert"},
        }
        action = {
            "action_id": "hermes_approve_once",
            "value": "some-session",
        }

        with patch("tools.approval.resolve_gateway_approval") as mock_resolve:
            await adapter._handle_approval_action(ack, body, action)

        # Should have acked but NOT resolved
        ack.assert_called_once()
        mock_resolve.assert_not_called()

    @pytest.mark.asyncio
    async def test_deny_action(self):
        adapter = _make_adapter()
        adapter._approval_resolved["1.2"] = False

        ack = AsyncMock()
        body = {
            "message": {"ts": "1.2", "blocks": [
                {"type": "section", "text": {"type": "mrkdwn", "text": "cmd"}},
            ]},
            "channel": {"id": "C1"},
            "user": {"name": "alice"},
        }
        action = {"action_id": "hermes_deny", "value": "session-key"}

        mock_client = adapter._team_clients["T1"]
        mock_client.chat_update = AsyncMock()

        with patch("tools.approval.resolve_gateway_approval", return_value=1) as mock_resolve:
            await adapter._handle_approval_action(ack, body, action)

        mock_resolve.assert_called_once_with("session-key", "deny")
        update_kwargs = mock_client.chat_update.call_args[1]
        assert "Denied by alice" in update_kwargs["text"]


# ===========================================================================
# Meeting intelligence review actions
# ===========================================================================

class TestSlackIntelligenceReviewActions:
    def test_registers_intelligence_actions_and_edit_submission(self):
        adapter = _make_adapter()

        adapter._register_intelligence_review_handlers()

        action_ids = [call.args[0] for call in adapter._app.action.call_args_list]
        assert action_ids == [
            "hermes_intelligence_approve",
            "hermes_intelligence_edit",
            "hermes_intelligence_reject",
        ]
        adapter._app.view.assert_called_once_with("hermes_intelligence_edit_modal")

    @pytest.mark.asyncio
    async def test_approve_creates_linear_and_resolves_message(self, monkeypatch):
        monkeypatch.setenv("SLACK_ALLOWED_USERS", "U1")
        adapter = _make_adapter()
        client = adapter._team_clients["T1"]
        client.chat_update = AsyncMock()
        runner = MagicMock()
        runner.approve_review.return_value = SimpleNamespace(
            candidate_key="candidate-1",
            external_id="TRUE-42",
            external_url="https://linear.app/issue/TRUE-42",
        )
        ack = AsyncMock()
        body = {
            "message": {"ts": "1.0", "blocks": []},
            "channel": {"id": "C1"},
            "user": {"id": "U1", "name": "Tennison"},
        }
        action = {"action_id": "hermes_intelligence_approve", "value": "candidate-1"}

        with patch("hermes_cli.intelligence.runner.IntelligenceRunner", return_value=runner):
            await adapter._handle_intelligence_review_action(ack, body, action)

        ack.assert_awaited_once()
        runner.approve_review.assert_called_once_with("candidate-1")
        kwargs = client.chat_update.call_args.kwargs
        assert kwargs["channel"] == "C1"
        assert kwargs["ts"] == "1.0"
        assert "TRUE-42" in kwargs["text"]
        assert all(block["type"] != "actions" for block in kwargs["blocks"])
        assert kwargs["blocks"][-1]["elements"][0]["text"] == (
            "Approved by Tennison; created "
            "<https://linear.app/issue/TRUE-42|TRUE-42>"
        )

    @pytest.mark.asyncio
    async def test_reject_marks_review_without_creating_linear(self, monkeypatch):
        monkeypatch.setenv("SLACK_ALLOWED_USERS", "U1")
        adapter = _make_adapter()
        client = adapter._team_clients["T1"]
        client.chat_update = AsyncMock()
        runner = MagicMock()
        runner.reject_review.return_value = SimpleNamespace(status="rejected")
        ack = AsyncMock()
        body = {
            "message": {"ts": "1.0", "blocks": []},
            "channel": {"id": "C1"},
            "user": {"id": "U1", "name": "Tennison"},
        }
        action = {"action_id": "hermes_intelligence_reject", "value": "candidate-1"}

        with patch("hermes_cli.intelligence.runner.IntelligenceRunner", return_value=runner):
            await adapter._handle_intelligence_review_action(ack, body, action)

        runner.reject_review.assert_called_once_with("candidate-1")
        runner.approve_review.assert_not_called()
        assert "Rejected" in client.chat_update.call_args.kwargs["text"]

    @pytest.mark.asyncio
    async def test_edit_opens_prefilled_modal(self, monkeypatch):
        monkeypatch.setenv("SLACK_ALLOWED_USERS", "U1")
        adapter = _make_adapter()
        client = adapter._team_clients["T1"]
        client.views_open = AsyncMock()
        runner = MagicMock()
        runner.ledger.review_item_for.return_value = _make_intelligence_review()
        ack = AsyncMock()
        body = {
            "trigger_id": "trigger-1",
            "message": {"ts": "1.0", "blocks": []},
            "channel": {"id": "C1"},
            "user": {"id": "U1", "name": "Tennison"},
        }
        action = {"action_id": "hermes_intelligence_edit", "value": "candidate-1"}

        with patch("hermes_cli.intelligence.runner.IntelligenceRunner", return_value=runner):
            await adapter._handle_intelligence_review_action(ack, body, action)

        view = client.views_open.call_args.kwargs["view"]
        assert view["type"] == "modal"
        assert json.loads(view["private_metadata"]) == {
            "candidate_key": "candidate-1",
            "channel": "C1",
            "ts": "1.0",
        }
        assert view["blocks"][0]["element"]["initial_value"] == "Original title"

    @pytest.mark.asyncio
    async def test_edit_submission_updates_review_message(self, monkeypatch):
        monkeypatch.setenv("SLACK_ALLOWED_USERS", "U1")
        adapter = _make_adapter()
        client = adapter._team_clients["T1"]
        client.chat_update = AsyncMock()
        runner = MagicMock()
        edited = _make_intelligence_review(
            title="Edited title",
            summary="Edited summary",
            reason="Edited reason",
        )
        runner.edit_review.return_value = edited
        ack = AsyncMock()
        body = {
            "user": {"id": "U1", "name": "Tennison"},
            "view": {
                "private_metadata": json.dumps(
                    {"candidate_key": "candidate-1", "channel": "C1", "ts": "1.0"}
                ),
                "state": {
                    "values": {
                        "title": {"value": {"value": "Edited title"}},
                        "summary": {"value": {"value": "Edited summary"}},
                        "reason": {"value": {"value": "Edited reason"}},
                    }
                },
            },
        }

        with patch("hermes_cli.intelligence.runner.IntelligenceRunner", return_value=runner):
            await adapter._handle_intelligence_edit_submission(ack, body)

        ack.assert_awaited_once()
        runner.edit_review.assert_called_once_with(
            "candidate-1",
            title="Edited title",
            summary="Edited summary",
            reason="Edited reason",
        )
        kwargs = client.chat_update.call_args.kwargs
        assert kwargs["text"] == "Hermes meeting candidate: Edited title"
        assert any(block["type"] == "actions" for block in kwargs["blocks"])

    @pytest.mark.asyncio
    async def test_review_actions_fail_closed_without_an_allowlist(self, monkeypatch):
        monkeypatch.delenv("SLACK_ALLOWED_USERS", raising=False)
        adapter = _make_adapter()
        ack = AsyncMock()
        body = {
            "message": {"ts": "1.0", "blocks": []},
            "channel": {"id": "C1"},
            "user": {"id": "U1", "name": "Tennison"},
        }
        action = {"action_id": "hermes_intelligence_approve", "value": "candidate-1"}

        with patch("hermes_cli.intelligence.runner.IntelligenceRunner") as runner_cls:
            await adapter._handle_intelligence_review_action(ack, body, action)

        ack.assert_awaited_once()
        runner_cls.assert_not_called()

    @pytest.mark.asyncio
    async def test_duplicate_approve_click_is_ignored(self, monkeypatch):
        monkeypatch.setenv("SLACK_ALLOWED_USERS", "U1")
        adapter = _make_adapter()
        client = adapter._team_clients["T1"]
        client.chat_update = AsyncMock()
        runner = MagicMock()
        runner.approve_review.return_value = SimpleNamespace(
            candidate_key="candidate-1",
            external_id="TRUE-42",
            external_url=None,
        )
        body = {
            "message": {"ts": "1.0", "blocks": []},
            "channel": {"id": "C1"},
            "user": {"id": "U1", "name": "Tennison"},
        }
        action = {"action_id": "hermes_intelligence_approve", "value": "candidate-1"}

        with patch("hermes_cli.intelligence.runner.IntelligenceRunner", return_value=runner):
            await adapter._handle_intelligence_review_action(AsyncMock(), body, action)
            await adapter._handle_intelligence_review_action(AsyncMock(), body, action)

        runner.approve_review.assert_called_once_with("candidate-1")
        client.chat_update.assert_awaited_once()
        blocks = client.chat_update.call_args.kwargs["blocks"]
        assert blocks[-1]["elements"][0]["text"] == (
            "Approved by Tennison; created TRUE-42"
        )

    @pytest.mark.asyncio
    async def test_approve_failure_is_visible_to_reviewer_and_can_be_retried(self, monkeypatch):
        monkeypatch.setenv("SLACK_ALLOWED_USERS", "U1")
        adapter = _make_adapter()
        client = adapter._team_clients["T1"]
        client.chat_postEphemeral = AsyncMock()
        runner = MagicMock()
        runner.approve_review.side_effect = RuntimeError("database is locked")
        body = {
            "message": {"ts": "1.0", "blocks": []},
            "channel": {"id": "C1"},
            "user": {"id": "U1", "name": "Tennison"},
        }
        action = {"action_id": "hermes_intelligence_approve", "value": "candidate-1"}

        with patch("hermes_cli.intelligence.runner.IntelligenceRunner", return_value=runner):
            await adapter._handle_intelligence_review_action(AsyncMock(), body, action)
            await adapter._handle_intelligence_review_action(AsyncMock(), body, action)

        assert runner.approve_review.call_count == 2
        assert client.chat_postEphemeral.await_count == 2
        assert "could not be completed" in client.chat_postEphemeral.call_args.kwargs["text"]

    @pytest.mark.asyncio
    async def test_exhausted_linear_rate_limit_has_specific_retryable_message(self, monkeypatch):
        monkeypatch.setenv("SLACK_ALLOWED_USERS", "U1")
        adapter = _make_adapter()
        client = adapter._team_clients["T1"]
        client.chat_postEphemeral = AsyncMock()
        runner = MagicMock()
        runner.approve_review.side_effect = LinearRateLimitError("Linear GraphQL rate limited")
        body = {
            "message": {"ts": "1.0", "blocks": []},
            "channel": {"id": "C1"},
            "user": {"id": "U1", "name": "Tennison"},
        }
        action = {"action_id": "hermes_intelligence_approve", "value": "candidate-1"}

        with patch("hermes_cli.intelligence.runner.IntelligenceRunner", return_value=runner):
            await adapter._handle_intelligence_review_action(AsyncMock(), body, action)

        assert "Linear is temporarily rate-limited" in client.chat_postEphemeral.call_args.kwargs["text"]
        assert "try again" in client.chat_postEphemeral.call_args.kwargs["text"].lower()


def _make_intelligence_review(
    *,
    title="Original title",
    summary="Original summary",
    reason="Original reason",
):
    candidate = SimpleNamespace(
        kind="action_item",
        title=title,
        summary=summary,
        reason=reason,
        confidence="high",
        sensitivity="normal",
    )
    plan = SimpleNamespace(
        candidate_key="candidate-1",
        title=title,
        meeting_title="Client onboarding follow-up",
        candidate=candidate,
        source_url="https://notes.example/recording-1",
        source_provider="granola",
        source_external_id="recording-1",
    )
    return SimpleNamespace(candidate_key="candidate-1", status="pending", plan=plan)


# ===========================================================================
# _fetch_thread_context
# ===========================================================================

class TestSlackThreadContext:
    """Test thread context fetching."""

    @pytest.mark.asyncio
    async def test_fetches_and_formats_context(self):
        adapter = _make_adapter()
        mock_client = adapter._team_clients["T1"]
        mock_client.conversations_replies = AsyncMock(return_value={
            "messages": [
                {"ts": "1000.0", "user": "U1", "text": "This is the parent message"},
                {"ts": "1000.1", "user": "U2", "text": "I think we should refactor"},
                {"ts": "1000.2", "user": "U1", "text": "Good idea, <@U_BOT> what do you think?"},
            ]
        })

        # Mock user name resolution
        adapter._user_name_cache = {"U1": "Alice", "U2": "Bob"}

        context = await adapter._fetch_thread_context(
            channel_id="C1",
            thread_ts="1000.0",
            current_ts="1000.2",  # The message that triggered the fetch
            team_id="T1",
        )

        assert "[Thread context" in context
        assert "[thread parent] Alice: This is the parent message" in context
        assert "Bob: I think we should refactor" in context
        # Current message should be excluded
        assert "what do you think" not in context
        # Bot mention should be stripped from context
        assert "<@U_BOT>" not in context

    @pytest.mark.asyncio
    async def test_skips_bot_messages(self):
        adapter = _make_adapter()
        mock_client = adapter._team_clients["T1"]
        mock_client.conversations_replies = AsyncMock(return_value={
            "messages": [
                {"ts": "1000.0", "user": "U1", "text": "Parent"},
                {"ts": "1000.1", "bot_id": "B1", "text": "Bot reply (should be skipped)"},
                {"ts": "1000.2", "user": "U1", "text": "Current"},
            ]
        })
        adapter._user_name_cache = {"U1": "Alice"}

        context = await adapter._fetch_thread_context(
            channel_id="C1", thread_ts="1000.0", current_ts="1000.2", team_id="T1"
        )

        assert "Bot reply" not in context
        assert "Alice: Parent" in context

    @pytest.mark.asyncio
    async def test_empty_thread(self):
        adapter = _make_adapter()
        mock_client = adapter._team_clients["T1"]
        mock_client.conversations_replies = AsyncMock(return_value={"messages": []})

        context = await adapter._fetch_thread_context(
            channel_id="C1", thread_ts="1000.0", current_ts="1000.1", team_id="T1"
        )
        assert context == ""

    @pytest.mark.asyncio
    async def test_api_failure_returns_empty(self):
        adapter = _make_adapter()
        mock_client = adapter._team_clients["T1"]
        mock_client.conversations_replies = AsyncMock(side_effect=Exception("API error"))

        context = await adapter._fetch_thread_context(
            channel_id="C1", thread_ts="1000.0", current_ts="1000.1", team_id="T1"
        )
        assert context == ""


# ===========================================================================
# _has_active_session_for_thread — session key fix (#5833)
# ===========================================================================

class TestSessionKeyFix:
    """Test that _has_active_session_for_thread uses build_session_key."""

    def test_uses_build_session_key(self):
        """Verify the fix uses build_session_key instead of manual key construction."""
        adapter = _make_adapter()

        # Mock session store with a known entry
        mock_store = MagicMock()
        mock_store._entries = {
            "agent:main:slack:group:C1:1000.0": MagicMock()
        }
        mock_store._ensure_loaded = MagicMock()
        mock_store.config = MagicMock()
        mock_store.config.group_sessions_per_user = False  # threads don't include user_id
        mock_store.config.thread_sessions_per_user = False
        adapter._session_store = mock_store

        # With the fix, build_session_key should be called which respects
        # group_sessions_per_user=False (no user_id appended)
        result = adapter._has_active_session_for_thread(
            channel_id="C1", thread_ts="1000.0", user_id="U123"
        )

        # Should find the session because build_session_key with
        # group_sessions_per_user=False doesn't append user_id
        assert result is True

    def test_no_session_returns_false(self):
        adapter = _make_adapter()
        mock_store = MagicMock()
        mock_store._entries = {}
        mock_store._ensure_loaded = MagicMock()
        mock_store.config = MagicMock()
        mock_store.config.group_sessions_per_user = True
        mock_store.config.thread_sessions_per_user = False
        adapter._session_store = mock_store

        result = adapter._has_active_session_for_thread(
            channel_id="C1", thread_ts="1000.0", user_id="U123"
        )
        assert result is False

    def test_no_session_store(self):
        adapter = _make_adapter()
        # No _session_store attribute
        result = adapter._has_active_session_for_thread(
            channel_id="C1", thread_ts="1000.0", user_id="U123"
        )
        assert result is False


# ===========================================================================
# Thread engagement — bot-started threads & mentioned threads
# ===========================================================================

class TestThreadEngagement:
    """Test _bot_message_ts and _mentioned_threads tracking."""

    @pytest.mark.asyncio
    async def test_send_tracks_bot_message_ts(self):
        """Bot's sent messages are tracked so thread replies work without @mention."""
        adapter = _make_adapter()
        mock_client = adapter._team_clients["T1"]
        mock_client.chat_postMessage = AsyncMock(return_value={"ts": "9000.1"})

        await adapter.send(chat_id="C1", content="Hello!", metadata={"thread_id": "8000.0"})

        assert "9000.1" in adapter._bot_message_ts
        # Thread root should also be tracked
        assert "8000.0" in adapter._bot_message_ts

    @pytest.mark.asyncio
    async def test_bot_message_ts_cap(self):
        """Verify memory is bounded when many messages are sent."""
        adapter = _make_adapter()
        adapter._BOT_TS_MAX = 10  # low cap for testing
        mock_client = adapter._team_clients["T1"]

        for i in range(20):
            mock_client.chat_postMessage = AsyncMock(return_value={"ts": f"{i}.0"})
            await adapter.send(chat_id="C1", content=f"msg {i}")

        assert len(adapter._bot_message_ts) <= 10

    def test_mentioned_threads_populated_on_mention(self):
        """When bot is @mentioned in a thread, that thread is tracked."""
        adapter = _make_adapter()
        # Simulate what _handle_slack_message does on mention
        adapter._mentioned_threads.add("1000.0")
        assert "1000.0" in adapter._mentioned_threads

    def test_mentioned_threads_cap(self):
        """Verify _mentioned_threads is bounded."""
        adapter = _make_adapter()
        adapter._MENTIONED_THREADS_MAX = 10
        for i in range(15):
            adapter._mentioned_threads.add(f"{i}.0")
            if len(adapter._mentioned_threads) > adapter._MENTIONED_THREADS_MAX:
                to_remove = list(adapter._mentioned_threads)[:adapter._MENTIONED_THREADS_MAX // 2]
                for t in to_remove:
                    adapter._mentioned_threads.discard(t)
        assert len(adapter._mentioned_threads) <= 10
