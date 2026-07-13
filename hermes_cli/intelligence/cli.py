from __future__ import annotations

import argparse
import sys

from .adapters.grain import GrainAdapter
from .adapters.granola import GranolaAdapter
from .config import IntelligenceConfig, load_intelligence_config
from .runner import IntelligenceRunner, run_daemon


def build_parser(subparsers, *, cmd_intelligence):
    parser = subparsers.add_parser(
        "intelligence",
        help="Process meeting recordings into Linear candidate issues",
        description="Poll or backfill meeting intelligence sources such as Granola and Grain.",
    )
    sub = parser.add_subparsers(dest="intelligence_command")

    run = sub.add_parser("run", help="Run one intelligence ingestion pass")
    _add_source_args(run)
    run.add_argument("--dry-run", action="store_true", help="Preview without Linear writes (default)")
    run.add_argument("--create-linear", action="store_true", help="Create Linear issues for planned candidates")
    run.add_argument("--review-slack", action="store_true", help="Queue planned candidates for Slack review")
    run.add_argument("--force-reinterpret", action="store_true", help="Ignore cached interpretation for unchanged content")
    run.add_argument("--limit", type=int, default=20, help="Maximum completed recordings per source")
    run.add_argument("--model", default=None, help="Interpreter model override")
    run.add_argument("--provider", default=None, help="Interpreter provider override")

    daemon = sub.add_parser("daemon", help="Poll enabled sources until stopped")
    _add_source_args(daemon)
    daemon.add_argument("--interval", type=int, default=None, help="Poll interval in seconds")
    daemon.add_argument("--dry-run", action="store_true", help="Run daemon without Linear writes")
    daemon.add_argument("--create-linear", action="store_true", help="Allow daemon Linear writes")
    daemon.add_argument("--review-slack", action="store_true", help="Queue planned candidates for Slack review")
    daemon.add_argument("--limit", type=int, default=20, help="Maximum completed recordings per source per tick")
    daemon.add_argument("--model", default=None, help="Interpreter model override")
    daemon.add_argument("--provider", default=None, help="Interpreter provider override")

    approve = sub.add_parser("approve", help="Create the Linear issue for a queued Slack review candidate")
    approve.add_argument("candidate_key", help="Hermes intelligence candidate key from the Slack review message")

    parser.set_defaults(func=cmd_intelligence)
    return parser


def cmd_intelligence(args: argparse.Namespace) -> int:
    cfg = load_intelligence_config()
    command = getattr(args, "intelligence_command", None)
    if command is None:
        print("Run `hermes intelligence --help` for usage.")
        return 2

    if command == "approve":
        runner = IntelligenceRunner(cfg, adapters={})
        try:
            write = runner.approve_review(str(getattr(args, "candidate_key")))
        except Exception as exc:  # noqa: BLE001
            print(f"Failed to approve Slack review: {exc}", file=sys.stderr)
            return 1
        print(f"Created Linear issue for {write.candidate_key}: {write.external_id}")
        if write.external_url:
            print(f"  {write.external_url}")
        return 0

    sources = _resolve_sources(args, cfg, daemon=(command == "daemon"))
    if not sources:
        print("No intelligence sources selected.")
        return 0

    _warn_model_egress(sources)
    runner = IntelligenceRunner(
        cfg,
        adapters=_build_adapters(cfg, sources),
        model=getattr(args, "model", None),
        provider=getattr(args, "provider", None),
    )

    if command == "run":
        create_linear = bool(getattr(args, "create_linear", False))
        review_slack = bool(getattr(args, "review_slack", False))
        dry_run = bool(getattr(args, "dry_run", False)) or not (create_linear or review_slack)
        result = runner.run_once(
            sources=sources,
            create_linear=create_linear,
            dry_run=dry_run,
            force_reinterpret=bool(getattr(args, "force_reinterpret", False)),
            limit=max(1, int(getattr(args, "limit", 20) or 20)),
            review_slack=review_slack,
        )
        effective_review = review_slack or (create_linear and cfg.slack.review_before_linear)
        _print_result(result, create_linear=create_linear and not dry_run, review_slack=effective_review and not dry_run)
        return 1 if result.errors else 0

    if command == "daemon":
        if not cfg.enabled:
            print("intelligence.enabled is false; refusing to start daemon.")
            return 2
        requested_writes = bool(getattr(args, "create_linear", False))
        review_slack = bool(getattr(args, "review_slack", False)) or cfg.slack.review_before_linear
        if review_slack and not cfg.slack.channel:
            print("intelligence.slack.channel is required for Slack review.", file=sys.stderr)
            return 2
        create_linear = requested_writes and cfg.create_linear
        dry_run = bool(getattr(args, "dry_run", False)) or not (create_linear or review_slack)
        if requested_writes and not cfg.create_linear:
            print("intelligence.create_linear is false; daemon will run dry-run.")
        interval = int(getattr(args, "interval", None) or cfg.poll_interval_seconds)
        run_daemon(
            runner,
            sources=sources,
            interval_seconds=max(30, interval),
            create_linear=create_linear,
            dry_run=dry_run,
            limit=max(1, int(getattr(args, "limit", 20) or 20)),
            review_slack=review_slack,
        )
        return 0

    print(f"Unknown intelligence command: {command}")
    return 2


def _add_source_args(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--source", choices=("granola", "grain"), help="Run one source explicitly")
    group.add_argument("--all", action="store_true", help="Run all enabled/default sources")


def _resolve_sources(args: argparse.Namespace, cfg: IntelligenceConfig, *, daemon: bool) -> tuple[str, ...]:
    explicit = getattr(args, "source", None)
    if explicit:
        return (explicit,)
    candidates = tuple(name for name in cfg.default_sources if name in {"granola", "grain"})
    if daemon or getattr(args, "all", False):
        enabled = tuple(name for name in candidates if cfg.source_config(name).enabled)
        return enabled
    return ()


def _build_adapters(cfg: IntelligenceConfig, sources: tuple[str, ...]):
    adapters = {}
    for source in sources:
        source_cfg = cfg.source_config(source)
        if source == "granola":
            adapters[source] = GranolaAdapter(base_url=source_cfg.base_url)
        elif source == "grain":
            adapters[source] = GrainAdapter(base_url=source_cfg.base_url)
    return adapters


def _warn_model_egress(sources: tuple[str, ...]) -> None:
    print(
        "Hermes intelligence will send fetched meeting notes/transcripts to the configured model provider "
        f"for interpretation. Sources: {', '.join(sources)}.",
        file=sys.stderr,
    )


def _print_result(result, *, create_linear: bool, review_slack: bool = False) -> None:
    if review_slack:
        mode = "slack-review"
    else:
        mode = "write" if create_linear else "dry-run"
    print(f"Hermes intelligence {mode}:")
    print(f"  processed: {result.processed}")
    print(f"  interpreted: {result.interpreted}")
    print(f"  reused: {result.reused}")
    print(f"  planned_linear: {result.planned}")
    print(f"  slack_reviewed: {result.reviewed}")
    print(f"  written: {result.written}")
    print(f"  skipped: {result.skipped}")
    for error in result.errors:
        print(f"  error: {error}", file=sys.stderr)
