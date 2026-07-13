from __future__ import annotations

import argparse
import os
import sys


def main() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--model", default=None)
    parser.add_argument("--provider", default=None)
    args = parser.parse_args()

    prompt = sys.stdin.read()
    if not prompt.strip():
        print("Interpreter prompt is empty.", file=sys.stderr)
        return 2

    os.environ["HERMES_SESSION_SOURCE"] = "tool"
    from cli import main as run_cli

    run_cli(
        query=prompt,
        toolsets="none",
        model=args.model,
        provider=args.provider,
        quiet=True,
        ephemeral=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
