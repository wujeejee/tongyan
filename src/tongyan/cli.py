"""Command line entry point: `tongyan <step>` or `python -m tongyan <step>`."""

import argparse
import json
import sys
from pathlib import Path

from . import agreement, analysis, evaluate, experiments, phrasings, session
from .config import Paths

STEPS = {
    "phrasings": ("generate and validate the four phrasings", phrasings.run),
    "evaluate": ("benchmark the tested models", evaluate.run),
    "methods": ("mitigation experiments on the base model", experiments.run),
    "agreement": ("judge reliability and the human rating sheet", agreement.run),
    "summary": ("collect all reported numbers", analysis.run),
    "plots": ("draw the figures", lambda: __import__("tongyan.plots", fromlist=["run"]).run()),
}
SMALL_STEPS = ("small-train", "small-generate", "small-judge")
PIPELINE = ["phrasings", "evaluate", "methods", "agreement", "summary", "plots"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tongyan", description=__doc__)
    parser.add_argument("step", choices=[*STEPS, *SMALL_STEPS, "all"])
    parser.add_argument("--data", help="dataset directory (default: $TONGYAN_DATA or ./data)")
    parser.add_argument("--results", help="output directory (default: $TONGYAN_RESULTS or ./results)")
    parser.add_argument("--cache", help="API cache directory (default: $TONGYAN_CACHE or ./cache)")
    parser.add_argument(
        "--offline", choices=["chat", "all"], default="", help="fail instead of calling the API on a cache miss"
    )
    parser.add_argument(
        "--reuse-exemplars",
        action="store_true",
        help="methods: use data/teacher_exemplars.jsonl instead of writing new ones",
    )
    parser.add_argument("--lora", choices=["lora50", "lora25", "distill"], help="small-train: which run")
    args = parser.parse_args(argv)

    env = Paths.from_env()
    paths = Paths(
        data=Path(args.data) if args.data else env.data,
        results=Path(args.results) if args.results else env.results,
        cache=Path(args.cache) if args.cache else env.cache,
    )
    session.setup(paths, offline=args.offline)

    if args.step in SMALL_STEPS:
        from . import small

        if args.step == "small-train":
            out = small.train(args.lora or "lora50")
        elif args.step == "small-generate":
            out = len(small.generate())
        else:
            out = len(small.judge())
        print(json.dumps(out, ensure_ascii=False, indent=1) if isinstance(out, dict) else out)
    else:
        for step in PIPELINE if args.step == "all" else [args.step]:
            _, fn = STEPS[step]
            out = fn(not args.reuse_exemplars) if step == "methods" else fn()
            print(step, "done", f"({len(out)} rows)" if isinstance(out, list) else "")

    misses = session.client().misses
    if misses:
        print(f"{len(misses)} cache misses in offline mode, first: {misses[0]}", file=sys.stderr)
        return 1
    return 0
