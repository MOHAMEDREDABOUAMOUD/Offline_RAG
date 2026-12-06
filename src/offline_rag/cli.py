"""Command line entry point: offline-rag ingest | ask | evaluate."""

from __future__ import annotations

import argparse
import sys

NOT_IMPLEMENTED_EXIT_CODE = 2


def _not_implemented(name: str, issue: int) -> int:
    print(f"'{name}' is not implemented yet (see issue #{issue}).", file=sys.stderr)
    return NOT_IMPLEMENTED_EXIT_CODE


def cmd_ingest(args: argparse.Namespace) -> int:
    return _not_implemented("ingest", 11)


def cmd_ask(args: argparse.Namespace) -> int:
    return _not_implemented("ask", 14)


def cmd_evaluate(args: argparse.Namespace) -> int:
    return _not_implemented("evaluate", 19)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="offline-rag",
        description="Ask questions about local documents, fully offline.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="load, chunk, embed and index documents")
    ingest.add_argument("--docs-dir", help="folder with PDF / TXT / MD files")
    ingest.add_argument("--rebuild", action="store_true", help="drop the index and rebuild it")
    ingest.set_defaults(func=cmd_ingest)

    ask = sub.add_parser("ask", help="answer a question from the indexed documents")
    ask.add_argument("question", help="the question to answer")
    ask.set_defaults(func=cmd_ask)

    evaluate = sub.add_parser("evaluate", help="run the gold question set and report metrics")
    evaluate.add_argument("--questions", default="eval/gold_questions.json")
    evaluate.set_defaults(func=cmd_evaluate)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
