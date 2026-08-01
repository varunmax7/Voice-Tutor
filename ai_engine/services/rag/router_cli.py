"""Dev-only CLI for eyeballing router decisions.

Not part of the request path. Two modes:

* One-shot::

    python -m ai_engine.services.rag.router_cli "explain chapter 3"
    python -m ai_engine.services.rag.router_cli --grade 7 --subject science "hey"

* Interactive REPL (no query arg)::

    python -m ai_engine.services.rag.router_cli
    > hey
    > చెప్పండి పాఠం 5
    > quit
"""

from __future__ import annotations

import argparse
import sys

from ai_engine.config.loader import load_settings
from ai_engine.services.rag.contracts import ClientContext
from ai_engine.services.rag.router import RagRouter


def _classify(router: RagRouter, ctx: ClientContext, query: str) -> None:
    d = router.route(query, ctx)
    print(
        f"route={d.route.value:7} conf={d.confidence:.2f} "
        f"reason={d.reason:32} ns={d.namespace or '-':16} "
        f"latency={d.latency_ms:.2f}ms"
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="router_cli", description=__doc__)
    p.add_argument("query", nargs="*", help="Query to classify. Omit for REPL mode.")
    p.add_argument("--grade", default="7", help="Grade for bound context (default: 7)")
    p.add_argument("--subject", default="science", help="Subject (default: science)")
    p.add_argument("--language", default="te", choices=["te", "hi", "en"])
    p.add_argument(
        "--unbound",
        action="store_true",
        help="Test with no grade/subject bound (namespace resolves to None).",
    )
    args = p.parse_args(argv)

    settings = load_settings()
    router = RagRouter(settings)

    if args.unbound:
        ctx = ClientContext(session_id="cli", language=args.language)
    else:
        ctx = ClientContext(
            session_id="cli",
            grade=args.grade,
            subject=args.subject,
            language=args.language,
        )
    print(
        f"context: grade={ctx.grade or '-'} subject={ctx.subject or '-'} "
        f"namespace={ctx.namespace(settings.namespace.pattern) or '-'}",
        file=sys.stderr,
    )

    if args.query:
        _classify(router, ctx, " ".join(args.query))
        return 0

    # REPL
    print("(type a query, blank line or 'quit' to exit)", file=sys.stderr)
    try:
        while True:
            try:
                line = input("> ")
            except EOFError:
                break
            if not line.strip() or line.strip().lower() in ("quit", "exit"):
                break
            _classify(router, ctx, line)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
