from __future__ import annotations

from pathlib import Path

from .run import main


def main() -> None:  # type: ignore[override]
    import sys

    root = Path(__file__).resolve().parents[1]
    demo_path = root / "examples" / "demo.jsonl"
    out_path = root / "outputs" / "demo_predictions.jsonl"
    sys.argv = [
        "simep-demo",
        "--data",
        str(demo_path),
        "--output",
        str(out_path),
        "--scorer",
        "lexical",
        "--k",
        "3",
        "--pretty",
    ]
    from .run import main as run_main

    run_main()


if __name__ == "__main__":
    main()
