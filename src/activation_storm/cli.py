"""The two command-line jobs: serve the pages, or run a prompt batch."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="activation-storm")
    commands = parser.add_subparsers(dest="command", required=True)

    serve = commands.add_parser("serve", help="Start the local browser app.")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--log-dir", default="logs")
    serve.add_argument("--disable-logging", action="store_true")
    serve.set_defaults(run=_serve)

    batch = commands.add_parser("batch", help="Run prompts from a text file.")
    batch.add_argument("prompts", type=Path)
    batch.add_argument("--model", required=True)
    batch.add_argument("--name", required=True)
    batch.add_argument("--log-dir", default="logs")
    batch.add_argument("--save-activations", action="store_true")
    batch.set_defaults(run=_batch)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.run(args))


def _serve(args: argparse.Namespace) -> int:
    from .web.server import run_server

    run_server(
        host=args.host,
        port=args.port,
        log_dir=args.log_dir,
        enable_logging=not args.disable_logging,
    )
    return 0


def _read_prompts(path: Path) -> list[tuple[int, str]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"Could not read prompt file {path}: {exc}") from exc

    prompts = []
    for line_number, line in enumerate(lines, start=1):
        prompt = line.strip()
        if not prompt or prompt.startswith("#"):
            continue
        prompts.append((line_number, prompt))
    if not prompts:
        raise ValueError(f"Prompt file {path} contains no prompts.")
    return prompts


def _batch(args: argparse.Namespace) -> int:
    from . import running
    from .metrics import compute_metrics, needs_attention, needs_logits
    from .saving import save_run, validate_batch_id

    try:
        validate_batch_id(args.name)
        prompts = _read_prompts(args.prompts)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    processed = 0
    saved = 0
    failed = 0
    loaded = False
    interrupted = False

    try:
        try:
            running.load_model(args.model)
            loaded = True
        except Exception as exc:
            print(f"Could not load {args.model}: {exc}", file=sys.stderr)
            return 1

        total = len(prompts)
        for position, (line_number, prompt) in enumerate(prompts, start=1):
            activations = None
            processed += 1
            try:
                activations = running.run_prompt(
                    prompt,
                    include_attention=needs_attention() or args.save_activations,
                    include_logits=needs_logits(),
                )
                measured = compute_metrics(activations)
                path = save_run(
                    measured,
                    log_dir=args.log_dir,
                    activations=activations if args.save_activations else None,
                    save_attention=args.save_activations,
                    source="batch",
                    batch_id=args.name,
                )
                saved += 1
                print(f"[{position}/{total}] saved line {line_number} to {path}")
            except KeyboardInterrupt:
                interrupted = True
                print(f"Interrupted while processing line {line_number}.", file=sys.stderr)
                break
            except Exception as exc:
                failed += 1
                print(f"[{position}/{total}] line {line_number} failed: {exc}", file=sys.stderr)
            finally:
                if activations is not None:
                    activations.release()
    except KeyboardInterrupt:
        interrupted = True
        print("Batch interrupted.", file=sys.stderr)
    finally:
        if loaded:
            try:
                running.unload_model()
            except Exception as exc:
                failed += 1
                print(f"Could not unload the model: {exc}", file=sys.stderr)

    print(f"Batch complete: processed {processed}, saved {saved}, failed {failed}.")
    if interrupted:
        return 130
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
