"""The Forma command line."""

import argparse
import sys
from pathlib import Path

from .runtime import Session
from .syntax import FormaError, parse
from .values import show


def positive(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def parser():
    p = argparse.ArgumentParser(prog="forma", description="Compile and run Forma mathematics.")
    p.add_argument("--version", action="version", version="Forma 0.1.0")
    commands = p.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("run", "execute a script and show its final expression"),
        ("check", "check a program without performing effects"),
        ("verify", "check theorems without executing a script"),
        ("repl", "start an interactive session"),
    ]:
        sub = commands.add_parser(name, help=help_text)
        if name != "repl":
            inputs = sub.add_mutually_exclusive_group(required=True)
            inputs.add_argument("file", nargs="?", help="UTF-8 script or - for standard input")
            inputs.add_argument("-e", "--eval", metavar="SOURCE", help="inline source")
        sub.add_argument("-I", "--module-path", action="append", default=[], metavar="DIR")
        if name == "verify":
            sub.add_argument(
                "--emit-lean",
                metavar="FILE",
                help="write faithful Lean 4 translation to FILE (or - for stdout)",
            )
        if name in ("run", "repl"):
            sub.add_argument(
                "--budget", type=int, default=256, help="exact work units per request (default 256)"
            )
            sub.add_argument(
                "--steps", type=positive, default=1000000, help="evaluation steps per submission"
            )
            sub.add_argument("--output-dir", default=".", help="directory for display() figures")
    return p


def repl(session):
    tty = sys.stdin.isatty()
    if tty:
        print("Forma 0.1.0     :quit to exit")
    buf = ""
    while True:
        try:
            line = input(("... " if buf else ">>> ") if tty else "")
        except EOFError:
            if buf:
                print("E_PARSE: Incomplete submission.", file=sys.stderr)
                return 1
            return 0
        except KeyboardInterrupt:
            buf = ""
            print()
            continue
        if not buf and line.strip() in (":q", ":quit", ":exit"):
            return 0
        buf += line + "\n"
        try:
            try:
                parse(buf, "<repl>")
            except FormaError as exc:
                if exc.token.kind == "end" and exc.message.startswith("Unclosed"):
                    continue
                raise
            result = session.submit(buf, "<repl>")
            if result is not None:
                print(show(result))
        except FormaError as exc:
            print(exc, file=sys.stderr)
        except KeyboardInterrupt:
            print("Interrupted.", file=sys.stderr)
        buf = ""


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and not stream.isatty():
            stream.reconfigure(encoding="utf-8")
    p = parser()
    args = p.parse_args(argv)
    if getattr(args, "budget", 0) < 0:
        p.error("--budget must be nonnegative")
    session = Session(
        roots=args.module_path,
        budget=getattr(args, "budget", 256),
        steps=getattr(args, "steps", 1000000),
        output_dir=getattr(args, "output_dir", "."),
    )
    try:
        if args.command == "repl":
            return repl(session)
        file = args.file or "<expression>"
        if file == "-":
            source = sys.stdin.buffer.read().decode("utf-8-sig")
        elif args.eval is not None:
            source = args.eval
        else:
            source = Path(file).read_text(encoding="utf-8-sig")
        result = session.submit(source, file, args.command)
        if args.command == "check":
            print(f"{file}: OK")
        elif args.command == "verify":
            for label, report in result.items():
                print(label, show(report))
            if not result:
                print("No theorems.")
            if getattr(args, "emit_lean", None):
                from .lean import translate_program

                program = session.compiler.compile(source, file, session.scope)
                lean_text, _ = translate_program(program, file)
                if args.emit_lean == "-":
                    print(lean_text, end="")
                else:
                    Path(args.emit_lean).write_text(lean_text, encoding="utf-8")
            if any(report["status"] != "verified" for report in result.values()):
                return 1
        elif result is not None:
            print(show(result))
        return 0
    except FormaError as exc:
        print(exc, file=sys.stderr)
        return 1
    except (OSError, UnicodeError) as exc:
        print(f"E_IO: {exc}", file=sys.stderr)
        return 1
    except RecursionError:
        print("E_LIMIT: Expression nesting is too deep.", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
