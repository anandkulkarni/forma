"""Explicit previews of a rendered Forma figure. Keep control sequences out of logs."""

import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .syntax import FormaError


def choose_target(target, interactive):
    if target in ("text", "viewer"):
        return target
    if not interactive:
        return "text"
    term = os.environ.get("TERM", "").lower()
    if target == "terminal" or "sixel" in term or os.environ.get("WT_SESSION"):
        return "terminal"
    if (
        sys.platform in ("win32", "darwin")
        or os.environ.get("DISPLAY")
        or os.environ.get("WAYLAND_DISPLAY")
    ):
        return "viewer"
    return "text"


def open_viewer(path):
    if sys.platform == "win32":
        os.startfile(str(path))
    else:
        command = "open" if sys.platform == "darwin" else "xdg-open"
        # Invoke the OS association on our own absolute PNG path, without a shell.
        subprocess.run(
            [command, str(path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=10,
        )


def sixel(image, colors=32):
    """Encode six scan lines per band, with one bit plane per palette entry."""
    from PIL import Image

    indexed = image.convert("RGB").quantize(colors=colors, dither=Image.Dither.NONE)
    w, h = indexed.size
    palette = indexed.getpalette()
    parts = [f'\x1bP0;0;0q"1;1;{w};{h}']
    for _, index in indexed.getcolors():
        rgb = palette[3 * index : 3 * index + 3]
        parts.append(f"#{index};2;" + ";".join(str(round(c * 100 / 255)) for c in rgb))
    pixels = indexed.tobytes()
    for y in range(0, h, 6):
        if y:
            parts.append("-")
        planes = {}
        for j in range(min(6, h - y)):
            start = (y + j) * w
            for x, color in enumerate(pixels[start : start + w]):
                if color not in planes:
                    planes[color] = bytearray(w)
                planes[color][x] |= 1 << j
        for index, plane in planes.items():
            row = "".join(chr(63 + v) for v in plane.rstrip(b"\0"))
            row = re.sub(r"(.)\1{3,}", lambda m: f"!{len(m[0])}{m[1]}", row)
            parts.append(f"#{index}{row}$")
    parts.append("\x1b\\")
    return "".join(parts)


def text_plot(image, columns, lines, ascii_only=False):
    """Pool dark pixels so a thin curve survives downsampling."""
    from PIL import Image, ImageFilter, ImageOps

    w, h = image.size
    scale = min(1, 2 * columns / w, 4 * lines / h)
    width, height = max(1, int(w * scale / 2)), max(1, int(h * scale / 4))
    gray = image.convert("L")
    # Pool foreground pixels on both white plots and black presentation backgrounds.
    if gray.getpixel((0, 0)) < 128:
        gray = ImageOps.invert(gray)
    if scale < 0.7:
        gray = gray.filter(ImageFilter.MinFilter(3))
    dots = gray.resize((2 * width, 4 * height), Image.Resampling.BOX)
    weights = ((1, 8), (2, 16), (4, 32), (64, 128))
    rows = []
    for y in range(height):
        line = []
        for x in range(width):
            mask = sum(
                bit
                for j, pair in enumerate(weights)
                for i, bit in enumerate(pair)
                if dots.getpixel((2 * x + i, 4 * y + j)) < 219
            )
            line.append(("*" if ascii_only else chr(0x2800 + mask)) if mask else " ")
        rows.append("".join(line).rstrip())
    return "\n".join(rows).strip("\n")


def preview(session, fig, target, size, at):
    from .graphics import render

    if not isinstance(target, str) or target not in ("auto", "viewer", "terminal", "text"):
        raise FormaError(at, "E_ARG", 'Choose target "auto", "viewer", "terminal" or "text".')
    selected = choose_target(target, session.output is print and sys.stdout.isatty())
    try:
        from PIL import Image

        buf = io.BytesIO()
        summary = render(fig, buf, size, at)
        if selected == "viewer":
            try:
                session.output_dir.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(
                    prefix="forma-", suffix=".png", dir=session.output_dir, delete=False
                ) as out:
                    path = Path(out.name).resolve()
                    out.write(buf.getbuffer())
                open_viewer(path)
            except (OSError, subprocess.SubprocessError) as exc:
                if target == "viewer":
                    raise FormaError(at, "E_IO", f"Cannot open the figure viewer. {exc}") from exc
            else:
                session.output(str(path))
                return
        columns, lines = shutil.get_terminal_size((90, 28))
        with Image.open(buf) as image:
            if selected == "terminal":
                image.thumbnail(
                    (max(100, min(columns * 8, 1600)), max(100, min((lines - 3) * 16, 1000)))
                )
                # Smooth lighting gradients need more palette entries than line charts.
                session.output(sixel(image, colors=256 if fig.kind in ("surface", "mesh") else 32))
            else:
                ascii_only = False
                if session.output is print:
                    try:
                        "\u28ff".encode(sys.stdout.encoding or "ascii")
                    except UnicodeEncodeError:
                        ascii_only = True
                session.output(
                    text_plot(
                        image,
                        max(10, min(120, columns - 1)),
                        max(4, min(36, lines - 3)),
                        ascii_only,
                    )
                )
                clean = "".join(c if c.isprintable() else " " for c in summary)
                if ascii_only:
                    clean = clean.encode("ascii", "replace").decode()
                session.output(clean)
    except ImportError as exc:
        raise FormaError(at, "E_UNSUPPORTED", "Install the plots extra for rendering.") from exc
