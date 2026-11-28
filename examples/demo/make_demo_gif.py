"""Record the README demo: a search change that quietly hurts retrieval, caught by a check.

Runs the real commands against a project set up by the quickstart (docs/quickstart.md,
steps 1 to 4), captures their output and draws it as terminal frames, with the HTML report
in between, into an animated GIF. Nothing is staged: every number on screen is the one the
tool printed. ``retrieval/connection.json`` is restored afterwards.

    uv run --with pillow python examples/demo/make_demo_gif.py PROJECT \
        --out docs/screenshots/demo.gif

Needs Pillow (fetched by ``uv run --with``, not a Vectraudit dependency), a monospace font
(Menlo on macOS, DejaVu Sans Mono on Linux) and, for the report frame, Google Chrome.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

COLS, ROWS = 110, 24
CELL_W, CELL_H, PAD = 9, 19, 18
WIDTH, HEIGHT = COLS * CELL_W + 2 * PAD, ROWS * CELL_H + 2 * PAD + 26
BG, BAR = (13, 17, 23), (33, 38, 45)
COLOURS = {
    "text": (201, 209, 217),
    "dim": (139, 148, 158),
    "prompt": (63, 185, 80),
    "command": (240, 246, 252),
    "fail": (248, 81, 73),
    "pass": (63, 185, 80),
    "warn": (210, 153, 34),
    "note": (121, 192, 255),
}
FONTS = [
    "/System/Library/Fonts/Menlo.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/dejavu/DejaVuSansMono.ttf",
]
REPORT_TOP = 505  # where the report's "Why" section starts at a 1100 px wide window
CHROME = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "google-chrome",
    "chromium",
]


@dataclass
class Frame:
    lines: list[tuple[str, str]]
    ms: int
    image: Image.Image | None = None


@dataclass
class Terminal:
    """A scrolling screen: (colour, text) lines, rendered when a frame is taken."""

    lines: list[tuple[str, str]] = field(default_factory=list)
    frames: list[Frame] = field(default_factory=list)

    def snap(self, ms: int) -> None:
        self.frames.append(Frame(list(self.lines[-ROWS:]), ms))

    def type(self, command: str, note: str = "") -> None:
        if note:
            self.lines.append(("note", f"# {note}"))
        for end in range(0, len(command) + 1, 3):
            self.lines.append(("command", "$ " + command[:end]))
            self.snap(35)
            self.lines.pop()
        self.lines.append(("command", "$ " + command))
        self.snap(450)

    def output(self, text: str, hold: int = 400) -> None:
        for line in text.rstrip("\n").splitlines():
            self.lines.append((_colour(line), line))
        self.snap(hold)

    def clear(self) -> None:
        self.lines.clear()


def _colour(line: str) -> str:
    stripped = line.strip()
    if stripped.startswith("FAIL") or stripped.startswith("exit 3"):
        return "fail"
    if stripped.startswith("PASS") or stripped.startswith("exit 0"):
        return "pass"
    if stripped.startswith("•") or "dropped by" in stripped:
        return "warn"
    return "text"


def run(project: Path, *args: str) -> str:
    env = {**os.environ, "COLUMNS": str(COLS), "NO_COLOR": "1", "TERM": "dumb"}
    done = subprocess.run(
        [sys.executable, "-m", "vectraudit", *args],
        cwd=project,
        env=env,
        capture_output=True,
        text=True,
    )
    return (done.stdout + done.stderr).rstrip("\n") + f"\nexit {done.returncode}"


def set_nprobe(project: Path, original: dict, nprobe: int) -> None:
    connection = {**original, "params": {**original.get("params", {}), "nprobe": nprobe}}
    (project / "retrieval/connection.json").write_text(json.dumps(connection, indent=2) + "\n")


def report_frame(html: Path) -> Image.Image | None:
    chrome = next((c for c in CHROME if shutil.which(c) or Path(c).exists()), None)
    if chrome is None:
        print("Chrome not found: the demo skips the report frame.", file=sys.stderr)
        return None
    with tempfile.TemporaryDirectory() as tmp:
        shot = Path(tmp) / "report.png"
        subprocess.run(
            [
                chrome,
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                f"--user-data-dir={tmp}/profile",
                "--force-device-scale-factor=1",
                "--window-size=1100,1180",
                f"--screenshot={shot}",
                html.resolve().as_uri(),
            ],
            check=True,
            capture_output=True,
        )
        page = Image.open(shot).convert("RGB")
    # The "Why" reasons and the verified diagnosis: the part that says what went wrong.
    page = page.crop((10, REPORT_TOP, 1090, REPORT_TOP + 500))
    page.thumbnail((WIDTH - 2 * PAD, HEIGHT - 2 * PAD - 26))
    canvas = Image.new("RGB", (WIDTH, HEIGHT), BG)
    canvas.paste(page, ((WIDTH - page.width) // 2, 26 + PAD))
    _chrome_bar(ImageDraw.Draw(canvas), "report.html: why it failed")
    return canvas


def _chrome_bar(draw: ImageDraw.ImageDraw, title: str) -> None:
    draw.rectangle((0, 0, WIDTH, 26), fill=BAR)
    for i, colour in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        draw.ellipse((12 + i * 18, 8, 22 + i * 18, 18), fill=colour)
    draw.text((WIDTH // 2, 13), title, fill=COLOURS["dim"], anchor="mm", font=_font(13))


def _font(size: int) -> ImageFont.FreeTypeFont:
    for path in FONTS:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    raise SystemExit("No monospace font found (Menlo or DejaVu Sans Mono).")


def render(frame: Frame, font: ImageFont.FreeTypeFont) -> Image.Image:
    if frame.image is not None:
        return frame.image
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(image)
    _chrome_bar(draw, "vectraudit: catch retrieval regressions before they merge")
    for row, (colour, text) in enumerate(frame.lines):
        y = 26 + PAD + row * CELL_H
        if colour == "command" and text.startswith("$ "):
            draw.text((PAD, y), "$", fill=COLOURS["prompt"], font=font)
            draw.text((PAD + 2 * CELL_W, y), text[2:], fill=COLOURS["command"], font=font)
        else:
            draw.text((PAD, y), text[:COLS], fill=COLOURS[colour], font=font)
    return image


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("project", type=Path, help="a project set up by the quickstart")
    parser.add_argument("--out", type=Path, default=Path("docs/screenshots/demo.gif"))
    args = parser.parse_args()
    project = args.project.resolve()
    connection_path = project / "retrieval/connection.json"
    original_text = connection_path.read_text()
    original = json.loads(original_text)
    dataset = ["--connection", "retrieval/connection.json", "--dataset", "retrieval/dataset.jsonl"]
    out_dir = Path(tempfile.mkdtemp(prefix="vectraudit-demo-"))
    term = Terminal()
    try:
        run(project, "record", *dataset, "--out", str(out_dir / "baseline.json"), "--label", "main")
        term.output("# The baseline: main, measured on 300 labelled SciFact questions.", 1200)
        set_nprobe(project, original, 4)
        term.type(
            'sed -i \'s/"nprobe": 16/"nprobe": 4/\' retrieval/connection.json',
            "a pull request cuts nprobe from 16 to 4 to save latency",
        )
        term.type(
            "vectraudit record --connection retrieval/connection.json "
            "--dataset retrieval/dataset.jsonl --out candidate.json"
        )
        term.output(
            run(
                project,
                "record",
                *dataset,
                "--out",
                str(out_dir / "candidate.json"),
                "--label",
                "nprobe-4",
            ).rsplit("\nexit", 1)[0],
            1500,
        )
        term.clear()
        term.type(
            "vectraudit check baseline.json candidate.json "
            "--policy retrieval/policy.json --html report.html"
        )
        term.output(
            run(
                project,
                "check",
                str(out_dir / "baseline.json"),
                str(out_dir / "candidate.json"),
                "--policy",
                "retrieval/policy.json",
                "--html",
                str(out_dir / "report.html"),
            ),
            5000,
        )
        report = report_frame(out_dir / "report.html")
        if report is not None:
            term.frames.append(Frame([], 6000, report))
        term.clear()
        set_nprobe(project, original, 32)
        term.type(
            'sed -i \'s/"nprobe": 4/"nprobe": 32/\' retrieval/connection.json',
            "the fix: probe more lists instead",
        )
        run(
            project,
            "record",
            *dataset,
            "--out",
            str(out_dir / "fixed.json"),
            "--label",
            "nprobe-32",
        )
        term.type("vectraudit check baseline.json fixed.json --policy retrieval/policy.json")
        term.output(
            run(
                project,
                "check",
                str(out_dir / "baseline.json"),
                str(out_dir / "fixed.json"),
                "--policy",
                "retrieval/policy.json",
            ),
            4500,
        )
        term.output("# In CI, the same check runs on every pull request: red, then green.", 3500)
    finally:
        connection_path.write_text(original_text)
        shutil.rmtree(out_dir, ignore_errors=True)

    font = _font(15)
    images = [render(f, font) for f in term.frames]
    paletted = [im.convert("P", palette=Image.Palette.ADAPTIVE, colors=64) for im in images]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    paletted[0].save(
        args.out,
        save_all=True,
        append_images=paletted[1:],
        duration=[f.ms for f in term.frames],
        loop=0,
        optimize=True,
        disposal=1,
    )
    seconds = sum(f.ms for f in term.frames) / 1000
    size = args.out.stat().st_size / 1e6
    print(f"Wrote {args.out}: {len(images)} frames, {seconds:.0f} s, {size:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
