"""Build the paper schematic and title slide in an isolated directory."""

from pathlib import Path
import re
import shutil
import subprocess
import tempfile


def build(output):
    source = Path(__file__).resolve().parent
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        def run(*args):
            r = subprocess.run(args, cwd=base, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True)
            if r.returncode:
                raise RuntimeError(r.stdout[-1500:])
            return r.stdout
        for f in ["teaser.tex", "poster.tex", "heart.png"]:
            shutil.copyfile(source / f, base / f)
        for name in ["teaser", "poster"]:
            run("pdflatex", "-no-shell-escape", "-interaction=nonstopmode",
                "-halt-on-error", name + ".tex")
            log = (base / (name + ".log")).read_text(errors="ignore")
            if any(k in log for k in ["Overfull", "LaTeX Font Warning", "Missing character"]):
                raise ValueError([s for s in log.splitlines() if "Warning" in s or "Overfull" in s or "Missing character" in s])
            visible = run("pdftotext", "-raw", name + ".pdf", "-")
            if "%" in visible or any(ch.isdigit() for ch in visible):
                raise ValueError("Remove numeric results from the opening artwork")
            dims = ["-scale-to-x", "3840", "-scale-to-y", "2160"] if name == "poster" else ["-scale-to", "3840"]
            run("pdftoppm", *dims, "-singlefile", "-png",
                name + ".pdf", name)
            dest = "Figure-1" if name == "teaser" else "teaser"
            for ext in [".pdf", ".png"]:
                shutil.copyfile(base / (name + ext), output / (dest + ext))
        run("pdftocairo", "-svg", "poster.pdf", "poster.svg")
        svg = (base/"poster.svg").read_text()
        assert "data:image/png;base64," in svg
        (output/"teaser-embedded.svg").write_text(svg)
        relative, n = re.subn('data:image/png;base64,[^"]+', 'heart.png', svg)
        assert n == 1
        (output/"teaser.svg").write_text(relative)
        if output.resolve() != source:
            shutil.copyfile(source/"heart.png", output/"heart.png")


if __name__ == "__main__":
    build(Path.cwd())
