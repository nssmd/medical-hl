"""Check the compact schematic and poster for matching, score-free labels."""

from pathlib import Path
import re
import xml.etree.ElementTree as ET

root = Path(__file__).resolve().parent
labels = ["Waveform shape", "Signal changes", "Predicted class"]

tex = (root / "teaser.tex").read_text()
assert re.findall(r"\\lab\{[^}]+\}\{([^}]+)\}", tex) == labels
assert tex.count(r"\includegraphics[width=204pt]{heart.png}") == 1

svg = ET.parse(root / "teaser.svg")
words = [
    " ".join("".join(node.itertext()).split())
    for node in svg.findall(".//{*}text")
]
assert words == [
    "Does Time Series Classification",
    "Need Neural Networks?",
    *labels,
    "Zimo Wen · Yifei Shen",
]
assert [node.get("href") for node in svg.findall(".//{*}image")] == ["heart.png"]
print("Paper and poster share the same three labels and illustration.")
