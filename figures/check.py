"""Check the paper and poster depict the same offline loop and inference path."""

from pathlib import Path
import xml.etree.ElementTree as ET

root = Path(__file__).resolve().parent
labels = [
    "Offline", "Heuristic learning", "Inference", "No neural network",
    "LLM", "Write code", "Evaluate", "Revise", "Fit classifier", "Class",
]
tex = (root / "teaser.tex").read_text()
for label in labels:
    assert tex.count("{" + label + "}") == 1, label
assert tex.count("{heart.png}") == 1

svg = ET.parse(root / "teaser.svg")
words = [
    " ".join("".join(node.itertext()).split())
    for node in svg.findall(".//{*}text")
]
assert words == [
    "Does Time Series Classification", "Need Neural Networks?",
    "Offline | Heuristic learning", "Inference | No neural network",
    *labels[4:], "Zimo Wen · Yifei Shen",
]
assert [node.get("href") for node in svg.findall(".//{*}image")] == ["heart.png"]
print("Both illustrations show offline revision, classifier fitting and inference.")
