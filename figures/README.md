# Figures and teaser

The editor shows the two entry points of the classifier, fit(x, y) and predict(q, state). The orange arrow carries evaluation feedback to the language model. A language model writes and revises the program offline using scores from an evaluator. Once the code is fixed, each new training set fits its own classifier. Prediction runs without a neural network. The [heart](heart.png) is a schematic illustration created using the built-in image_gen tool with [this prompt](illustration-prompt.txt). Metis Paper with Claude Opus 5.5 generated the initial design. After layout editing, a second Metis pass revised the code window and fountain pen directly in TikZ. The renderer compiles that source unchanged.

Use Python 3.10 or newer. Run these commands in the figures directory with TeX Live, Lato, newtx, TikZ, Inconsolata and Poppler installed. Use a separate output directory to preserve the source tree.

~~~bash
mkdir -p output
cd output
python3 ../render.py
pdflatex -no-shell-escape ../algorithm.tex
pdflatex -no-shell-escape ../cases.tex
python3 ../check.py
~~~

- The opening diagram is in teaser.tex. The title slide in poster.tex embeds the diagram as a PDF. The renderer creates Figure-1.pdf and Figure-1.png for the paper and teaser.pdf and teaser.png for the slide.
- The self-contained slide is teaser-embedded.svg. The lighter teaser.svg references heart.png.
- The technical diagram is in algorithm.tex. The vote compares 12 singles and 66 pairs, each mixed at three weights, for 210 rules. Its weights and timing totals come from Weights.csv and audit.csv in the results directory.
- The five-task comparison is in cases.tex. Its accuracy changes use the unrounded values in single-check.csv. The control picks one program per task by training cross-validation. Run check.py to verify each row against the released data.
