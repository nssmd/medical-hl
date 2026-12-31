# Editable figure sources

The teal arrow returns evaluation feedback to the language model during offline heuristic learning. The navy arrow follows the selected program through fitting to inference. The fitted classifier scores new signals without a neural network. The red trace on the right represents the selected class.

Metis Paper with Claude Opus 5.5 helped draw the code revision loop. The [heart](heart.png) is an original schematic illustration generated with the built-in image_gen tool using [this prompt](illustration-prompt.txt).

Run pdfLaTeX on teaser.tex for the paper figure and algorithm.tex for the technical diagram. Figure 1 uses TikZ and Lato. Run `python check.py` in this directory to check the labels and asset references.

The poster SVG references heart.png in this directory. Install Lato and Liberation Serif, then run the commands below to export a 3840 by 2160 poster, a print PDF and a self-contained SVG.

~~~bash
npm install --prefix . --no-save playwright
npx playwright install chromium
node render.mjs
~~~
