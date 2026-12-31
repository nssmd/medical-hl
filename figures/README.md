# Editable figure sources

The opening figure shows how the ECG program combines waveform shape with the distribution of signal changes. The red trace on the right marks the predicted class. All curves and the histogram are schematic.

Metis Paper with Claude Opus 5.5 produced the initial TikZ layout. The final illustration uses waveform symbols for classes. The [engraved heart](heart.png) was generated using the built-in image_gen tool with [this prompt](illustration-prompt.txt).

Run pdfLaTeX on teaser.tex for the paper figure and algorithm.tex for the technical diagram. Figure 1 uses TikZ and Lato. Run `python check.py` in this directory to check the labels and asset references.

The poster SVG references heart.png in this directory. Install Lato and Liberation Serif, then run the commands below to export a 3840 by 2160 poster, a print PDF and a self-contained SVG.

~~~bash
npm install --no-save playwright
npx playwright install chromium
node render.mjs
~~~
