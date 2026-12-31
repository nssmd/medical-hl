# Editable figure sources

The initial SVG and TikZ compositions were produced by Metis Paper with Claude Opus 5.5 and refined for print. The [engraved heart](heart.png) is a conceptual illustration made with the built-in image_gen tool from [this prompt](illustration-prompt.txt). It does not depict a study participant.

Run pdfLaTeX on teaser.tex for the paper teaser and algorithm.tex for the technical diagram. The poster SVG references heart.png in this directory. Install Lato and Liberation Serif, then run the commands below to export the poster at 3840 by 2160 and as a print PDF. The renderer also writes a self-contained SVG with the image embedded.

~~~bash
npm install --no-save playwright
npx playwright install chromium
node render.mjs
~~~

The figures show the frozen study results. Regenerate the reported means with python verify.py at the repository root before updating labels.
