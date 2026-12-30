# Paper

**When Is Visual Verification Worth Its Cost? An Empirical Study of PPE Compliance Recognition**

- `main.tex` — LaTeX source of the accompanying technical report / research preprint.
- `references.bib` — Bibliography used by the paper.
- `figures/` — Generated figures based on verified result summaries (no dataset images embedded).
- `HOI-Compliance.pdf` — Compiled PDF.

Build (from `paper/`):

```bash
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

Or with `latexmk` if installed:

```bash
latexmk -pdf main.tex
```

The paper is labeled as a technical report / research preprint and does not claim conference or
journal publication. References include only verifiable public works.
