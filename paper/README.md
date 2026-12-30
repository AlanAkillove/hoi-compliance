# Paper

**When Is Visual Verification Worth Its Cost? An Empirical Study of PPE Compliance Recognition**

- [`main.tex`](main.tex) — LaTeX source of the accompanying technical report / research preprint.
- [`references.bib`](references.bib) — Bibliography used by the paper.
- [`figures/`](figures/) — Vector PDF figures generated reproducibly from `results/*.json` and editorial illustrations via `python scripts/figures/generate_all.py` (no raw dataset photographs embedded).
- [`HOI-Compliance.pdf`](HOI-Compliance.pdf) — Compiled 12-page technical report PDF.

## Regenerating Figures

From the repository root (requires `matplotlib`, `numpy`, `Pillow`, and `rsvg-convert`):

```bash
python scripts/figures/generate_all.py
```

## Building the PDF

From `paper/`:

```bash
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

Or with `latexmk`:

```bash
latexmk -pdf main.tex
```

The manuscript is labeled as a technical report / research preprint and does not claim conference or journal publication. References cite only verifiable public works.
