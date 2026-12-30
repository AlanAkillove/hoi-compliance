#!/usr/bin/env python3
"""Reproducibly regenerate all publication-grade paper PDFs and README PNGs."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_charts import generate_all_data_charts  # noqa: E402
from svg_diagrams import generate_all_svg_diagrams  # noqa: E402


def main() -> None:
    print("Rendering HOI-Compliance Nature-editorial figures...")
    generate_all_svg_diagrams()
    generate_all_data_charts()
    print("Done. PDFs saved in paper/figures/, PNGs saved in assets/figures/.")


if __name__ == "__main__":
    main()
