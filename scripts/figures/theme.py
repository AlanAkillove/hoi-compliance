"""Shared Nature/Science editorial visual system (Style B+: Mineral & Porcelain).

Provides a unified, colorblind-safe, restrained editorial palette, matplotlib
rcParams configuration, SVG typographic/icon primitives, and crisp PDF + PNG
export helpers used across all paper and README figures.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results"
PAPER_FIG_DIR = REPO_ROOT / "paper" / "figures"
ASSETS_FIG_DIR = REPO_ROOT / "assets" / "figures"

# Luminous Nature Machine Intelligence / Editorial Scientific palette
PALETTE = {
    # Surfaces & neutral hierarchy
    "bg": "#FFFFFF",
    "surface": "#F8F9FB",
    "surface_warm": "#FAF9F6",
    "grid": "#E5E9F0",
    "border": "#D4DCE6",
    "spine": "#334155",
    "ink": "#1A2332",
    "muted": "#5A6678",
    "faint": "#8D99AE",

    # Harmonious 5-hue scientific series (colorblind-friendly, refined luminance)
    "blue": "#457B9D",          # Cerulean Slate (Primary / Overall / Direct)
    "blue_dark": "#2C5978",
    "blue_light": "#9EC1DC",
    "blue_tint": "#EDF4F8",

    "coral": "#E07A5F",         # Luminous Coral-Terracotta (Violation / Shift / Alert)
    "coral_dark": "#BC553A",
    "coral_light": "#F2B6A6",
    "coral_tint": "#FDF2EF",

    "jade": "#2A9D8F",          # Eucalyptus Jade (Proposed / Interval / Optimal)
    "jade_dark": "#1D756A",
    "jade_light": "#8ED1C8",
    "jade_tint": "#ECF8F6",

    "indigo": "#6C7AC9",        # Muted Periwinkle-Indigo (Secondary / Dual Probe / PViC)
    "indigo_dark": "#4B58A8",
    "indigo_light": "#B3BCEB",
    "indigo_tint": "#F1F3FC",

    "amber": "#E6A94C",         # Champagne Amber (Routing Gate / Selective)
    "amber_dark": "#B57B20",
    "amber_light": "#F4D39B",
    "amber_tint": "#FEF8EC",

    "pewter": "#8D99AE",        # Cool Pewter (Neutral / Pruned / Reference)
    "pewter_dark": "#647084",
    "pewter_tint": "#F2F4F7",
}

FONT_SANS = "Liberation Sans"
FONT_SVG = "'Inter', 'Liberation Sans', 'DejaVu Sans', sans-serif"


def apply_matplotlib_theme() -> None:
    """Apply unified Nature/Science restrained editorial typography and axes styling."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "axes.facecolor": PALETTE["bg"],
        "figure.facecolor": PALETTE["bg"],
        "axes.edgecolor": PALETTE["spine"],
        "axes.linewidth": 0.78,
        "axes.labelcolor": PALETTE["ink"],
        "axes.titlecolor": PALETTE["ink"],
        "xtick.color": PALETTE["ink"],
        "ytick.color": PALETTE["ink"],
        "xtick.major.width": 0.72,
        "ytick.major.width": 0.72,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "text.color": PALETTE["ink"],
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def style_axes(ax, grid_axis: str = "y") -> None:
    """Minimalist editorial spines and delicate grid."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.78)
    ax.spines["bottom"].set_linewidth(0.78)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.58,
                color=PALETTE["grid"], zorder=0)
    ax.set_axisbelow(True)


def save_matplotlib_figure(fig, name: str, dpi: int = 300) -> tuple[Path, Path]:
    """Save crisp vector PDF to paper/figures and 300 DPI PNG to assets/figures."""
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = PAPER_FIG_DIR / f"{name}.pdf"
    png_path = ASSETS_FIG_DIR / f"{name}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.08, facecolor=PALETTE["bg"])
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", pad_inches=0.08, facecolor=PALETTE["bg"])
    plt.close(fig)
    return pdf_path, png_path


def export_svg_figure(svg_content: str, name: str, png_zoom: float = 2.5,
                      save_pdf: bool = True) -> tuple[Path | None, Path]:
    """Render an SVG string via rsvg-convert to crisp vector PDF and Retina PNG."""
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_FIG_DIR.mkdir(parents=True, exist_ok=True)
    tmp_svg = ASSETS_FIG_DIR / f"._{name}.svg"
    tmp_svg.write_text(svg_content, encoding="utf-8")
    png_path = ASSETS_FIG_DIR / f"{name}.png"
    pdf_path = PAPER_FIG_DIR / f"{name}.pdf" if save_pdf else None
    try:
        subprocess.run(
            ["rsvg-convert", "-z", str(png_zoom), "-o", str(png_path), str(tmp_svg)],
            check=True,
        )
        if pdf_path is not None:
            subprocess.run(
                ["rsvg-convert", "-f", "pdf", "-o", str(pdf_path), str(tmp_svg)],
                check=True,
            )
    finally:
        if tmp_svg.exists():
            tmp_svg.unlink()
    return pdf_path, png_path


def sub(var: str, s: str) -> str:
    """Typographic SVG subscript."""
    return f'{var}<tspan font-size="74%" baseline-shift="sub">{s}</tspan>'


def sup(var: str, s: str) -> str:
    """Typographic SVG superscript."""
    return f'{var}<tspan font-size="74%" baseline-shift="super">{s}</tspan>'


def worker_vector(cx: float, cy: float, scale: float = 1.0,
                  has_helmet: bool = True, has_vest: bool = True,
                  head_box: str | None = None, torso_box: str | None = None,
                  person_box: bool = True, head_dashed: bool = False,
                  torso_dashed: bool = False) -> str:
    """Draw a refined flat-vector construction worker with accurate head/torso PPE and boxes.

    Coordinates are centered horizontally at ``cx`` with top of head around ``cy - 44*scale``.
    """
    p = PALETTE
    parts = [f'<g transform="translate({cx:.1f},{cy:.1f}) scale({scale:.3f})">']

    # Subtle ground shadow
    parts.append('<ellipse cx="0" cy="54" rx="22" ry="3.5" fill="#E5E9F0"/>')

    # Legs (clean slate trousers)
    parts.append(
        '<path d="M -11 22 L -13 51 C -13 53 -6 53 -5 51 L -2 26 L 2 26 L 5 51 '
        'C 6 53 13 53 13 51 L 11 22 Z" fill="#5D6D82"/>'
    )

    # Torso / Jacket base
    torso_fill = "#F0B95B" if has_vest else "#9AA7B8"
    torso_stroke = "#C48A2A" if has_vest else "#6E7C8F"
    parts.append(
        f'<path d="M -18 -14 C -18 -20 -11 -22 0 -22 C 11 -22 18 -20 18 -14 '
        f'L 21 16 C 21 21 16 24 12 24 L -12 24 C -16 24 -21 21 -21 16 Z" '
        f'fill="{torso_fill}" stroke="{torso_stroke}" stroke-width="1.2"/>'
    )
    # Sleeves (subtle neutral arms)
    parts.append(
        '<path d="M -18 -13 L -24 10 C -25 13 -20 15 -18 12 L -14 -4 Z" '
        'fill="#7A899D"/>'
    )
    parts.append(
        '<path d="M 18 -13 L 24 10 C 25 13 20 15 18 12 L 14 -4 Z" '
        'fill="#7A899D"/>'
    )

    # High-visibility vest reflective stripes & front zipper
    if has_vest:
        parts.append('<rect x="-15.5" y="1" width="31" height="4.2" rx="1.2" fill="#FFFDF5" opacity="0.92"/>')
        parts.append('<rect x="-15.5" y="11" width="31" height="4.2" rx="1.2" fill="#FFFDF5" opacity="0.92"/>')
        parts.append('<rect x="-9.5" y="-20" width="3.8" height="22" rx="1" fill="#FFFDF5" opacity="0.88"/>')
        parts.append('<rect x="5.7" y="-20" width="3.8" height="22" rx="1" fill="#FFFDF5" opacity="0.88"/>')
        parts.append('<line x1="0" y1="-21" x2="0" y2="23" stroke="#B57B20" stroke-width="0.9"/>')
    else:
        # Simple collar neckline for plain work shirt
        parts.append('<path d="M -6 -22 Q 0 -15 6 -22" fill="none" stroke="#5E6C7E" stroke-width="1.1"/>')

    # Neck & Head
    parts.append('<rect x="-4" y="-27" width="8" height="7" rx="2" fill="#EAC4A6"/>')
    parts.append('<circle cx="0" cy="-36" r="10.5" fill="#F0CEB3" stroke="#C59D7E" stroke-width="0.9"/>')

    if has_helmet:
        # Crisp safety hard hat dome + brim + center rib
        parts.append(
            '<path d="M -12.5 -38 C -12.5 -49 -6.5 -53 0 -53 C 6.5 -53 12.5 -49 12.5 -38 Z" '
            'fill="#E6A94C" stroke="#B57B20" stroke-width="1.1"/>'
        )
        parts.append('<path d="M -15 -38.5 L 15 -38.5 C 15 -35.5 -15 -35.5 -15 -38.5 Z" fill="#D59536" stroke="#B57B20" stroke-width="0.9"/>')
        parts.append('<path d="M -2.5 -52.5 L -2 -39 M 2.5 -52.5 L 2 -39" stroke="#F8DFA8" stroke-width="1.1"/>')
    else:
        # Uncovered head with subtle hair silhouette
        parts.append(
            '<path d="M -10.5 -37 C -10.5 -45.5 -5 -48.5 0 -48.5 C 6 -48.5 10.5 -45 10.5 -37 '
            'C 8 -41.5 4 -42.5 0 -42 C -4 -41.5 -8 -41 -10.5 -37 Z" fill="#465266"/>'
        )

    # Bounding boxes (Person, Head, Torso)
    if person_box:
        parts.append(
            f'<rect x="-29" y="-58" width="58" height="115" rx="3" fill="none" '
            f'stroke="{p["blue"]}" stroke-width="1.2" stroke-dasharray="4,2.5" opacity="0.85"/>'
        )
    if head_box:
        dash = ' stroke-dasharray="3.5,2.5"' if head_dashed else ""
        fill_op = "0.10" if head_dashed else "0.14"
        parts.append(
            f'<rect x="-17" y="-56" width="34" height="31" rx="2.5" fill="{head_box}" '
            f'fill-opacity="{fill_op}" stroke="{head_box}" stroke-width="1.7"{dash}/>'
        )
    if torso_box:
        dash = ' stroke-dasharray="3.5,2.5"' if torso_dashed else ""
        fill_op = "0.10" if torso_dashed else "0.14"
        parts.append(
            f'<rect x="-22" y="-23" width="44" height="49" rx="2.5" fill="{torso_box}" '
            f'fill-opacity="{fill_op}" stroke="{torso_box}" stroke-width="1.7"{dash}/>'
        )

    parts.append("</g>")
    return "\n".join(parts)
