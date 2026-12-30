"""Generate bespoke Nature-editorial architectural diagrams composited with illustrations.

Designed at a compact 960 px logical canvas width with generous 12–16 px typography
(~6–8 pt printed size at full academic column width) and clean visual hierarchy,
keeping explanatory prose in figure captions rather than inside the diagrams.

Produces vector PDFs (paper/figures/) and high-DPI PNGs (assets/figures/):
  1. framework          — End-to-end HOI-Compliance visual-semantic architecture
  2. lsf_pipeline       — 5-fold cross-fitting, score-bound proof, and interval routing
  3. qualitative_cases  — 3×4 mechanism showcase with editorial worker portraits
  4. hero_banner        — Wide showcase banner for README.md / README.zh-CN.md
"""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from PIL import Image

from theme import (
    FONT_SVG as F,
    PALETTE as P,
    REPO_ROOT,
    RESULTS_DIR,
    export_svg_figure,
    sub,
)

ILLUST_DIR = REPO_ROOT / "assets" / "illustrations"


def _load_json(rel: str) -> dict:
    return json.loads((RESULTS_DIR / rel).read_text(encoding="utf-8"))


def _embed_crop_data_uri(filename: str, crop_box_norm: tuple[float, float, float, float],
                         out_size: tuple[int, int], quality: int = 94) -> str:
    """Crop an editorial illustration cleanly and return a base64 JPEG data URI."""
    im = Image.open(ILLUST_DIR / filename).convert("RGB")
    w, h = im.size
    x0, y0, x1, y1 = crop_box_norm
    cropped = im.crop((int(w * x0), int(h * y0), int(w * x1), int(h * y1)))
    cropped = cropped.resize(out_size, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    cropped.save(buf, format="JPEG", quality=quality, subsampling=0)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _map_box(box_norm: tuple[float, float, float, float],
             crop_norm: tuple[float, float, float, float],
             frame: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """Map full-image normalized box coords into SVG frame pixel coords (x, y, w, h)."""
    cx0, cy0, cx1, cy1 = crop_norm
    fx, fy, fw, fh = frame
    bx0, by0, bx1, by1 = box_norm
    nx0 = (bx0 - cx0) / (cx1 - cx0)
    ny0 = (by0 - cy0) / (cy1 - cy0)
    nx1 = (bx1 - cx0) / (cx1 - cx0)
    ny1 = (by1 - cy0) / (cy1 - cy0)
    return (fx + nx0 * fw, fy + ny0 * fh, (nx1 - nx0) * fw, (ny1 - ny0) * fh)


def _arrow_defs() -> str:
    specs = [
        ("arrInk", P["ink"]),
        ("arrBlue", P["blue"]),
        ("arrJade", P["jade"]),
        ("arrCoral", P["coral"]),
        ("arrAmber", P["amber_dark"]),
        ("arrPewter", P["pewter_dark"]),
        ("arrIndigo", P["indigo"]),
    ]
    out = []
    for mid, col in specs:
        out.append(
            f'<marker id="{mid}" viewBox="0 0 10 10" refX="8.2" refY="5" '
            f'markerWidth="6.0" markerHeight="6.0" orient="auto-start-reverse">'
            f'<path d="M 1 1.6 L 8.5 5 L 1 8.4 z" fill="{col}"/></marker>'
        )
    return "\n    ".join(out)


# ---------------------------------------------------------------------------
# Figure 1: End-to-End Architectural Overview (960 × 384 — clean 3-stage flow)
# ---------------------------------------------------------------------------
def build_framework() -> tuple[Path | None, Path]:
    W, H = 960, 384
    c_det = sub("c", "det")
    p_gt = sub("p", "gt")
    p_det = sub("p", "det")
    h_g = sub("h", "g")

    eff = _load_json("efficiency/selective_inference.json")
    iv_m = eff["methods"]["interval_selective_lsf"]
    full_m = eff["methods"]["full_lsf"]
    sel_m = eff["methods"]["selective_lsf"]
    crop_red = (1.0 - iv_m["clip_calls"]["call_fraction"]) * 100.0
    verify_pct = iv_m["clip_calls"]["call_fraction"] * 100.0
    bypass_pct = (1.0 - sel_m["clip_calls"]["call_fraction"]) * 100.0
    mean_red = eff["derived"]["latency_reduction_interval_vs_full_mean_pct"]
    p99_red = (1.0 - iv_m["p99_ms"] / full_m["p99_ms"]) * 100.0
    macro_f1 = iv_m["metrics"]["macro_f1"]

    scene_crop = (0.14, 0.16, 0.86, 0.90)
    scene_uri = _embed_crop_data_uri("framework_scene.jpg", scene_crop, (620, 480))
    head_crop_uri = _embed_crop_data_uri("case_uncovered_head.jpg", (0.37, 0.11, 0.63, 0.37), (160, 160))

    sf = (26.0, 56.0, 232.0, 178.0)
    p1_box = _map_box((0.328, 0.342, 0.468, 0.872), scene_crop, sf)
    p1_helm = _map_box((0.365, 0.346, 0.433, 0.440), scene_crop, sf)
    p1_vest = _map_box((0.352, 0.438, 0.436, 0.610), scene_crop, sf)

    p2_box = _map_box((0.558, 0.362, 0.690, 0.872), scene_crop, sf)
    p2_head = _map_box((0.588, 0.366, 0.648, 0.452), scene_crop, sf)
    p2_vest = _map_box((0.576, 0.444, 0.665, 0.615), scene_crop, sf)

    def rbox(box, stroke, dash="", fill="none", fop=0.0, sw=1.6):
        x, y, w, h = box
        d = f' stroke-dasharray="{dash}"' if dash else ""
        return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="2.5" '
                f'fill="{fill}" fill-opacity="{fop}" stroke="{stroke}" stroke-width="{sw}"{d}/>')

    # Compact 3x3 ViT patch grid icon
    vit_cells = []
    gx0, gy0, cs = 496, 266, 9.5
    for r in range(3):
        for c in range(3):
            col = P["jade"] if (r + c) % 3 == 0 else (P["jade_light"] if (r + c) % 2 == 0 else P["blue_light"])
            vit_cells.append(
                f'<rect x="{gx0 + c * (cs + 2.2):.1f}" y="{gy0 + r * (cs + 2.2):.1f}" '
                f'width="{cs}" height="{cs}" rx="1.8" fill="{col}" opacity="0.88"/>'
            )

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <defs>
    {_arrow_defs()}
    <clipPath id="clipScene"><rect x="{sf[0]}" y="{sf[1]}" width="{sf[2]}" height="{sf[3]}" rx="7"/></clipPath>
    <clipPath id="clipCrop"><rect x="330" y="262" width="54" height="54" rx="6"/></clipPath>
  </defs>

  <rect width="{W}" height="{H}" fill="{P['bg']}"/>

  <!-- ================= STAGE 1: DETECTION & PAIRING ================= -->
  <rect x="14" y="14" width="256" height="356" rx="10" fill="{P['surface']}" stroke="{P['border']}" stroke-width="1.1"/>
  <rect x="14" y="14" width="256" height="30" rx="10" fill="{P['blue']}"/>
  <rect x="14" y="34" width="256" height="10" fill="{P['blue']}"/>
  <text x="28" y="33.5" font-family="{F}" font-size="11.5" font-weight="700" fill="#FFFFFF" letter-spacing="0.4">1. DETECTION &amp; PAIRING</text>

  <!-- Scene vignette -->
  <rect x="{sf[0]-1}" y="{sf[1]-1}" width="{sf[2]+2}" height="{sf[3]+2}" rx="8" fill="#FFFFFF" stroke="{P['border']}" stroke-width="1.0"/>
  <image href="{scene_uri}" x="{sf[0]}" y="{sf[1]}" width="{sf[2]}" height="{sf[3]}" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipScene)"/>
  {rbox(p1_box, P['blue'], "4,2.5", sw=1.3)}
  {rbox(p1_helm, P['jade'], fill=P['jade'], fop=0.18, sw=1.8)}
  {rbox(p1_vest, P['jade'], fill=P['jade'], fop=0.10, sw=1.4)}
  {rbox(p2_box, P['blue'], "4,2.5", sw=1.3)}
  {rbox(p2_head, P['coral'], fill=P['coral'], fop=0.22, sw=1.8)}
  {rbox(p2_vest, P['jade'], fill=P['jade'], fop=0.10, sw=1.4)}

  <rect x="{p1_box[0]-2:.1f}" y="{p1_box[1]-17:.1f}" width="66" height="15" rx="3" fill="{P['jade']}"/>
  <text x="{p1_box[0]+31:.1f}" y="{p1_box[1]-6.5:.1f}" text-anchor="middle" font-family="{F}" font-size="9.2" font-weight="700" fill="#FFFFFF">P1 · helmet</text>

  <rect x="{p2_box[0]-12:.1f}" y="{p2_box[1]-17:.1f}" width="78" height="15" rx="3" fill="{P['coral']}"/>
  <text x="{p2_box[0]+27:.1f}" y="{p2_box[1]-6.5:.1f}" text-anchor="middle" font-family="{F}" font-size="9.2" font-weight="700" fill="#FFFFFF">P2 · no_helmet</text>

  <!-- YOLOv8n + Geometric Pairing Card -->
  <rect x="26" y="246" width="232" height="112" rx="8" fill="#FFFFFF" stroke="{P['blue']}" stroke-width="1.0"/>
  <text x="142" y="267" text-anchor="middle" font-family="{F}" font-size="13.0" font-weight="700" fill="{P['ink']}">YOLOv8n (5-Class)</text>
  <text x="142" y="284" text-anchor="middle" font-family="{F}" font-size="10.8" fill="{P['muted']}">Geometric Pairing → 4 Relations</text>

  <!-- Clean mini bipartite graph -->
  <circle cx="56" cy="308" r="11" fill="{P['blue_tint']}" stroke="{P['blue']}" stroke-width="1.3"/>
  <text x="56" y="312" text-anchor="middle" font-family="{F}" font-size="10.2" font-weight="700" fill="{P['blue_dark']}">P1</text>
  <circle cx="56" cy="338" r="11" fill="{P['blue_tint']}" stroke="{P['blue']}" stroke-width="1.3"/>
  <text x="56" y="342" text-anchor="middle" font-family="{F}" font-size="10.2" font-weight="700" fill="{P['blue_dark']}">P2</text>

  <path d="M 67 308 L 104 308" stroke="{P['jade']}" stroke-width="1.5" fill="none"/>
  <path d="M 67 338 L 104 338" stroke="{P['coral']}" stroke-width="1.5" fill="none"/>

  <rect x="106" y="297" width="136" height="21" rx="10.5" fill="{P['jade_tint']}" stroke="{P['jade']}" stroke-width="0.9"/>
  <text x="174" y="311" text-anchor="middle" font-family="{F}" font-size="10.2" font-weight="700" fill="{P['jade_dark']}">wear_helmet / vest</text>

  <rect x="106" y="327" width="136" height="21" rx="10.5" fill="{P['coral_tint']}" stroke="{P['coral']}" stroke-width="0.9"/>
  <text x="174" y="341" text-anchor="middle" font-family="{F}" font-size="10.2" font-weight="700" fill="{P['coral_dark']}">not_wear_helmet</text>

  <!-- Arrow 1 -> 2 -->
  <path d="M 270 192 L 296 192" stroke="{P['ink']}" stroke-width="1.8" fill="none" marker-end="url(#arrInk)"/>

  <!-- ================= STAGE 2: PRE-CLIP GATE & DUAL TRACKS ================= -->
  <rect x="302" y="14" width="468" height="356" rx="10" fill="{P['surface']}" stroke="{P['border']}" stroke-width="1.1"/>
  <rect x="302" y="14" width="468" height="30" rx="10" fill="{P['jade']}"/>
  <rect x="302" y="34" width="468" height="10" fill="{P['jade']}"/>
  <text x="316" y="33.5" font-family="{F}" font-size="11.5" font-weight="700" fill="#FFFFFF" letter-spacing="0.4">2. SELECTIVE INTERVAL VERIFICATION (POST-DETECTION)</text>

  <!-- Top Track: Direct Detector Bypass -->
  <rect x="316" y="56" width="440" height="62" rx="8" fill="{P['blue_tint']}" stroke="{P['blue']}" stroke-width="1.1"/>
  <text x="332" y="79" font-family="{F}" font-size="13.0" font-weight="700" fill="{P['blue_dark']}">Direct Bypass ({c_det} ≥ 0.60 · {bypass_pct:.1f}%)</text>
  <text x="332" y="102" font-family="{F}" font-size="11.2" fill="{P['ink']}">Skip CLIP encoding · Retain detector state &amp; confidence</text>

  <!-- Center Router: Confidence Interval Gate -->
  <rect x="316" y="138" width="440" height="72" rx="8" fill="#FFFFFF" stroke="{P['amber']}" stroke-width="1.3"/>
  <text x="332" y="159" font-family="{F}" font-size="12.2" font-weight="700" fill="{P['amber_dark']}">Pre-CLIP Confidence Gate</text>

  <rect x="330" y="169" width="96" height="28" rx="5" fill="{P['pewter_tint']}" stroke="{P['pewter']}" stroke-width="1.0" stroke-dasharray="3,2"/>
  <text x="378" y="187" text-anchor="middle" font-family="{F}" font-size="10.8" font-weight="700" fill="{P['pewter_dark']}">&lt;0.25 Prune</text>

  <rect x="434" y="169" width="150" height="28" rx="5" fill="{P['jade']}"/>
  <text x="509" y="187" text-anchor="middle" font-family="{F}" font-size="10.8" font-weight="700" fill="#FFFFFF">[0.25, 0.60) Verify</text>

  <rect x="592" y="169" width="150" height="28" rx="5" fill="{P['blue']}"/>
  <text x="667" y="187" text-anchor="middle" font-family="{F}" font-size="10.8" font-weight="700" fill="#FFFFFF">≥0.60 Bypass</text>

  <!-- Routing Arrows from Gate -->
  <path d="M 667 138 L 667 122" stroke="{P['blue']}" stroke-width="1.8" fill="none" marker-end="url(#arrBlue)"/>
  <path d="M 509 210 L 509 226" stroke="{P['jade']}" stroke-width="1.8" fill="none" marker-end="url(#arrJade)"/>

  <!-- Bottom Track: Selective CLIP + LSF -->
  <rect x="316" y="232" width="440" height="126" rx="8" fill="{P['jade_tint']}" stroke="{P['jade']}" stroke-width="1.2"/>
  <text x="332" y="250" font-family="{F}" font-size="12.2" font-weight="700" fill="{P['jade_dark']}">Visual Verification ([0.25, 0.60) · {verify_pct:.1f}%)</text>

  <!-- Crop preview -->
  <image href="{head_crop_uri}" x="330" y="262" width="54" height="54" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipCrop)"/>
  <rect x="330" y="262" width="54" height="54" rx="6" fill="none" stroke="{P['coral']}" stroke-width="1.5" stroke-dasharray="3,2"/>
  <text x="357" y="332" text-anchor="middle" font-family="{F}" font-size="10.5" font-weight="700" fill="{P['ink']}">Crop</text>
  <text x="357" y="346" text-anchor="middle" font-family="{F}" font-size="9.6" fill="{P['muted']}">+5% pad</text>

  <path d="M 387 289 L 404 289" stroke="{P['jade']}" stroke-width="1.6" fill="none" marker-end="url(#arrJade)"/>

  <!-- Frozen CLIP -->
  <rect x="410" y="258" width="132" height="84" rx="7" fill="#FFFFFF" stroke="{P['jade']}" stroke-width="1.0"/>
  <text x="454" y="280" text-anchor="middle" font-family="{F}" font-size="12.2" font-weight="700" fill="{P['ink']}">CLIP</text>
  <text x="454" y="297" text-anchor="middle" font-family="{F}" font-size="10.5" font-weight="600" fill="{P['jade_dark']}">ViT-B/32</text>
  {''.join(vit_cells)}
  <text x="476" y="329" text-anchor="middle" font-family="{F}" font-size="10.4" fill="{P['muted']}">Dual probes ({p_gt}, {p_det})</text>

  <path d="M 544 298 L 560 298" stroke="{P['jade']}" stroke-width="1.6" fill="none" marker-end="url(#arrJade)"/>

  <!-- Learned State Fusion -->
  <rect x="566" y="258" width="176" height="84" rx="7" fill="#FFFFFF" stroke="{P['coral']}" stroke-width="1.1"/>
  <text x="654" y="280" text-anchor="middle" font-family="{F}" font-size="12.5" font-weight="700" fill="{P['ink']}">13-d LSF Fusion</text>
  <text x="654" y="299" text-anchor="middle" font-family="{F}" font-size="10.5" fill="{P['muted']}">5-fold OOF cross-fit</text>
  <rect x="578" y="309" width="152" height="24" rx="5" fill="{P['coral_tint']}" stroke="{P['coral']}" stroke-width="0.8"/>
  <text x="654" y="325" text-anchor="middle" font-family="{F}" font-size="10.8" font-weight="700" fill="{P['coral_dark']}">s = {c_det}·max({h_g}, 1−{h_g})</text>

  <!-- Arrows Stage 2 -> Stage 3 -->
  <path d="M 756 87 L 784 87 L 784 166 L 794 166" stroke="{P['blue']}" stroke-width="1.8" fill="none" marker-end="url(#arrBlue)"/>
  <path d="M 756 296 L 784 296 L 784 224 L 794 224" stroke="{P['jade']}" stroke-width="1.8" fill="none" marker-end="url(#arrJade)"/>

  <!-- ================= STAGE 3: COMPLIANCE OUTPUT ================= -->
  <rect x="800" y="14" width="146" height="356" rx="10" fill="{P['surface']}" stroke="{P['border']}" stroke-width="1.1"/>
  <rect x="800" y="14" width="146" height="30" rx="10" fill="{P['ink']}"/>
  <rect x="800" y="34" width="146" height="10" fill="{P['ink']}"/>
  <text x="873" y="33.5" text-anchor="middle" font-family="{F}" font-size="11.5" font-weight="700" fill="#FFFFFF" letter-spacing="0.4">3. OUTPUT</text>

  <rect x="812" y="64" width="122" height="76" rx="8" fill="#FFFFFF" stroke="{P['border']}" stroke-width="1.0"/>
  <text x="873" y="92" text-anchor="middle" font-family="{F}" font-size="12.5" font-weight="700" fill="{P['ink']}">4 Relations</text>
  <text x="873" y="112" text-anchor="middle" font-family="{F}" font-size="10.8" fill="{P['muted']}">IoU ≥ 0.5</text>
  <text x="873" y="128" text-anchor="middle" font-family="{F}" font-size="10.8" fill="{P['muted']}">δ = 0.25</text>

  <!-- 3 Clean Result KPI Cards (relative to Full LSF) -->
  <rect x="812" y="156" width="122" height="58" rx="8" fill="{P['jade_tint']}" stroke="{P['jade']}" stroke-width="1.0"/>
  <text x="873" y="179" text-anchor="middle" font-family="{F}" font-size="9.6" font-weight="700" fill="{P['muted']}">ENCODED CROPS</text>
  <text x="873" y="202" text-anchor="middle" font-family="{F}" font-size="17.0" font-weight="700" fill="{P['jade_dark']}">−{crop_red:.1f}%</text>

  <rect x="812" y="226" width="122" height="58" rx="8" fill="{P['blue_tint']}" stroke="{P['blue']}" stroke-width="1.0"/>
  <text x="873" y="249" text-anchor="middle" font-family="{F}" font-size="9.2" font-weight="700" fill="{P['muted']}">VS. FULL (MEAN/P99)</text>
  <text x="873" y="272" text-anchor="middle" font-family="{F}" font-size="14.5" font-weight="700" fill="{P['blue_dark']}">−{mean_red:.0f}% / −{p99_red:.0f}%</text>

  <rect x="812" y="296" width="122" height="58" rx="8" fill="#FFFFFF" stroke="{P['ink']}" stroke-width="1.1"/>
  <text x="873" y="319" text-anchor="middle" font-family="{F}" font-size="10.2" font-weight="700" fill="{P['muted']}">MACRO F1</text>
  <text x="873" y="342" text-anchor="middle" font-family="{F}" font-size="17.0" font-weight="700" fill="{P['ink']}">{macro_f1:.4f}</text>
</svg>'''
    return export_svg_figure(svg, "framework", png_zoom=2.6, save_pdf=True)


# ---------------------------------------------------------------------------
# Figure 4: Cross-Fitted LSF & Score-Bound Proof (960 × 416 — uncluttered!)
# ---------------------------------------------------------------------------
def build_lsf_pipeline() -> tuple[Path | None, Path]:
    W, H = 960, 416
    c_det = sub("c", "det")
    p_gt = sub("p", "gt")
    p_det = sub("p", "det")
    h_g = sub("h", "g")

    head_crop_uri = _embed_crop_data_uri("case_uncovered_head.jpg", (0.37, 0.11, 0.63, 0.37), (150, 150))

    # 5x5 Cross-Fitting Fold Matrix
    fold_cells = []
    mx0, my0, mw, mh, gap = 362, 46, 32, 11.5, 3.0
    for r in range(5):
        fold_cells.append(
            f'<text x="{mx0 - 8}" y="{my0 + r * (mh + gap) + 9.5:.1f}" text-anchor="end" '
            f'font-family="{F}" font-size="9.8" font-weight="600" fill="{P["muted"]}">F{r+1}</text>'
        )
        for c in range(5):
            x = mx0 + c * (mw + gap)
            y = my0 + r * (mh + gap)
            if r == c:
                fold_cells.append(
                    f'<rect x="{x:.1f}" y="{y:.1f}" width="{mw}" height="{mh}" rx="2.5" '
                    f'fill="{P["coral"]}" stroke="{P["coral_dark"]}" stroke-width="0.7"/>'
                    f'<text x="{x + mw/2:.1f}" y="{y + 8.8:.1f}" text-anchor="middle" '
                    f'font-family="{F}" font-size="7.8" font-weight="700" fill="#FFFFFF">OOF</text>'
                )
            else:
                fold_cells.append(
                    f'<rect x="{x:.1f}" y="{y:.1f}" width="{mw}" height="{mh}" rx="2.5" '
                    f'fill="{P["blue_light"]}" stroke="{P["blue"]}" stroke-width="0.55" opacity="0.88"/>'
                )

    # 13-d feature strip (2 det, 4 probe, 7 geom)
    feat_tiles = []
    fx0, fy0, fw, fh, fg = 656, 208, 17.5, 20, 3.0
    for i in range(13):
        col = P["blue"] if i < 2 else (P["jade"] if i < 6 else P["indigo"])
        feat_tiles.append(
            f'<rect x="{fx0 + i * (fw + fg):.1f}" y="{fy0}" width="{fw}" height="{fh}" '
            f'rx="3" fill="{col}" opacity="0.88"/>'
        )

    # 2D Mathematical Proof Plot: 0.5 c_det <= s <= c_det
    ox, oy, pw, ph = 54, 366, 176, 102
    def px(v: float) -> float: return ox + v * pw
    def py(v: float) -> float: return oy - v * ph

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <defs>
    {_arrow_defs()}
    <clipPath id="clipLSF"><rect x="330" y="190" width="52" height="52" rx="6"/></clipPath>
    <pattern id="diagHatch" width="6" height="6" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse">
      <line x1="0" y1="0" x2="0" y2="6" stroke="{P['pewter']}" stroke-width="1.0" opacity="0.45"/>
    </pattern>
  </defs>

  <rect width="{W}" height="{H}" fill="{P['bg']}"/>

  <!-- ================= TOP: 5-FOLD CROSS-FITTING ================= -->
  <rect x="316" y="14" width="630" height="114" rx="10" fill="{P['surface']}" stroke="{P['border']}" stroke-width="1.1" stroke-dasharray="5,3"/>
  <text x="334" y="34" font-family="{F}" font-size="11.5" font-weight="700" fill="{P['blue_dark']}" letter-spacing="0.3">OFFLINE TRAINING · 5-FOLD DUPLICATE-GROUPED CROSS-FITTING</text>
  {''.join(fold_cells)}
  <path d="M 548 80 L 578 80" stroke="{P['coral']}" stroke-width="1.7" fill="none" marker-end="url(#arrCoral)"/>

  <rect x="586" y="46" width="342" height="70" rx="8" fill="#FFFFFF" stroke="{P['border']}" stroke-width="0.9"/>
  <text x="602" y="68" font-family="{F}" font-size="11.8" font-weight="700" fill="{P['ink']}">Out-of-Fold Probe Calibration</text>
  <text x="602" y="88" font-family="{F}" font-size="11.0" fill="{P['muted']}">Probe OOF acc: <tspan font-weight="700" fill="{P['jade_dark']}">96.7%</tspan> (GT) · <tspan font-weight="700" fill="{P['jade_dark']}">97.1%</tspan> (Det)</text>
  <text x="602" y="106" font-family="{F}" font-size="11.0" fill="{P['muted']}">Test Macro F1: 0.7318 (naive) → <tspan font-weight="700" fill="{P['coral_dark']}">0.7390</tspan></text>

  <!-- Feed trained probes & fusion down into Verify Lane -->
  <path d="M 488 128 L 488 148" stroke="{P['jade']}" stroke-width="1.6" stroke-dasharray="3.5,2.5" fill="none" marker-end="url(#arrJade)"/>
  <path d="M 780 128 L 780 148" stroke="{P['coral']}" stroke-width="1.6" stroke-dasharray="3.5,2.5" fill="none" marker-end="url(#arrCoral)"/>

  <!-- ================= LEFT TOP: PRE-CLIP ROUTER ================= -->
  <rect x="14" y="14" width="276" height="186" rx="10" fill="#FFFFFF" stroke="{P['amber']}" stroke-width="1.3"/>
  <rect x="14" y="14" width="276" height="30" rx="10" fill="{P['amber']}"/>
  <rect x="14" y="34" width="276" height="10" fill="{P['amber']}"/>
  <text x="28" y="33.5" font-family="{F}" font-size="11.5" font-weight="700" fill="#FFFFFF" letter-spacing="0.3">PRE-CLIP GATE (474 TEST)</text>

  <text x="28" y="68" font-family="{F}" font-size="12.0" font-weight="700" fill="{P['ink']}">Detector Confidence Partition</text>

  <!-- Empirical 3-zone partition bar (total 248 px) -->
  <rect x="28" y="82" width="44" height="34" rx="5" fill="{P['pewter_tint']}" stroke="{P['pewter']}" stroke-width="1.1" stroke-dasharray="3,2"/>
  <text x="50" y="103" text-anchor="middle" font-family="{F}" font-size="10.2" font-weight="700" fill="{P['pewter_dark']}">15%</text>

  <rect x="76" y="82" width="76" height="34" rx="5" fill="{P['jade']}"/>
  <text x="114" y="103" text-anchor="middle" font-family="{F}" font-size="10.8" font-weight="700" fill="#FFFFFF">27.2%</text>

  <rect x="156" y="82" width="120" height="34" rx="5" fill="{P['blue']}"/>
  <text x="216" y="103" text-anchor="middle" font-family="{F}" font-size="10.8" font-weight="700" fill="#FFFFFF">57.4% Skip</text>

  <text x="28" y="133" font-family="{F}" font-size="10.2" fill="{P['muted']}">0</text>
  <text x="74" y="133" text-anchor="middle" font-family="{F}" font-size="10.5" font-weight="700" fill="{P['coral_dark']}">δ=0.25</text>
  <text x="154" y="133" text-anchor="middle" font-family="{F}" font-size="10.5" font-weight="700" fill="{P['blue_dark']}">τ=0.60</text>
  <text x="276" y="133" text-anchor="end" font-family="{F}" font-size="10.2" fill="{P['muted']}">1.0</text>

  <text x="28" y="160" font-family="{F}" font-size="10.8" fill="{P['muted']}">• &lt;0.25: Prune (73, 0 crops)</text>
  <text x="28" y="180" font-family="{F}" font-size="10.8" fill="{P['muted']}">• [0.25, 0.60): Verify (129)</text>

  <!-- ================= LEFT BOTTOM: SCORE-BOUND PROOF ================= -->
  <path d="M 52 200 L 52 220" stroke="{P['pewter_dark']}" stroke-width="1.6" stroke-dasharray="4,3" fill="none" marker-end="url(#arrPewter)"/>

  <rect x="14" y="226" width="276" height="176" rx="10" fill="#FFFFFF" stroke="{P['pewter']}" stroke-width="1.1"/>
  <text x="28" y="248" font-family="{F}" font-size="11.8" font-weight="700" fill="{P['ink']}">Lower-Bound Pruning ({c_det} &lt; δ)</text>

  <!-- Feasible Wedge Plot -->
  <rect x="{px(0):.1f}" y="{py(1.0):.1f}" width="{px(0.25)-px(0):.1f}" height="{py(0)-py(1.0):.1f}" fill="{P['pewter_tint']}"/>
  <rect x="{px(0):.1f}" y="{py(1.0):.1f}" width="{px(0.25)-px(0):.1f}" height="{py(0)-py(1.0):.1f}" fill="url(#diagHatch)"/>
  <polygon points="{px(0):.1f},{py(0):.1f} {px(1):.1f},{py(1):.1f} {px(1):.1f},{py(0.5):.1f}" fill="{P['jade']}" fill-opacity="0.24"/>
  <line x1="{px(0):.1f}" y1="{py(0):.1f}" x2="{px(1):.1f}" y2="{py(1):.1f}" stroke="{P['jade_dark']}" stroke-width="1.8"/>
  <line x1="{px(0):.1f}" y1="{py(0):.1f}" x2="{px(1):.1f}" y2="{py(0.5):.1f}" stroke="{P['jade']}" stroke-width="1.3" stroke-dasharray="3,2"/>
  <line x1="{px(0):.1f}" y1="{py(0.25):.1f}" x2="{px(1):.1f}" y2="{py(0.25):.1f}" stroke="{P['coral']}" stroke-width="1.5" stroke-dasharray="4,2.5"/>
  <line x1="{px(0.25):.1f}" y1="{py(0):.1f}" x2="{px(0.25):.1f}" y2="{py(1.0):.1f}" stroke="{P['pewter_dark']}" stroke-width="1.0" stroke-dasharray="2.5,2.5"/>
  <circle cx="{px(0.25):.1f}" cy="{py(0.25):.1f}" r="3.8" fill="{P['coral']}" stroke="#FFFFFF" stroke-width="1.0"/>

  <!-- Plot axes & large labels -->
  <line x1="{ox}" y1="{oy}" x2="{px(1.04):.1f}" y2="{oy}" stroke="{P['spine']}" stroke-width="1.1"/>
  <line x1="{ox}" y1="{oy}" x2="{ox}" y2="{py(1.05):.1f}" stroke="{P['spine']}" stroke-width="1.1"/>
  <text x="{px(0.55):.1f}" y="{oy+28:.1f}" text-anchor="middle" font-family="{F}" font-size="10.5" font-weight="600" fill="{P['ink']}">Detector conf. {c_det}</text>
  <text x="{ox-26:.1f}" y="{py(0.52):.1f}" text-anchor="middle" font-family="{F}" font-size="10.5" font-weight="600" fill="{P['ink']}" transform="rotate(-90 {ox-26:.1f} {py(0.52):.1f})">Fused s</text>
  <text x="{px(0.25):.1f}" y="{oy+14:.1f}" text-anchor="middle" font-family="{F}" font-size="9.5" font-weight="700" fill="{P['coral_dark']}">0.25</text>
  <text x="{px(1.0):.1f}" y="{oy+14:.1f}" text-anchor="middle" font-family="{F}" font-size="9.5" fill="{P['muted']}">1.0</text>
  <text x="{ox-6:.1f}" y="{py(0.25)+3.5:.1f}" text-anchor="end" font-family="{F}" font-size="10.0" font-weight="700" fill="{P['coral_dark']}">δ</text>
  <text x="{ox-6:.1f}" y="{py(1.0)+4:.1f}" text-anchor="end" font-family="{F}" font-size="9.5" fill="{P['muted']}">1</text>
  <text x="{px(0.48):.1f}" y="{py(0.84):.1f}" font-family="{F}" font-size="9.8" font-weight="700" fill="{P['jade_dark']}">s ≤ {c_det}</text>
  <text x="{px(0.68):.1f}" y="{py(0.49):.1f}" font-family="{F}" font-size="9.0" font-weight="600" fill="{P['jade_dark']}">0.5{c_det}</text>

  <!-- Concise badge on right edge of plot -->
  <text x="255" y="300" font-family="{F}" font-size="10.0" font-weight="700" fill="{P['coral_dark']}" text-anchor="middle">0 TP</text>
  <text x="255" y="315" font-family="{F}" font-size="10.0" font-weight="700" fill="{P['coral_dark']}" text-anchor="middle">loss</text>

  <!-- ================= MIDDLE RIGHT: VERIFY PATH ================= -->
  <path d="M 290 170 L 310 170" stroke="{P['jade']}" stroke-width="2.0" fill="none" marker-end="url(#arrJade)"/>

  <rect x="316" y="152" width="630" height="140" rx="10" fill="{P['jade_tint']}" stroke="{P['jade']}" stroke-width="1.2"/>
  <text x="334" y="173" font-family="{F}" font-size="11.4" font-weight="700" fill="{P['jade_dark']}" letter-spacing="0.3">VERIFY PATH · [0.25, 0.60)  (129 / 474 · −72.8% ENCODED CROPS)</text>

  <!-- Crop -->
  <image href="{head_crop_uri}" x="330" y="190" width="52" height="52" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipLSF)"/>
  <rect x="330" y="190" width="52" height="52" rx="6" fill="none" stroke="{P['coral']}" stroke-width="1.4" stroke-dasharray="3,2"/>
  <text x="356" y="260" text-anchor="middle" font-family="{F}" font-size="10.5" font-weight="700" fill="{P['ink']}">Crop</text>
  <text x="356" y="274" text-anchor="middle" font-family="{F}" font-size="9.5" fill="{P['muted']}">+5% pad</text>

  <path d="M 386 222 L 406 222" stroke="{P['jade']}" stroke-width="1.7" fill="none" marker-end="url(#arrJade)"/>

  <!-- CLIP + Dual Probes -->
  <rect x="412" y="182" width="192" height="96" rx="8" fill="#FFFFFF" stroke="{P['jade']}" stroke-width="1.0"/>
  <text x="508" y="204" text-anchor="middle" font-family="{F}" font-size="12.5" font-weight="700" fill="{P['ink']}">CLIP ViT-B/32</text>
  <text x="508" y="222" text-anchor="middle" font-family="{F}" font-size="10.5" fill="{P['muted']}">512-d frozen embedding</text>
  <rect x="424" y="234" width="76" height="24" rx="5" fill="{P['jade_tint']}" stroke="{P['jade']}" stroke-width="0.8"/>
  <text x="462" y="250" text-anchor="middle" font-family="{F}" font-size="10.5" font-weight="700" fill="{P['jade_dark']}">GT ({p_gt})</text>
  <rect x="514" y="234" width="78" height="24" rx="5" fill="{P['indigo_tint']}" stroke="{P['indigo']}" stroke-width="0.8"/>
  <text x="553" y="250" text-anchor="middle" font-family="{F}" font-size="10.5" font-weight="700" fill="{P['indigo_dark']}">Det ({p_det})</text>

  <path d="M 606 230 L 630 230" stroke="{P['jade']}" stroke-width="1.7" fill="none" marker-end="url(#arrJade)"/>

  <!-- 13-d Vector + Logistic Fusion -->
  <rect x="636" y="182" width="296" height="96" rx="8" fill="#FFFFFF" stroke="{P['coral']}" stroke-width="1.1"/>
  <text x="784" y="200" text-anchor="middle" font-family="{F}" font-size="11.4" font-weight="700" fill="{P['ink']}">13-d Feature Vector ϕ → Logistic {h_g}(ϕ)</text>
  {''.join(feat_tiles)}
  <text x="676" y="242" text-anchor="middle" font-family="{F}" font-size="9.5" font-weight="700" fill="{P['blue_dark']}">2 det</text>
  <text x="738" y="242" text-anchor="middle" font-family="{F}" font-size="9.5" font-weight="700" fill="{P['jade_dark']}">4 probes</text>
  <text x="854" y="242" text-anchor="middle" font-family="{F}" font-size="9.5" font-weight="700" fill="{P['indigo_dark']}">7 geometry (z₁…z₇)</text>
  <text x="784" y="267" text-anchor="middle" font-family="{F}" font-size="11.4" font-weight="700" fill="{P['coral_dark']}">s = {c_det} · max({h_g}, 1−{h_g})</text>

  <!-- ================= BOTTOM RIGHT: BYPASS + FINAL OUTPUT ================= -->
  <path d="M 290 192 L 302 192 L 302 356 L 310 356" stroke="{P['blue']}" stroke-width="2.0" fill="none" marker-end="url(#arrBlue)"/>

  <rect x="316" y="312" width="386" height="90" rx="10" fill="{P['blue_tint']}" stroke="{P['blue']}" stroke-width="1.2"/>
  <text x="334" y="340" font-family="{F}" font-size="12.5" font-weight="700" fill="{P['blue_dark']}">Empirical Bypass ({c_det} ≥ 0.60 · 57.4%)</text>
  <text x="334" y="365" font-family="{F}" font-size="11.5" fill="{P['ink']}">Skip cropping &amp; CLIP — retain detector output</text>
  <text x="334" y="387" font-family="{F}" font-size="10.8" fill="{P['muted']}">272 / 474 candidates · Zero verification latency</text>

  <!-- Merge into Output -->
  <path d="M 702 356 L 728 356" stroke="{P['blue']}" stroke-width="1.8" fill="none" marker-end="url(#arrBlue)"/>
  <path d="M 840 292 L 840 306" stroke="{P['jade']}" stroke-width="1.8" fill="none" marker-end="url(#arrJade)"/>

  <rect x="734" y="312" width="212" height="90" rx="10" fill="{P['ink']}"/>
  <text x="840" y="338" text-anchor="middle" font-family="{F}" font-size="11.5" font-weight="700" fill="{P['jade_light']}" letter-spacing="0.4">INTERVAL OUTPUT</text>
  <text x="840" y="364" text-anchor="middle" font-family="{F}" font-size="15.0" font-weight="700" fill="#FFFFFF">Macro F1 = 0.7390</text>
  <text x="840" y="387" text-anchor="middle" font-family="{F}" font-size="10.6" fill="#D4DCE6">21.0 ms · −41.8% vs. Full</text>
</svg>'''
    return export_svg_figure(svg, "lsf_pipeline", png_zoom=2.6, save_pdf=True)


# ---------------------------------------------------------------------------
# Figure 7: Qualitative Mechanism Showcase (960 × 588 — large portraits & text!)
# ---------------------------------------------------------------------------
def build_qualitative_cases() -> tuple[Path | None, Path]:
    W, H = 960, 588

    crop_a = (0.14, 0.08, 0.86, 0.88)
    crop_b = (0.14, 0.08, 0.86, 0.94)
    crop_c = (0.14, 0.12, 0.86, 0.92)
    uri_a = _embed_crop_data_uri("case_uncovered_head.jpg", crop_a, (340, 340))
    uri_b = _embed_crop_data_uri("case_angled_vest.jpg", crop_b, (340, 340))
    uri_c = _embed_crop_data_uri("case_occluded_head.jpg", crop_c, (340, 340))

    col_x = [196, 386, 576, 766]
    col_w = 180
    col_headers = [
        ("Detector Only", P["blue"]),
        ("Full LSF", P["indigo"]),
        ("Interval LSF", P["jade"]),
        ("Ground Truth", P["ink"]),
    ]

    row_y = [54, 232, 410]
    row_h = 166

    rows_meta = [
        {
            "tag": "CASE A",
            "title": "State Correction",
            "band": "0.25 ≤ c &lt; 0.60",
            "sub": "Verified by CLIP",
            "band_col": P["jade_dark"],
            "band_bg": P["jade_tint"],
            "uri": uri_a,
            "crop": crop_a,
            "person": (0.25, 0.13, 0.72, 0.87),
            "target": (0.41, 0.14, 0.59, 0.36),
            "cells": [
                {"box_col": P["coral"], "dash": "", "lbl": "wear_helmet (0.42)", "badge": "✗ Wrong state", "bcol": P["coral_dark"], "bbg": P["coral_tint"], "show_target": True},
                {"box_col": P["jade"],  "dash": "", "lbl": "not_wear_helmet",   "badge": "✓ Corrected", "bcol": P["jade_dark"], "bbg": P["jade_tint"], "show_target": True},
                {"box_col": P["jade"],  "dash": "", "lbl": "not_wear_helmet",   "badge": "✓ Fixed", "bcol": P["jade_dark"], "bbg": P["jade_tint"], "show_target": True},
                {"box_col": P["ink"],   "dash": "", "lbl": "not_wear_helmet",   "badge": "Violation", "bcol": P["ink"], "bbg": P["pewter_tint"], "show_target": True},
            ],
        },
        {
            "tag": "CASE B",
            "title": "Confident Bypass",
            "band": "c ≥ 0.60",
            "sub": "Avoids over-correction",
            "band_col": P["blue_dark"],
            "band_bg": P["blue_tint"],
            "uri": uri_b,
            "crop": crop_b,
            "person": (0.23, 0.13, 0.79, 0.91),
            "target": (0.30, 0.42, 0.66, 0.90),
            "cells": [
                {"box_col": P["jade"],  "dash": "", "lbl": "wear_vest (0.74)",  "badge": "✓ Correct", "bcol": P["jade_dark"], "bbg": P["jade_tint"], "show_target": True},
                {"box_col": P["coral"], "dash": "", "lbl": "not_wear_vest",     "badge": "✗ Over-corrected", "bcol": P["coral_dark"], "bbg": P["coral_tint"], "show_target": True},
                {"box_col": P["jade"],  "dash": "", "lbl": "wear_vest (0.74)",  "badge": "✓ Bypass kept", "bcol": P["jade_dark"], "bbg": P["jade_tint"], "show_target": True},
                {"box_col": P["ink"],   "dash": "", "lbl": "wear_vest",         "badge": "Compliant", "bcol": P["ink"], "bbg": P["pewter_tint"], "show_target": True},
            ],
        },
        {
            "tag": "CASE C",
            "title": "Recall Ceiling",
            "band": "Missed box",
            "sub": "Occluded target",
            "band_col": P["coral_dark"],
            "band_bg": P["coral_tint"],
            "uri": uri_c,
            "crop": crop_c,
            "person": (0.28, 0.18, 0.69, 0.91),
            "target": (0.42, 0.19, 0.58, 0.39),
            "cells": [
                {"box_col": P["pewter"], "dash": "", "lbl": "No head box",       "badge": "∅ Missed", "bcol": P["pewter_dark"], "bbg": P["pewter_tint"], "show_target": False},
                {"box_col": P["pewter"], "dash": "", "lbl": "No candidate",      "badge": "∅ Unrecoverable", "bcol": P["pewter_dark"], "bbg": P["pewter_tint"], "show_target": False},
                {"box_col": P["pewter"], "dash": "", "lbl": "No candidate",      "badge": "∅ Unrecoverable", "bcol": P["pewter_dark"], "bbg": P["pewter_tint"], "show_target": False},
                {"box_col": P["coral"],  "dash": "4,2.5", "lbl": "not_wear_helmet", "badge": "Occluded GT", "bcol": P["coral_dark"], "bbg": P["coral_tint"], "show_target": True},
            ],
        },
    ]

    clips = []
    panels_svg = [
        f'<rect x="14" y="12" width="170" height="32" rx="7" fill="{P["amber_tint"]}" stroke="{P["amber"]}" stroke-width="0.9"/>'
        f'<text x="99" y="32.5" text-anchor="middle" font-family="{F}" font-size="11.0" font-weight="700" fill="{P["amber_dark"]}">Illustrative Examples</text>'
    ]

    for cx, (hdr, col) in zip(col_x, col_headers):
        panels_svg.append(
            f'<rect x="{cx}" y="12" width="{col_w}" height="32" rx="7" fill="{col}"/>'
            f'<text x="{cx + col_w/2}" y="32.5" text-anchor="middle" font-family="{F}" '
            f'font-size="12.8" font-weight="700" fill="#FFFFFF">{hdr}</text>'
        )

    for r_idx, (ry, rm) in enumerate(zip(row_y, rows_meta)):
        # Compact high-contrast left label card
        panels_svg.append(
            f'<rect x="14" y="{ry}" width="170" height="{row_h}" rx="9" fill="{P["surface"]}" '
            f'stroke="{P["border"]}" stroke-width="1.0"/>'
            f'<rect x="26" y="{ry+16}" width="64" height="21" rx="10.5" fill="{rm["band_col"]}"/>'
            f'<text x="58" y="{ry+30}" text-anchor="middle" font-family="{F}" font-size="10.2" '
            f'font-weight="700" fill="#FFFFFF">{rm["tag"]}</text>'
            f'<text x="26" y="{ry+66}" font-family="{F}" font-size="14.5" font-weight="700" fill="{P["ink"]}">{rm["title"]}</text>'
            f'<rect x="26" y="{ry+84}" width="146" height="27" rx="5" fill="{rm["band_bg"]}" '
            f'stroke="{rm["band_col"]}" stroke-width="0.9"/>'
            f'<text x="99" y="{ry+101.5}" text-anchor="middle" font-family="{F}" font-size="11.2" '
            f'font-weight="700" fill="{rm["band_col"]}">{rm["band"]}</text>'
            f'<text x="26" y="{ry+138}" font-family="{F}" font-size="11.2" fill="{P["muted"]}">{rm["sub"]}</text>'
        )

        for c_idx, (cx, cell) in enumerate(zip(col_x, rm["cells"])):
            cid = f"clip_{r_idx}_{c_idx}"
            ix, iy, iw, ih = cx + 8, ry + 8, col_w - 16, 106
            clips.append(f'<clipPath id="{cid}"><rect x="{ix}" y="{iy}" width="{iw}" height="{ih}" rx="6"/></clipPath>')

            img_w, img_h = 108, 106
            img_x = ix + (iw - img_w) / 2
            p_box = _map_box(rm["person"], rm["crop"], (img_x, iy, img_w, img_h))
            t_box = _map_box(rm["target"], rm["crop"], (img_x, iy, img_w, img_h))

            panels_svg.append(
                f'<rect x="{cx}" y="{ry}" width="{col_w}" height="{row_h}" rx="9" fill="#FFFFFF" '
                f'stroke="{P["border"]}" stroke-width="1.0"/>'
                f'<rect x="{ix}" y="{iy}" width="{iw}" height="{ih}" rx="6" fill="#FFFFFF" '
                f'stroke="{P["grid"]}" stroke-width="0.8"/>'
                f'<image href="{rm["uri"]}" x="{img_x:.1f}" y="{iy}" width="{img_w}" height="{img_h}" '
                f'preserveAspectRatio="xMidYMid meet" clip-path="url(#{cid})"/>'
            )

            px0, py0, pw0, ph0 = p_box
            panels_svg.append(
                f'<rect x="{px0:.1f}" y="{py0:.1f}" width="{pw0:.1f}" height="{ph0:.1f}" rx="2" '
                f'fill="none" stroke="{P["blue"]}" stroke-width="1.2" stroke-dasharray="3.5,2" opacity="0.85"/>'
            )

            if cell["show_target"]:
                tx0, ty0, tw0, th0 = t_box
                dash_attr = f' stroke-dasharray="{cell["dash"]}"' if cell["dash"] else ""
                panels_svg.append(
                    f'<rect x="{tx0:.1f}" y="{ty0:.1f}" width="{tw0:.1f}" height="{th0:.1f}" rx="2" '
                    f'fill="{cell["box_col"]}" fill-opacity="0.16" stroke="{cell["box_col"]}" '
                    f'stroke-width="2.0"{dash_attr}/>'
                )

            panels_svg.append(
                f'<text x="{cx + col_w/2}" y="{ry + 132}" text-anchor="middle" font-family="{F}" '
                f'font-size="11.0" font-weight="600" fill="{P["ink"]}">{cell["lbl"]}</text>'
                f'<rect x="{cx + 22}" y="{ry + 139}" width="{col_w - 44}" height="21" rx="10.5" '
                f'fill="{cell["bbg"]}" stroke="{cell["bcol"]}" stroke-width="0.8"/>'
                f'<text x="{cx + col_w/2}" y="{ry + 153}" text-anchor="middle" font-family="{F}" '
                f'font-size="10.2" font-weight="700" fill="{cell["bcol"]}">{cell["badge"]}</text>'
            )

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <defs>
    {"".join(clips)}
  </defs>
  <rect width="{W}" height="{H}" fill="{P['bg']}"/>
  {"".join(panels_svg)}
</svg>'''
    return export_svg_figure(svg, "qualitative_cases", png_zoom=2.4, save_pdf=True)


# ---------------------------------------------------------------------------
# README Hero Banner (assets/figures/hero_banner.png only)
# ---------------------------------------------------------------------------
def build_hero_banner() -> tuple[Path | None, Path]:
    W, H = 1360, 400
    hico = _load_json("benchmarks/hicodet_reproduction.json")
    eff = _load_json("efficiency/selective_inference.json")
    pvic_map = hico["models"]["pvic_r50"]["full_map"] * 100.0
    upt_map = hico["models"]["upt_r50"]["full_map"] * 100.0
    iv_m = eff["methods"]["interval_selective_lsf"]
    full_m = eff["methods"]["full_lsf"]
    crop_red = (1.0 - iv_m["clip_calls"]["call_fraction"]) * 100.0
    n_sel = iv_m["clip_calls"]["selected_candidates"]
    n_tot = iv_m["clip_calls"]["total_candidates"]
    mean_red = eff["derived"]["latency_reduction_interval_vs_full_mean_pct"]
    p99_red = (1.0 - iv_m["p99_ms"] / full_m["p99_ms"]) * 100.0

    scene_crop = (0.14, 0.16, 0.86, 0.90)
    scene_uri = _embed_crop_data_uri("framework_scene.jpg", scene_crop, (680, 520))

    sf = (862.0, 36.0, 456.0, 328.0)
    p1_box = _map_box((0.328, 0.342, 0.468, 0.872), scene_crop, sf)
    p1_helm = _map_box((0.365, 0.346, 0.433, 0.440), scene_crop, sf)
    p1_vest = _map_box((0.352, 0.438, 0.436, 0.610), scene_crop, sf)
    p2_box = _map_box((0.558, 0.362, 0.690, 0.872), scene_crop, sf)
    p2_head = _map_box((0.588, 0.366, 0.648, 0.452), scene_crop, sf)
    p2_vest = _map_box((0.576, 0.444, 0.665, 0.615), scene_crop, sf)

    def rbox(box, stroke, dash="", fill="none", fop=0.0, sw=1.8):
        x, y, w, h = box
        d = f' stroke-dasharray="{dash}"' if dash else ""
        return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="3" '
                f'fill="{fill}" fill-opacity="{fop}" stroke="{stroke}" stroke-width="{sw}"{d}/>')

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <defs>
    <clipPath id="heroScene"><rect x="{sf[0]}" y="{sf[1]}" width="{sf[2]}" height="{sf[3]}" rx="12"/></clipPath>
    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#FAFBFD"/>
      <stop offset="60%" stop-color="#F2F6FA"/>
      <stop offset="100%" stop-color="#ECF6F4"/>
    </linearGradient>
  </defs>

  <rect width="{W}" height="{H}" rx="16" fill="url(#bgGrad)" stroke="{P['border']}" stroke-width="1.2"/>
  <rect x="0" y="0" width="10" height="{H}" rx="5" fill="{P['blue']}"/>

  <!-- Left Editorial Header -->
  <rect x="46" y="42" width="388" height="26" rx="13" fill="{P['blue_tint']}" stroke="{P['blue']}" stroke-width="0.8"/>
  <text x="240" y="59" text-anchor="middle" font-family="{F}" font-size="10.4" font-weight="700" fill="{P['blue_dark']}" letter-spacing="0.55">HUMAN–OBJECT INTERACTION · RESEARCH FRAMEWORK</text>

  <text x="46" y="122" font-family="{F}" font-size="44" font-weight="700" fill="{P['ink']}" letter-spacing="-0.6">HOI-Compliance</text>
  <text x="46" y="158" font-family="{F}" font-size="18.5" font-weight="600" fill="{P['blue_dark']}">When Is Visual Verification Worth Its Cost?</text>
  <text x="46" y="186" font-family="{F}" font-size="14" fill="{P['muted']}">An Empirical Study of General HOI Diagnostics, Cross-Domain PPE Compliance,</text>
  <text x="46" y="206" font-family="{F}" font-size="14" fill="{P['muted']}">and Cost-Aware Interval Visual Verification</text>

  <!-- 3 Crisp Metric Cards -->
  <rect x="46" y="242" width="236" height="114" rx="10" fill="#FFFFFF" stroke="{P['border']}" stroke-width="1.0"/>
  <rect x="46" y="242" width="236" height="5" rx="2.5" fill="{P['blue']}"/>
  <text x="64" y="274" font-family="{F}" font-size="10.5" font-weight="700" fill="{P['muted']}" letter-spacing="0.4">HICO-DET BENCHMARK</text>
  <text x="64" y="310" font-family="{F}" font-size="27" font-weight="700" fill="{P['blue_dark']}">{pvic_map:.2f}</text>
  <text x="155" y="310" font-family="{F}" font-size="12" font-weight="600" fill="{P['muted']}">mAP (PViC)</text>
  <text x="64" y="338" font-family="{F}" font-size="11" fill="{P['muted']}">UPT {upt_map:.2f} · Official Checkpoints</text>

  <rect x="302" y="242" width="244" height="114" rx="10" fill="#FFFFFF" stroke="{P['border']}" stroke-width="1.0"/>
  <rect x="302" y="242" width="244" height="5" rx="2.5" fill="{P['jade']}"/>
  <text x="320" y="274" font-family="{F}" font-size="10.5" font-weight="700" fill="{P['muted']}" letter-spacing="0.4">CLIP-ENCODED CROPS</text>
  <text x="320" y="310" font-family="{F}" font-size="27" font-weight="700" fill="{P['jade_dark']}">−{crop_red:.1f}%</text>
  <text x="438" y="310" font-family="{F}" font-size="12" font-weight="600" fill="{P['muted']}">vs. Full LSF</text>
  <text x="320" y="338" font-family="{F}" font-size="11" fill="{P['muted']}">{n_sel} / {n_tot} verified · {iv_m['metrics']['macro_f1']:.4f} F1</text>

  <rect x="566" y="242" width="256" height="114" rx="10" fill="#FFFFFF" stroke="{P['border']}" stroke-width="1.0"/>
  <rect x="566" y="242" width="256" height="5" rx="2.5" fill="{P['coral']}"/>
  <text x="584" y="274" font-family="{F}" font-size="10.5" font-weight="700" fill="{P['muted']}" letter-spacing="0.4">VS. FULL LSF (RTX 3090)</text>
  <text x="584" y="310" font-family="{F}" font-size="27" font-weight="700" fill="{P['coral_dark']}">−{mean_red:.1f}%</text>
  <text x="704" y="310" font-family="{F}" font-size="12" font-weight="600" fill="{P['muted']}">{iv_m['mean_ms']:.1f} ms</text>
  <text x="584" y="338" font-family="{F}" font-size="11" fill="{P['muted']}">{iv_m['fps_from_mean']:.1f} FPS · −{p99_red:.1f}% P99 tail</text>

  <!-- Right Framed Visual Scene Vignette -->
  <rect x="{sf[0]-2}" y="{sf[1]-2}" width="{sf[2]+4}" height="{sf[3]+4}" rx="13" fill="#FFFFFF" stroke="{P['border']}" stroke-width="1.2"/>
  <image href="{scene_uri}" x="{sf[0]}" y="{sf[1]}" width="{sf[2]}" height="{sf[3]}" preserveAspectRatio="xMidYMid slice" clip-path="url(#heroScene)"/>
  {rbox(p1_box, P['blue'], "5,3", sw=1.5)}
  {rbox(p1_helm, P['jade'], fill=P['jade'], fop=0.14, sw=2.0)}
  {rbox(p1_vest, P['jade'], fill=P['jade'], fop=0.10, sw=1.6)}
  {rbox(p2_box, P['blue'], "5,3", sw=1.5)}
  {rbox(p2_head, P['coral'], fill=P['coral'], fop=0.18, sw=2.0)}
  {rbox(p2_vest, P['jade'], fill=P['jade'], fop=0.10, sw=1.6)}

  <rect x="{p1_box[0]:.1f}" y="{p1_box[1]-22:.1f}" width="92" height="19" rx="4" fill="{P['jade']}"/>
  <text x="{p1_box[0]+46:.1f}" y="{p1_box[1]-9:.1f}" text-anchor="middle" font-family="{F}" font-size="10.2" font-weight="700" fill="#FFFFFF">wear_helmet ✓</text>

  <rect x="{p2_box[0]-14:.1f}" y="{p2_box[1]-22:.1f}" width="114" height="19" rx="4" fill="{P['coral']}"/>
  <text x="{p2_box[0]+43:.1f}" y="{p2_box[1]-9:.1f}" text-anchor="middle" font-family="{F}" font-size="10.2" font-weight="700" fill="#FFFFFF">not_wear_helmet !</text>

  <rect x="{sf[0]+14}" y="{sf[1]+sf[3]-32}" width="{sf[2]-28}" height="22" rx="6" fill="#FFFFFF" fill-opacity="0.93" stroke="{P['border']}" stroke-width="0.8"/>
  <text x="{sf[0]+sf[2]/2}" y="{sf[1]+sf[3]-17.5}" text-anchor="middle" font-family="{F}" font-size="9.8" font-weight="600" fill="{P['ink']}">
    Interval Policy:  <tspan fill="{P['pewter_dark']}" font-weight="700">&lt;0.25 Prune</tspan>  ·  <tspan fill="{P['jade_dark']}" font-weight="700">[0.25, 0.60) Verify</tspan>  ·  <tspan fill="{P['blue_dark']}" font-weight="700">≥0.60 Bypass</tspan>
  </text>
</svg>'''
    return export_svg_figure(svg, "hero_banner", png_zoom=2.0, save_pdf=False)


def generate_all_svg_diagrams() -> list[tuple[Path | None, Path]]:
    outputs = [
        build_framework(),
        build_lsf_pipeline(),
        build_qualitative_cases(),
        build_hero_banner(),
    ]
    for pdf, png in outputs:
        pdf_s = pdf.name if pdf else "(PNG only)"
        print(f"Generated editorial diagram: {png.name} & {pdf_s}")
    return outputs


if __name__ == "__main__":
    generate_all_svg_diagrams()
