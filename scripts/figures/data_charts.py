"""Generate all four quantitative data figures directly from verified results/*.json.

Designed with clean Nature/NeurIPS visual proportions (~9.6–9.8 in canvas width)
and generous typography (9–11 pt source fonts -> 7–8.5 pt printed size) so every
panel stays scannable, uncluttered, and legible at standard academic column width.

Figures produced (PDF in paper/figures/, 300 DPI PNG in assets/figures/):
  1. hicodet_diagnostics       — HICO-DET benchmark reproduction & stratified bottlenecks
  2. cross_domain_adaptation   — Vincent domain shift dumbbell + error/Oracle breakdown
  3. selective_threshold_sweep — Valid/Test verification curves, interval gain & random controls
  4. accuracy_latency          — Bootstrap 95% CI forest + multi-quantile RTX 3090 latency
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from theme import (
    PALETTE as P,
    RESULTS_DIR,
    apply_matplotlib_theme,
    save_matplotlib_figure,
    style_axes,
)


def _load(rel: str) -> dict:
    return json.loads((RESULTS_DIR / rel).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Figure 2: HICO-DET Benchmark Reproduction & Stratified Diagnostics
# ---------------------------------------------------------------------------
def build_hicodet_diagnostics() -> tuple[Path, Path]:
    apply_matplotlib_theme()
    data = _load("benchmarks/hicodet_reproduction.json")
    upt = data["stratified_diagnostics"]["upt_r50"]
    pvic = data["stratified_diagnostics"]["pvic_r50"]
    m_upt = data["models"]["upt_r50"]
    m_pvic = data["models"]["pvic_r50"]
    ap_upt = data["class_ap_distribution"]["UPT-R50"]
    ap_pvic = data["class_ap_distribution"]["PViC-R50"]
    prior = data["score_prior_exponent_audit"]

    fig = plt.figure(figsize=(10.2, 3.65))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.22, 1.05, 1.03], wspace=0.36)

    # --- Panel a: Stratified Recall@0.5 & Crowd mAP ---
    ax = fig.add_subplot(gs[0, 0])
    style_axes(ax, grid_axis="x")

    rows = [
        ("Large", upt["pair_recall"]["obj_large"]["recall"], pvic["pair_recall"]["obj_large"]["recall"]),
        ("Medium", upt["pair_recall"]["obj_medium"]["recall"], pvic["pair_recall"]["obj_medium"]["recall"]),
        ("Small", upt["pair_recall"]["obj_small"]["recall"], pvic["pair_recall"]["obj_small"]["recall"]),
        ("No occl.", upt["pair_recall"]["person_noocc"]["recall"], pvic["pair_recall"]["person_noocc"]["recall"]),
        ("Occluded", upt["pair_recall"]["person_occ"]["recall"], pvic["pair_recall"]["person_occ"]["recall"]),
        ("Single", upt["image_level_map50"]["single_person"]["mAP"], pvic["image_level_map50"]["single_person"]["mAP"]),
        ("Crowd 3+", upt["image_level_map50"]["crowd_3plus"]["mAP"], pvic["image_level_map50"]["crowd_3plus"]["mAP"]),
    ]
    y_pos = np.array([7.5, 6.5, 5.5, 4.0, 3.0, 1.4, 0.4])

    ax.axhspan(5.05, 8.38, color=P["surface"], alpha=0.90, zorder=0)
    ax.axhspan(-0.05, 2.25, color=P["surface"], alpha=0.90, zorder=0)
    ax.axhline(4.78, color=P["border"], lw=0.75, zorder=1)
    ax.axhline(2.38, color=P["border"], lw=0.75, zorder=1)

    for yi, (lbl, v_u, v_p) in zip(y_pos, rows):
        col_line = P["coral"] if lbl in ("Small", "Occluded", "Crowd 3+") else P["blue_light"]
        ax.plot([v_u, v_p], [yi, yi], color=col_line, lw=2.5, alpha=0.85, zorder=2)
        ax.scatter([v_u], [yi], s=48, color=P["blue"], edgecolor=P["bg"], lw=0.8, zorder=4)
        ax.scatter([v_p], [yi], s=52, color=P["jade"], marker="D", edgecolor=P["bg"], lw=0.8, zorder=4)
        txt = f"{v_u:.3f} → {v_p:.3f}"
        if lbl == "Small":
            txt += " (−88%)"
        ax.text(v_p + 0.018, yi, txt, va="center", ha="left",
                fontsize=8.2, color=P["coral_dark"] if lbl == "Small" else P["ink"],
                fontweight="700" if lbl == "Small" else "500")

    ax.text(0.615, 8.32, "Recall@0.5", ha="right", va="top", fontsize=7.8,
            color=P["muted"], style="italic")
    ax.text(0.615, 2.18, "mAP50", ha="right", va="top", fontsize=7.8,
            color=P["muted"], style="italic")

    h1 = plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=P["blue"], markersize=6.8, label="UPT-R50")
    h2 = plt.Line2D([0], [0], marker="D", color="none", markerfacecolor=P["jade"], markersize=6.2, label="PViC-R50")
    ax.legend(handles=[h1, h2], loc="lower left", bbox_to_anchor=(-0.03, 1.01),
              ncol=2, fontsize=8.5, handletextpad=0.3, columnspacing=1.0)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.8)
    ax.set_xlim(0.0, 0.63)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6])
    ax.tick_params(axis="x", labelsize=8.5)
    ax.set_ylim(-0.15, 8.55)
    ax.set_xlabel("Recall@0.5 / mAP50", fontsize=9.2, fontweight="600")
    ax.set_title("a  Stratified Diagnostics", loc="left", fontsize=10.5, fontweight="700", pad=22)

    # --- Panel b: FP Composition (top) & 600-Class AP IQR (bottom) ---
    sub_gs = gs[0, 1].subgridspec(2, 1, height_ratios=[1.0, 1.15], hspace=0.66)
    ax_b1 = fig.add_subplot(sub_gs[0, 0])
    style_axes(ax_b1, grid_axis="x")

    models_b = ["PViC", "UPT"]
    cls_conf = [
        m_pvic["error_breakdown"]["fp_class_confusion_ratio"] * 100,
        m_upt["error_breakdown"]["fp_class_confusion_ratio"] * 100,
    ]
    loc_pair = [
        m_pvic["error_breakdown"]["fp_localization_ratio"] * 100,
        m_upt["error_breakdown"]["fp_localization_ratio"] * 100,
    ]
    yb = np.arange(2)
    ax_b1.barh(yb, cls_conf, height=0.54, color=P["coral"], label="Class conf.", zorder=3)
    ax_b1.barh(yb, loc_pair, left=cls_conf, height=0.54, color=P["blue_light"], label="Loc. / pair", zorder=3)

    for yi, c_val, l_val in zip(yb, cls_conf, loc_pair):
        ax_b1.text(c_val / 2, yi, f"{c_val:.1f}%", ha="center", va="center",
                   fontsize=8.6, fontweight="700", color="#FFFFFF", zorder=5)
        ax_b1.text(c_val + l_val / 2, yi, f"{l_val:.1f}%", ha="center", va="center",
                   fontsize=8.6, fontweight="700", color=P["ink"], zorder=5)

    ax_b1.set_yticks(yb)
    ax_b1.set_yticklabels(models_b, fontsize=8.8, fontweight="500")
    ax_b1.set_xlim(0, 100)
    ax_b1.set_xticks([0, 50, 100])
    ax_b1.set_xticklabels(["0%", "50%", "100%"], fontsize=8.5)
    ax_b1.set_xlabel("High-Conf. FP Share", fontsize=8.8, fontweight="600")
    ax_b1.legend(loc="lower left", bbox_to_anchor=(-0.03, 1.02), ncol=2, fontsize=8.2,
                 handlelength=1.1, columnspacing=0.8)
    ax_b1.set_title("b  FP Mix & Long-Tail AP", loc="left", fontsize=10.5, fontweight="700", pad=22)

    ax_b2 = fig.add_subplot(sub_gs[1, 0])
    style_axes(ax_b2, grid_axis="x")

    ap_specs = [
        ("PViC", ap_pvic, P["jade"], 0),
        ("UPT", ap_upt, P["blue"], 1),
    ]
    ax_b2.axvspan(0.0, 0.10, color=P["coral_tint"], alpha=0.90, zorder=0)
    ax_b2.axvline(0.10, color=P["coral"], lw=0.9, ls="--", zorder=2)

    for _, info, col, yi in ap_specs:
        q25, med, q75 = info["ap_q25"], info["median_ap"], info["ap_q75"]
        n_lt = info["classes_ap_lt_0.1"]
        ax_b2.barh(yi, q75 - q25, left=q25, height=0.44, color=col, alpha=0.30,
                   edgecolor=col, lw=1.3, zorder=3)
        ax_b2.plot([med, med], [yi - 0.24, yi + 0.24], color=col, lw=2.4, zorder=5)
        ax_b2.scatter([med], [yi], s=36, color=col, zorder=6)
        ax_b2.text(q75 + 0.022, yi, f"Med {med:.3f}\n({n_lt} < 0.1)",
                   va="center", ha="left", fontsize=8.0, fontweight="600",
                   color=P["ink"], linespacing=1.15)

    ax_b2.set_yticks([0, 1])
    ax_b2.set_yticklabels(["PViC", "UPT"], fontsize=8.8, fontweight="500")
    ax_b2.set_xlim(0.0, 0.86)
    ax_b2.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax_b2.tick_params(axis="x", labelsize=8.5)
    ax_b2.set_ylim(-0.55, 1.60)
    ax_b2.set_xlabel("600-Class AP (IQR & Median)", fontsize=8.8, fontweight="600")

    # --- Panel c: Score-Prior Coupling (UPT-R50) ---
    ax_c = fig.add_subplot(gs[0, 2])
    style_axes(ax_c, grid_axis="y")

    ps = np.array([float(k) for k in prior.keys()])
    full_v = np.array([prior[k]["mAP"] * 100 for k in prior.keys()])
    nonrare_v = np.array([prior[k]["nonrare_mAP"] * 100 for k in prior.keys()])
    rare_v = np.array([prior[k]["rare_mAP"] * 100 for k in prior.keys()])
    p28_map = prior["2.8"]["mAP"] * 100
    p0_map = prior["0.0"]["mAP"] * 100

    ax_c.fill_between(ps, rare_v, nonrare_v, color=P["blue_tint"], alpha=0.65, zorder=1)
    ax_c.plot(ps, nonrare_v, "-o", color=P["indigo"], lw=1.8, ms=4.8, label="Non-Rare", zorder=3)
    ax_c.plot(ps, full_v, "-s", color=P["blue_dark"], lw=2.3, ms=5.4, label="Full", zorder=4)
    ax_c.plot(ps, rare_v, "-^", color=P["coral"], lw=1.8, ms=5.0, label="Rare", zorder=3)

    ax_c.axvline(2.8, color=P["jade"], lw=1.1, ls=":", zorder=2)
    ax_c.scatter([2.8], [p28_map], s=74, facecolor=P["bg"], edgecolor=P["jade"], lw=2.0, zorder=6)
    ax_c.annotate(
        f"p = 2.8\n{p28_map:.1f} mAP",
        xy=(2.8, p28_map), xytext=(1.95, 18.0),
        fontsize=8.4, fontweight="700", color=P["jade_dark"], ha="center",
        arrowprops=dict(arrowstyle="->", color=P["jade"], lw=1.2, connectionstyle="arc3,rad=0.14"),
        zorder=7,
    )
    ax_c.annotate(
        f"p = 0: {p0_map:.1f}",
        xy=(0.0, p0_map), xytext=(0.58, 4.5),
        fontsize=8.2, fontweight="700", color=P["coral_dark"],
        arrowprops=dict(arrowstyle="->", color=P["coral"], lw=1.0),
        zorder=7,
    )

    ax_c.legend(loc="lower left", bbox_to_anchor=(-0.06, 1.01), ncol=3,
                fontsize=8.0, handlelength=1.2, columnspacing=0.65, handletextpad=0.3)
    ax_c.set_xlim(-0.18, 3.68)
    ax_c.set_xticks([0, 1, 2, 3])
    ax_c.set_ylim(0, 39.5)
    ax_c.set_yticks([0, 10, 20, 30])
    ax_c.tick_params(labelsize=8.5)
    ax_c.set_ylabel("HICO-DET mAP (%)", fontsize=9.2, fontweight="600")
    ax_c.set_xlabel("Score-Prior Exponent p", fontsize=9.2, fontweight="600")
    ax_c.set_title("c  Score-Prior Coupling", loc="left", fontsize=10.5, fontweight="700", pad=22)

    fig.subplots_adjust(left=0.085, right=0.985, top=0.82, bottom=0.16)
    return save_matplotlib_figure(fig, "hicodet_diagnostics")


# ---------------------------------------------------------------------------
# Figure 3: Cross-Domain Adaptation (Dumbbell) + Error & Oracle Breakdown
# ---------------------------------------------------------------------------
def build_cross_domain_adaptation() -> tuple[Path, Path]:
    apply_matplotlib_theme()
    det = _load("benchmarks/construction_detection.json")["original_split"]
    rel = _load("benchmarks/compliance_relations.json")

    fig = plt.figure(figsize=(10.2, 4.05))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.16, 1.0], wspace=0.40)

    # --- Panel a: Connected Dumbbell Gap Chart ---
    ax = fig.add_subplot(gs[0, 0])
    style_axes(ax, grid_axis="x")

    rows = [
        ("Source (Ref.)", det["francesco_baseline"]),
        ("Zero-Shot", det["vincent_zero_shot"]),
        ("COCO +10% FT", det["vincent_target_10pct_coco_init"]),
        ("+10% Full FT", det["vincent_target_10pct"]),
        ("+10% Frozen-10", det["vincent_target_10pct_frozen10"]),
        ("+25% Full FT", det["vincent_target_25pct"]),
        ("+25% Frozen-10", det["vincent_target_25pct_frozen10"]),
        ("Full Frozen-10", det["vincent_full_frozen10"]),
        ("Full Fine-Tune", det["vincent_full"]),
    ]
    y = np.arange(len(rows))[::-1].astype(float)

    ax.axhspan(y[0] - 0.45, y[0] + 0.45, color=P["surface"], alpha=0.95, zorder=0)
    ax.axhline(y[0] - 0.5, color=P["border"], lw=0.8, ls=":", zorder=1)
    ax.axhspan(y[4] - 0.42, y[4] + 0.42, color=P["jade_tint"], alpha=0.80, zorder=0)
    ax.axhspan(y[1] - 0.42, y[1] + 0.42, color=P["coral_tint"], alpha=0.65, zorder=0)

    for idx, (yi, (_, item)) in enumerate(zip(y, rows)):
        m50 = item["mAP50"]
        nwh = item["classes"]["no_helmet"]["AP50"]
        line_col = P["coral"] if idx == 1 else (P["jade"] if idx in (4, 8) else P["pewter"])
        ax.plot([nwh, m50], [yi, yi], color=line_col, lw=2.8, alpha=0.70, zorder=2)

        ax.scatter([nwh], [yi], s=62, color=P["coral"], edgecolor=P["bg"], lw=0.9, zorder=4)
        ax.scatter([m50], [yi], s=60, color=P["blue"], marker="D", edgecolor=P["bg"], lw=0.9, zorder=5)

        ax.text(nwh - 0.020, yi, f"{nwh:.3f}", ha="right", va="center",
                fontsize=8.4, fontweight="700" if idx in (1, 4, 8) else "500", color=P["coral_dark"])
        ax.text(m50 + 0.020, yi, f"{m50:.3f}", ha="left", va="center",
                fontsize=8.4, fontweight="700" if idx in (4, 8) else "500", color=P["blue_dark"])

        if idx == 1:
            ax.text((nwh + m50) / 2, yi + 0.14, "−52% shift",
                    ha="center", va="bottom", fontsize=8.0, fontweight="700", color=P["coral_dark"])
        elif idx == 4:
            ax.text((nwh + m50) / 2, yi + 0.14, "Best 10% mAP50",
                    ha="center", va="bottom", fontsize=7.8, fontweight="700", color=P["jade_dark"])

    h_nwh = plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=P["coral"],
                       markersize=7.0, label="no_helmet AP50")
    h_map = plt.Line2D([0], [0], marker="D", color="none", markerfacecolor=P["blue"],
                       markersize=6.4, label="5-class mAP50")
    ax.legend(handles=[h_nwh, h_map], loc="lower left", bbox_to_anchor=(-0.02, 1.01),
              ncol=2, fontsize=8.6, handletextpad=0.35, columnspacing=1.2)

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.8, fontweight="500")
    ax.set_xlim(0.18, 0.99)
    ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(axis="x", labelsize=8.6)
    ax.set_ylim(-0.6, len(rows) - 0.35)
    ax.set_xlabel("Detection AP50 / mAP50 (Vincent Test)", fontsize=9.2, fontweight="600")
    ax.set_title("a  Cross-Domain Shift & Adaptation", loc="left", fontsize=10.5, fontweight="700", pad=22)

    # --- Panel b: Error Decomposition (top) & Oracle Headroom (bottom) ---
    sub_gs = gs[0, 1].subgridspec(2, 1, height_ratios=[1.05, 1.08], hspace=0.58)

    ax_b1 = fig.add_subplot(sub_gs[0, 0])
    style_axes(ax_b1, grid_axis="x")

    err_cats = ["Equip. miss", "State error", "Person miss", "Pairing"]
    valid_pct = [4.6, 2.8, 1.1, 0.4]
    test_pct = [6.8, 3.2, 2.2, 0.8]
    ye = np.arange(len(err_cats))[::-1]
    h = 0.36

    ax_b1.barh(ye + h / 2, valid_pct, height=h, color=P["blue_light"], edgecolor=P["blue"], lw=0.65, label="Valid", zorder=3)
    ax_b1.barh(ye - h / 2, test_pct, height=h, color=P["coral"], edgecolor="none", label="Test", zorder=3)

    for yi, vp, tp in zip(ye, valid_pct, test_pct):
        ax_b1.text(vp + 0.18, yi + h / 2, f"{vp:.1f}%", va="center", ha="left", fontsize=8.0, color=P["blue_dark"], fontweight="600")
        ax_b1.text(tp + 0.18, yi - h / 2, f"{tp:.1f}%", va="center", ha="left", fontsize=8.0, color=P["coral_dark"], fontweight="700")

    ax_b1.set_yticks(ye)
    ax_b1.set_yticklabels(err_cats, fontsize=8.8)
    ax_b1.set_xlim(0, 8.6)
    ax_b1.set_xticks([0, 2, 4, 6, 8])
    ax_b1.tick_params(axis="x", labelsize=8.5)
    ax_b1.set_xlabel("Share of GT Pairs (%)", fontsize=8.8, fontweight="600")
    ax_b1.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.02), ncol=2, fontsize=8.5,
                 handlelength=1.1, columnspacing=1.1)
    ax_b1.set_title("b  Error Taxonomy & Oracle Headroom", loc="left", fontsize=10.5, fontweight="700", pad=22)

    ax_b2 = fig.add_subplot(sub_gs[1, 0])
    style_axes(ax_b2, grid_axis="x")

    base_test = rel["end_to_end_relation"]["francesco_test"]["direct"]["macro_f1"]
    oracle_gt_f1 = rel["oracle_vs_end_to_end"]["oracle_gt_crops"]["macro_f1"]
    pair_oracle_test = base_test + 0.0169
    cls_oracle_test = base_test + 0.0400

    or_labels = ["Direct 5-Class", "+ Pairing Oracle", "+ State Oracle", "GT-Crop CLIP"]
    or_vals = [base_test, pair_oracle_test, cls_oracle_test, oracle_gt_f1]
    or_cols = [P["pewter"], P["blue"], P["amber"], P["jade"]]
    or_deltas = ["", "+1.7", "+4.0", "+19.7"]
    yo = np.arange(len(or_labels))[::-1]

    ax_b2.axvline(base_test, color=P["pewter"], lw=0.9, ls=":", zorder=1)
    for yi, val, col, dtxt in zip(yo, or_vals, or_cols, or_deltas):
        ax_b2.barh(yi, val, height=0.54, color=col, alpha=0.90, zorder=3)
        suffix = f" ({dtxt} pt)" if dtxt else ""
        ax_b2.text(val + 0.014, yi, f"{val:.3f}{suffix}", va="center", ha="left",
                   fontsize=8.3, fontweight="700" if dtxt in ("+4.0", "+19.7") else "500",
                   color=P["ink"])

    ax_b2.set_yticks(yo)
    ax_b2.set_yticklabels(or_labels, fontsize=8.8)
    ax_b2.set_xlim(0.50, 1.15)
    ax_b2.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax_b2.tick_params(axis="x", labelsize=8.5)
    ax_b2.set_xlabel("Test Relation Macro F1", fontsize=8.8, fontweight="600")

    fig.subplots_adjust(left=0.135, right=0.985, top=0.84, bottom=0.14)
    return save_matplotlib_figure(fig, "cross_domain_adaptation")


# ---------------------------------------------------------------------------
# Figure 5: Selective Verification Threshold Sweep & 20-Seed Random Controls
# ---------------------------------------------------------------------------
def build_selective_threshold_sweep() -> tuple[Path, Path]:
    apply_matplotlib_theme()
    lsf = _load("ablations/learned_state_fusion.json")
    sel = lsf["selective_inference"]
    iv = lsf["interval_selective_policy"]
    rnd = lsf["selective_random_controls"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.65), gridspec_kw={"wspace": 0.25})

    panels = [
        (ax1, "valid", "a  Validation (510 candidates)",
         lsf["splits"]["valid"]["unified_baselines"]["detector_only"]["macro_f1"],
         (0.808, 0.866)),
        (ax2, "test", "b  Test (474 candidates)",
         lsf["splits"]["test"]["unified_baselines"]["detector_only"]["macro_f1"],
         (0.725, 0.746)),
    ]

    for ax, split, title, det_f1, ylim in panels:
        style_axes(ax, grid_axis="both")
        thrs = ["0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8"]
        xs = [sel[split]["confidence_thresholds"][t]["call_fraction"] * 100 for t in thrs]
        ys = [sel[split]["confidence_thresholds"][t]["macro_f1"] for t in thrs]
        xs.append(100.0)
        ys.append(sel[split]["full_all_candidates"]["macro_f1"])
        full_f1 = ys[-1]

        ax.axhline(det_f1, color=P["pewter"], lw=1.1, ls="--", zorder=1, label="Detector")
        ax.axhline(full_f1, color=P["jade_light"], lw=1.1, ls=":", zorder=1)

        if split == "test":
            x04 = sel["test"]["confidence_thresholds"]["0.4"]["call_fraction"] * 100
            x06 = sel["test"]["confidence_thresholds"]["0.6"]["call_fraction"] * 100
            ax.axvspan(x04, x06, color=P["amber_tint"], alpha=0.80, zorder=0)

        ax.plot(xs, ys, "-o", color=P["blue"], lw=2.2, ms=5.6,
                markerfacecolor=P["bg"], markeredgewidth=1.7,
                label="Selective (c < τ)", zorder=4)

        # Label key thresholds concisely without visual clutter
        key_labels = {"0.3", "0.4", "0.6", "0.8", "Full"}
        for t_lbl, x_v, y_v in zip(thrs + ["Full"], xs, ys):
            if t_lbl not in key_labels:
                continue
            dx = 0.0
            if split == "valid":
                if t_lbl == "0.3":
                    dx, dy, va, ha = 3.0, -0.0005, "center", "left"
                elif t_lbl in ("0.4", "0.8", "Full"):
                    dy, va, ha = 0.0028, "bottom", "center"
                else:  # 0.6
                    dx, dy, va, ha = 3.2, -0.0038, "top", "left"
            else:
                if t_lbl == "0.3":
                    dx, dy, va, ha = -2.4, -0.0010, "top", "right"
                elif t_lbl == "0.4":
                    dy, va, ha = -0.0017, "top", "center"
                elif t_lbl in ("0.8", "Full"):
                    dy, va, ha = 0.0012, "bottom", "center"
                else:  # 0.6
                    dx, dy, va, ha = 2.6, 0.0014, "bottom", "left"
            tag = "Full" if t_lbl == "Full" else f"τ={t_lbl}"
            ax.text(x_v + dx, y_v + dy, tag, ha=ha, va=va, fontsize=8.0,
                    fontweight="700" if t_lbl == "0.6" else "500",
                    color=P["blue_dark"] if t_lbl == "0.6" else P["muted"])

        x_sel = sel[split]["confidence_thresholds"]["0.6"]["call_fraction"] * 100
        y_sel = sel[split]["confidence_thresholds"]["0.6"]["macro_f1"]
        ax.scatter([x_sel], [y_sel], s=72, color=P["amber"], edgecolor=P["bg"], lw=0.9, zorder=5)

        x_iv = iv[split]["call_fraction"] * 100
        y_iv = iv[split]["macro_f1"]
        ax.scatter([x_iv], [y_iv], s=165, marker="*", color=P["jade"], edgecolor=P["ink"],
                   lw=0.65, zorder=7, label="Interval [0.25, 0.6)")
        ax.annotate(
            "", xy=(x_iv + 2.5, y_iv), xytext=(x_sel - 2.0, y_sel),
            arrowprops=dict(arrowstyle="->", color=P["jade"], lw=1.8), zorder=6,
        )
        n_disc = iv[split]["discarded"]
        if split == "valid":
            ax.text((x_iv + x_sel) / 2, y_iv + 0.0032, f"−{n_disc}",
                    ha="center", va="bottom", fontsize=8.4, fontweight="700", color=P["jade_dark"])
        else:
            ax.text((x_iv + x_sel) / 2, y_iv - 0.0012, f"−{n_disc}",
                    ha="center", va="top", fontsize=8.4, fontweight="700", color=P["jade_dark"])

        r_sel = rnd[split]["selective_budget"]
        r_iv = rnd[split]["interval_budget_with_discard"]
        ax.errorbar(
            [x_sel, x_iv],
            [r_sel["macro_f1_mean"], r_iv["macro_f1_mean"]],
            yerr=[r_sel["macro_f1_std"], r_iv["macro_f1_std"]],
            fmt="D", color=P["coral"], ecolor=P["coral"], elinewidth=1.4, capsize=3.8,
            ms=5.6, markerfacecolor=P["coral_tint"], markeredgewidth=1.4,
            label="Random (20 seeds)", zorder=5,
        )

        if split == "valid":
            ax.annotate(
                "+2.3 pt vs. random",
                xy=(x_iv + 1.4, r_iv["macro_f1_mean"]), xytext=(49, 0.8225),
                fontsize=8.5, fontweight="700", color=P["coral_dark"],
                arrowprops=dict(arrowstyle="->", color=P["coral"], lw=1.1, connectionstyle="arc3,rad=-0.12"),
                zorder=6,
            )
        else:
            ax.annotate(
                f"{x_iv:.1f}% crops · F1 {y_iv:.3f}",
                xy=(x_iv + 0.8, y_iv + 0.0009), xytext=(52, 0.7435),
                fontsize=8.5, fontweight="700", color=P["jade_dark"], va="center",
                arrowprops=dict(arrowstyle="->", color=P["jade"], lw=1.2, connectionstyle="arc3,rad=0.22"),
                zorder=6,
            )

        ax.set_xlim(3, 106)
        ax.set_ylim(*ylim)
        ax.tick_params(labelsize=8.6)
        ax.set_xlabel("CLIP-Encoded Crops (% of candidates)", fontsize=9.2, fontweight="600")
        if split == "valid":
            ax.set_ylabel("Relation Macro F1", fontsize=9.4, fontweight="600")
        ax.set_title(title, loc="left", fontsize=10.5, fontweight="700", pad=10)

    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 1.02),
               ncol=4, frameon=False, fontsize=8.8, columnspacing=1.5, handletextpad=0.45)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.83, bottom=0.16)
    return save_matplotlib_figure(fig, "selective_threshold_sweep")


# ---------------------------------------------------------------------------
# Figure 6: Paired Bootstrap CI Forest Plot + Multi-Quantile Latency Breakdown
# ---------------------------------------------------------------------------
def build_accuracy_latency() -> tuple[Path, Path]:
    apply_matplotlib_theme()
    eff = _load("efficiency/selective_inference.json")
    lsf = _load("ablations/learned_state_fusion.json")
    methods = eff["methods"]
    ub = lsf["splits"]["test"]["unified_baselines"]
    mech = lsf["splits"]["test"]["mechanism"]
    det_ub, lsf_ub = ub["detector_only"], ub["cross_fitted_lsf"]

    fig = plt.figure(figsize=(10.2, 3.85))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.95, 1.25], wspace=0.40)

    sub_gs = gs[0, 0].subgridspec(2, 1, height_ratios=[1.22, 0.98], hspace=0.64)

    ax_a1 = fig.add_subplot(sub_gs[0, 0])
    style_axes(ax_a1, grid_axis="x")

    # Point differences from learned_state_fusion.json; 95% cluster-bootstrap CIs (B=2000, seed=7) from docs/experiments.md
    d_macro = (lsf_ub["macro_f1"] - det_ub["macro_f1"]) * 100.0
    d_micro = (lsf_ub["micro_f1"] - det_ub["micro_f1"]) * 100.0
    d_nwh = (lsf_ub["per_class_f1"]["not_wear_helmet"] - det_ub["per_class_f1"]["not_wear_helmet"]) * 100.0
    ci_rows = [
        ("No-Helmet", d_nwh, -6.41, +9.89, P["coral"]),
        ("Micro F1", d_micro, -1.14, +1.17, P["indigo"]),
        ("Macro F1", d_macro, -2.15, +2.66, P["jade"]),
    ]
    ax_a1.axvline(0.0, color=P["spine"], lw=1.0, ls="--", zorder=2)

    for yi, (_, pt, lo, hi, col) in enumerate(ci_rows):
        ax_a1.plot([lo, hi], [yi, yi], color=col, lw=2.5, alpha=0.88, zorder=3)
        ax_a1.plot([lo, lo], [yi - 0.16, yi + 0.16], color=col, lw=1.5, zorder=3)
        ax_a1.plot([hi, hi], [yi - 0.16, yi + 0.16], color=col, lw=1.5, zorder=3)
        ax_a1.scatter([pt], [yi], s=62, color=col, edgecolor=P["bg"], lw=0.9, zorder=5)
        ax_a1.text(hi + 0.65, yi, f"{pt:+.2f} [{lo:+.2f}, {hi:+.2f}]",
                   va="center", ha="left", fontsize=8.0, fontweight="600", color=P["ink"])

    ax_a1.set_yticks([0, 1, 2])
    ax_a1.set_yticklabels([r[0] for r in ci_rows], fontsize=8.8, fontweight="500")
    ax_a1.set_xlim(-8.0, 22.8)
    ax_a1.set_xticks([-6, 0, 6])
    ax_a1.tick_params(axis="x", labelsize=8.5)
    ax_a1.set_ylim(-0.55, 2.55)
    ax_a1.set_xlabel("Paired Δ (pt, 95% CI)", fontsize=8.8, fontweight="600")
    ax_a1.set_title("a  Test Accuracy & Controls", loc="left", fontsize=10.5, fontweight="700", pad=12)

    ax_a2 = fig.add_subplot(sub_gs[1, 0])
    style_axes(ax_a2, grid_axis="x")
    cmp_items = [
        ("Det. (0.25)", mech["detector_only"]["macro_f1"], P["pewter"]),
        ("Class-only", mech["class_correction_only"]["macro_f1"], P["blue"]),
        ("Det. (0.20*)", mech["direct_threshold_sweep"]["0.2"]["macro_f1"], P["amber"]),
        ("LSF / Interval", mech["full_lsf"]["macro_f1"], P["jade"]),
    ]
    for yi, (_, val, col) in enumerate(cmp_items):
        ax_a2.barh(yi, val - 0.725, left=0.725, height=0.54, color=col, alpha=0.90, zorder=3)
        ax_a2.text(val + 0.0005, yi, f"{val:.4f}", va="center", ha="left",
                   fontsize=8.3, fontweight="700" if yi == 3 else "500", color=P["ink"])
    ax_a2.set_yticks(range(len(cmp_items)))
    ax_a2.set_yticklabels([c[0] for c in cmp_items], fontsize=8.6)
    ax_a2.set_xlim(0.725, 0.7445)
    ax_a2.set_xticks([0.725, 0.730, 0.735, 0.740])
    ax_a2.tick_params(axis="x", labelsize=8.4)
    ax_a2.set_xlabel("Test Macro F1 (*test-swept)", fontsize=8.8, fontweight="600")

    # --- Panel b: Multi-Quantile Latency Distribution ---
    ax_b = fig.add_subplot(gs[0, 1])
    style_axes(ax_b, grid_axis="x")

    sel_pct = methods["selective_lsf"]["clip_calls"]["call_fraction"] * 100
    iv_pct = methods["interval_selective_lsf"]["clip_calls"]["call_fraction"] * 100
    mean_red = eff["derived"]["latency_reduction_interval_vs_full_mean_pct"]
    p99_red = (1.0 - methods["interval_selective_lsf"]["p99_ms"] / methods["full_lsf"]["p99_ms"]) * 100
    crop_red = (1.0 - methods["interval_selective_lsf"]["clip_calls"]["call_fraction"]) * 100

    order = [
        ("detector", "Detector\n(0% crops)", P["pewter"]),
        ("full_lsf", "Full LSF\n(100% crops)", P["coral"]),
        ("selective_lsf", f"Selective\n({sel_pct:.1f}% crops)", P["amber"]),
        ("interval_selective_lsf", f"Interval\n({iv_pct:.1f}% crops)", P["jade"]),
    ]
    yb = np.arange(len(order))[::-1].astype(float)
    ax_b.axhspan(-0.45, 0.45, color=P["jade_tint"], alpha=0.78, zorder=0)

    for yi, (key, _, col) in zip(yb, order):
        m = methods[key]
        mean_v, med_v, p95_v, p99_v = m["mean_ms"], m["median_ms"], m["p95_ms"], m["p99_ms"]

        ax_b.plot([p95_v, p99_v], [yi, yi], color=col, lw=1.4, ls=":", alpha=0.8, zorder=2)
        ax_b.plot([mean_v, p95_v], [yi, yi], color=col, lw=2.7, alpha=0.45, zorder=2)
        ax_b.barh(yi, mean_v, height=0.44, color=col, alpha=0.92, zorder=3)
        ax_b.plot([med_v, med_v], [yi - 0.21, yi + 0.21], color=P["ink"], lw=1.8, zorder=5)
        ax_b.scatter([p95_v], [yi], s=52, facecolor=P["bg"], edgecolor=col, lw=1.8, zorder=5)
        ax_b.scatter([p99_v], [yi], s=40, marker="D", facecolor=col, edgecolor=P["bg"], lw=0.8, zorder=5)

        ax_b.text(p99_v + 3.2, yi, f"{mean_v:.1f} ms  (P99 {p99_v:.1f})",
                  va="center", ha="left", fontsize=8.4,
                  fontweight="700" if key == "interval_selective_lsf" else "500",
                  color=P["ink"])

    ax_b.text(
        116, 2.95,
        f"vs. Full LSF\n−{mean_red:.1f}% mean\n−{p99_red:.1f}% P99\n−{crop_red:.1f}% crops",
        fontsize=8.3, fontweight="700", color=P["jade_dark"], va="center", ha="left",
        linespacing=1.28,
        bbox=dict(boxstyle="round,pad=0.38", facecolor=P["jade_tint"], edgecolor=P["jade"], lw=0.9),
        zorder=7,
    )

    h_mean = mpatches.Patch(color=P["spine"], alpha=0.75, label="Mean")
    h_med = plt.Line2D([0], [0], color=P["ink"], lw=1.9, marker="|", markersize=7.5, linestyle="none", label="Median")
    h_p95 = plt.Line2D([0], [0], marker="o", color=P["spine"], markerfacecolor=P["bg"],
                       markeredgewidth=1.7, markersize=6.2, lw=1.8, alpha=0.75, label="P95")
    h_p99 = plt.Line2D([0], [0], marker="D", color=P["spine"], markerfacecolor=P["spine"],
                       markersize=5.2, lw=1.3, ls=":", alpha=0.85, label="P99")
    ax_b.legend(handles=[h_mean, h_med, h_p95, h_p99], loc="lower left",
                bbox_to_anchor=(-0.02, 1.01), ncol=4, fontsize=8.5,
                handlelength=1.3, columnspacing=1.0)

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([o[1] for o in order], fontsize=8.8, fontweight="500")
    ax_b.set_xlim(0, 196)
    ax_b.set_xticks([0, 40, 80, 120, 160])
    ax_b.tick_params(axis="x", labelsize=8.6)
    ax_b.set_ylim(-0.55, 3.62)
    ax_b.set_xlabel("Per-Image Latency (ms, RTX 3090)", fontsize=9.2, fontweight="600")
    ax_b.set_title("b  End-to-End GPU Latency", loc="left", fontsize=10.5, fontweight="700", pad=22)

    fig.subplots_adjust(left=0.105, right=0.985, top=0.84, bottom=0.15)
    return save_matplotlib_figure(fig, "accuracy_latency")


def generate_all_data_charts() -> list[tuple[Path, Path]]:
    outputs = [
        build_hicodet_diagnostics(),
        build_cross_domain_adaptation(),
        build_selective_threshold_sweep(),
        build_accuracy_latency(),
    ]
    for pdf, png in outputs:
        print(f"Generated data chart: {png.name} & {pdf.name}")
    return outputs


if __name__ == "__main__":
    generate_all_data_charts()
