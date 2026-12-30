#!/usr/bin/env python3
"""Lightweight CPU release-consistency verifier for HOI-Compliance.

Checks:
1. Local file links and image paths in README.md, README.zh-CN.md, and docs/*.md.
2. Required visual assets and readable compiled paper PDF.
3. All JSON files under results/ parse cleanly.
4. Core experimental metrics in README.md and README.zh-CN.md match results/*.json
   and agree across both languages.
5. No accidental local absolute paths or tracked model weight files.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_ASSETS = [
    "assets/figures/hero_banner.png",
    "assets/figures/framework.png",
    "assets/figures/lsf_pipeline.png",
    "assets/figures/hicodet_diagnostics.png",
    "assets/figures/cross_domain_adaptation.png",
    "assets/figures/selective_threshold_sweep.png",
    "assets/figures/accuracy_latency.png",
    "assets/figures/qualitative_cases.png",
    "paper/HOI-Compliance.pdf",
    "paper/main.tex",
]

WEIGHT_EXTENSIONS = {".pt", ".pth", ".ckpt", ".onnx", ".safetensors"}
ABS_PATH_PATTERNS = [
    re.compile(r"/home/[A-Za-z0-9_.-]+/"),
    re.compile(r"/Users/[A-Za-z0-9_.-]+/"),
    re.compile(r"[A-Za-z]:\\\\Users\\\\"),
]


def check_markdown_links(md_files: list[Path], errors: list[str]) -> None:
    link_re = re.compile(r"!?(?:\[[^\]]*\])\(([^)]+)\)")
    img_re = re.compile(r'<img[^>]+src="([^"]+)"')
    href_re = re.compile(r'<a[^>]+href="([^"]+)"')
    for md in md_files:
        text = md.read_text(encoding="utf-8")
        targets = link_re.findall(text) + img_re.findall(text) + href_re.findall(text)
        for raw in targets:
            target = raw.strip().split()[0]
            if not target or target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            path_part = target.split("#", 1)[0]
            if not path_part:
                continue
            resolved = (md.parent / path_part).resolve()
            if not resolved.exists():
                errors.append(f"Broken local link in {md.relative_to(ROOT)}: {target}")


def check_assets_and_pdf(errors: list[str]) -> None:
    for rel in REQUIRED_ASSETS:
        p = ROOT / rel
        if not p.exists() or p.stat().st_size == 0:
            errors.append(f"Missing or empty required artifact: {rel}")
    pdf_path = ROOT / "paper/HOI-Compliance.pdf"
    if pdf_path.exists():
        header = pdf_path.read_bytes()[:5]
        if header != b"%PDF-":
            errors.append("paper/HOI-Compliance.pdf does not have a valid %PDF- header")


def check_results_and_readme_sync(errors: list[str]) -> None:
    results_dir = ROOT / "results"
    parsed: dict[str, dict] = {}
    for jp in sorted(results_dir.rglob("*.json")):
        try:
            parsed[str(jp.relative_to(ROOT))] = json.loads(jp.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"Invalid JSON in {jp.relative_to(ROOT)}: {exc}")

    if not parsed:
        errors.append("No JSON files found under results/")
        return

    hico = parsed["results/benchmarks/hicodet_reproduction.json"]["models"]
    lsf = parsed["results/ablations/learned_state_fusion.json"]["splits"]
    lat = parsed["results/efficiency/selective_inference.json"]["methods"]

    expected_tokens = [
        f"{hico['upt_r50']['full_map'] * 100:.2f}",
        f"{hico['pvic_r50']['full_map'] * 100:.2f}",
        f"{lsf['valid']['unified_baselines']['detector_only']['macro_f1']:.4f}",
        f"{lsf['valid']['unified_baselines']['cross_fitted_lsf']['macro_f1']:.4f}",
        f"{lsf['test']['unified_baselines']['detector_only']['macro_f1']:.4f}",
        f"{lsf['test']['unified_baselines']['cross_fitted_lsf']['macro_f1']:.4f}",
        f"{lat['detector']['mean_ms']:.2f}",
        f"{lat['full_lsf']['mean_ms']:.2f}",
        f"{lat['interval_selective_lsf']['mean_ms']:.2f}",
        f"{lat['interval_selective_lsf']['p99_ms']:.2f}",
        "474",
        "129",
        "72.8%",
        "41.8%",
        "54.2%",
        "0.808",
        "0.634",
        "0.650",
    ]

    for readme_name in ["README.md", "README.zh-CN.md"]:
        text = (ROOT / readme_name).read_text(encoding="utf-8")
        for token in expected_tokens:
            if token not in text:
                errors.append(f"Metric token '{token}' missing from {readme_name}")


def check_hygiene(errors: list[str]) -> None:
    try:
        tracked = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines()
    except Exception:
        tracked = [str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.parts]

    for rel in tracked:
        p = ROOT / rel
        if p.suffix.lower() in WEIGHT_EXTENSIONS:
            errors.append(f"Tracked model weight file detected: {rel}")
        if p.suffix.lower() in {".md", ".tex", ".yml", ".yaml", ".toml", ".cff"} and p.exists():
            text = p.read_text(encoding="utf-8", errors="ignore")
            for pat in ABS_PATH_PATTERNS:
                if pat.search(text):
                    errors.append(f"Local absolute path pattern ({pat.pattern}) found in {rel}")


def main() -> int:
    errors: list[str] = []
    md_files = [ROOT / "README.md", ROOT / "README.zh-CN.md"] + sorted((ROOT / "docs").glob("*.md"))
    check_markdown_links(md_files, errors)
    check_assets_and_pdf(errors)
    check_results_and_readme_sync(errors)
    check_hygiene(errors)

    if errors:
        print("Release consistency check FAILED:")
        for e in errors:
            print(f"  - {e}")
        return 1
    print("Release consistency check PASSED (links, assets, PDF, JSON results, EN/ZH sync, hygiene).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
