"""Convert public PPE datasets into a canonical annotation format and relation pairs."""
from __future__ import annotations

import collections
import json
import shutil
from pathlib import Path
from typing import Mapping, Sequence

from PIL import Image

from .schema import (
    GEAR_TO_RELATION,
    MERGED_CLASSES,
    NAME_MAP,
    STANDARD_CLASSES,
    box_center_inside,
    intersection_area,
    normalize_class_name,
    xywh_to_xyxy,
)


def load_francesco_coco(raw_dir: str | Path, splits: Sequence[str] = ("train", "valid", "test")) -> dict:
    """Load COCO-style construction-safety annotations with split subdirectories.

    Expected layout: ``raw_dir/<split>/_annotations.coco.json`` and images in
    ``raw_dir/<split>/`` (typical Roboflow export).
    """
    raw_dir = Path(raw_dir)
    out = {}
    for split in splits:
        coco_path = raw_dir / split / "_annotations.coco.json"
        if not coco_path.exists():
            alt = raw_dir / f"instances_{split}.json"
            if alt.exists():
                coco_path = alt
        data = json.loads(coco_path.read_text(encoding="utf-8"))
        cats = {str(c["id"]): str(c["name"]).lower() for c in data["categories"]}
        images, anns = [], []
        ann_id = 0
        for im in data["images"]:
            images.append({
                "id": im["id"],
                "file_name": f"{split}/{im['file_name']}",
                "width": im["width"],
                "height": im["height"],
            })
        for a in data["annotations"]:
            cname = normalize_class_name(cats.get(str(a["category_id"]), ""))
            if cname not in STANDARD_CLASSES:
                continue
            x, y, w, h = [float(v) for v in a["bbox"]]
            anns.append({
                "id": ann_id,
                "image_id": a["image_id"],
                "category_id": cname,
                "bbox": [x, y, w, h],
                "area": w * h,
                "iscrowd": int(a.get("iscrowd", 0)),
            })
            ann_id += 1
        out[split] = {
            "images": images,
            "annotations": anns,
            "categories": [{"id": n, "name": n} for n in STANDARD_CLASSES],
            "root_dir": str(raw_dir),
        }
    return out


def load_yolo_dataset(
    raw_dir: str | Path,
    split_dirs: Mapping[str, str] | None = None,
    class_names: Sequence[str] | None = None,
    splits: Sequence[str] = ("train", "valid", "test"),
) -> dict:
    """Load a YOLO-format dataset into the canonical COCO-like structure."""
    raw_dir = Path(raw_dir)
    split_dirs = dict(split_dirs or {s: s for s in splits})
    class_names = list(class_names or STANDARD_CLASSES)
    out = {}
    for split in splits:
        base = raw_dir / split_dirs.get(split, split)
        img_dir = base / "images" if (base / "images").exists() else base
        lbl_dir = base / "labels" if (base / "labels").exists() else base
        images, anns = [], []
        img_paths = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        for i, img_path in enumerate(img_paths):
            with Image.open(img_path) as im:
                w, h = im.size
            images.append({
                "id": i,
                "file_name": str(img_path.relative_to(raw_dir)),
                "width": w,
                "height": h,
            })
            lbl_path = lbl_dir / (img_path.stem + ".txt")
            if not lbl_path.exists():
                continue
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                cid = int(float(parts[0]))
                if cid < 0 or cid >= len(class_names):
                    continue
                cname = normalize_class_name(class_names[cid])
                if cname not in STANDARD_CLASSES:
                    continue
                cx, cy, bw, bh = map(float, parts[1:])
                if cname == "person":
                    pass
                # convert normalized center-width-height to xywh pixels
                x = (cx - bw / 2.0) * w
                y = (cy - bh / 2.0) * h
                bw_px, bh_px = bw * w, bh * h
                anns.append({
                    "id": len(anns),
                    "image_id": i,
                    "category_id": cname,
                    "bbox": [x, y, bw_px, bh_px],
                    "area": bw_px * bh_px,
                    "iscrowd": 0,
                })
        present = [n for n in STANDARD_CLASSES if any(a["category_id"] == n for a in anns)]
        out[split] = {
            "images": images,
            "annotations": anns,
            "categories": [{"id": n, "name": n} for n in (present or STANDARD_CLASSES)],
            "root_dir": str(raw_dir),
        }
    return out


def build_relation_pairs(split_data: dict, split: str, min_overlap: float = 0.3) -> tuple[list[dict], dict]:
    """Derive four-class person-equipment relation pairs from box annotations.

    ``no_helmet`` / ``no_vest`` annotate the visibly uncovered head/torso region;
    the relation label is derived from these existing region annotations plus the
    geometric association rule. It is not a manually verified HOI annotation.
    """
    img_map = {im["id"]: im for im in split_data["images"]}
    by_img: dict[int, list[dict]] = collections.defaultdict(list)
    for a in split_data["annotations"]:
        by_img[a["image_id"]].append(a)
    pairs = []
    stats = collections.Counter()
    for iid, im in img_map.items():
        anns = by_img.get(iid, [])
        persons = [a for a in anns if a["category_id"] == "person"]
        gears = [a for a in anns if a["category_id"] in GEAR_TO_RELATION]
        stats["images"] += 1
        stats["persons"] += len(persons)
        for g in gears:
            gbox = xywh_to_xyxy(g["bbox"])
            garea = max(float(g["bbox"][2]) * float(g["bbox"][3]), 1e-9)
            best_p = None
            best_ratio = 0.0
            best_inside = False
            for p in persons:
                pbox = xywh_to_xyxy(p["bbox"])
                ratio = intersection_area(gbox, pbox) / garea
                inside = box_center_inside(gbox, pbox)
                if (inside, ratio) > (best_inside, best_ratio):
                    best_p, best_ratio, best_inside = p, ratio, inside
            if best_p is None or not (best_inside or best_ratio >= min_overlap):
                stats["unattached_" + g["category_id"]] += 1
                continue
            stats["pairs"] += 1
            rel = GEAR_TO_RELATION[g["category_id"]]
            stats["rel_" + rel] += 1
            pairs.append({
                "image_id": f"{split}/{im['file_name']}",
                "file_name": im["file_name"],
                "split": split,
                "person_box": xywh_to_xyxy(best_p["bbox"]),
                "gear_box": gbox,
                "gear_class": g["category_id"],
                "relation": rel,
                "pair_overlap": round(best_ratio, 4),
                "center_inside": bool(best_inside),
            })
    return pairs, dict(stats)


def prepare_construction_dataset(
    source: str,
    raw_dir: str | Path,
    output_dir: str | Path,
    split_dirs: Mapping[str, str] | None = None,
    class_names: Sequence[str] | None = None,
) -> dict:
    """Load a source, build pairs for all splits, and write processed files."""
    source = source.lower()
    if source == "francesco":
        splits = load_francesco_coco(raw_dir)
    elif source in {"vincent", "hiennguyen", "yolo"}:
        if source == "vincent":
            # Default class order used by the public PPE dataset export.
            names = class_names or ["helmet", "no_helmet", "no_vest", "person", "vest"]
        else:
            names = class_names
        splits = load_yolo_dataset(raw_dir, split_dirs=split_dirs, class_names=names)
    else:
        raise ValueError(f"unsupported source: {source}")

    out_dir = Path(output_dir) / source
    out_dir.mkdir(parents=True, exist_ok=True)
    stats: dict[str, dict] = {}
    for split, data in splits.items():
        root_dir = data.pop("root_dir", str(raw_dir))
        (out_dir / f"instances_{split}.json").write_text(
            json.dumps(data, ensure_ascii=False), encoding="utf-8"
        )
        pairs, st = build_relation_pairs(data, split)
        st["root_dir"] = str(root_dir)
        stats[split] = st
        with open(out_dir / f"pairs_{split}.jsonl", "w", encoding="utf-8") as f:
            for p in pairs:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return stats


def export_yolo_dataset(
    processed_dir: str | Path,
    variant: str,
    out_dir: str | Path,
    copy_images: bool = False,
) -> Path:
    """Export processed construction annotations to YOLO detection format."""
    processed_dir = Path(processed_dir)
    out_dir = Path(out_dir)
    stats_path = processed_dir / "stats.json"
    if not stats_path.exists():
        raise FileNotFoundError(stats_path)
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    root_dir = Path(next(iter(stats.values()))["root_dir"]) if stats else Path(".")
    names = STANDARD_CLASSES if variant == "five_class" else MERGED_CLASSES if variant == "three_region" else None
    if names is None:
        raise ValueError("variant must be 'five_class' or 'three_region'")
    name_to_id = {n: i for i, n in enumerate(names)}

    def map_class(cat: str) -> str | None:
        if cat == "person":
            return "person"
        if variant == "five_class":
            return cat if cat in name_to_id else None
        if cat in ("helmet", "no_helmet"):
            return "head"
        if cat in ("vest", "no_vest"):
            return "torso"
        return None

    split_alias = {"train": "train", "valid": "val", "test": "test"}
    for split, alias in split_alias.items():
        inst = processed_dir / f"instances_{split}.json"
        if not inst.exists():
            continue
        data = json.loads(inst.read_text(encoding="utf-8"))
        img_by_id = {im["id"]: im for im in data["images"]}
        by_img = {iid: [] for iid in img_by_id}
        for a in data["annotations"]:
            cname = map_class(a["category_id"])
            if cname is None:
                continue
            by_img[a["image_id"]].append((name_to_id[cname], a["bbox"]))
        img_dir = out_dir / alias / "images"
        lbl_dir = out_dir / alias / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for iid, im in img_by_id.items():
            src_img = root_dir / im["file_name"]
            dst_img = img_dir / src_img.name
            if not dst_img.exists():
                if copy_images:
                    shutil.copy2(src_img, dst_img)
                else:
                    try:
                        dst_img.symlink_to(src_img.resolve())
                    except OSError:
                        shutil.copy2(src_img, dst_img)
            w, h = float(im["width"]), float(im["height"])
            lines = []
            for cid, (x, y, bw, bh) in by_img[iid]:
                cx, cy = (x + bw / 2.0) / w, (y + bh / 2.0) / h
                lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f}")
            (lbl_dir / f"{src_img.stem}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
            )
    yaml_text = (
        f"path: {out_dir.resolve()}\n"
        "train: train/images\n"
        "val: val/images\n"
        "test: test/images\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names))
    )
    (out_dir / "data.yaml").write_text(yaml_text, encoding="utf-8")
    return out_dir / "data.yaml"


def load_pair_ground_truth(processed_dir: str | Path, split: str) -> tuple[list[str], list[list[dict]]]:
    """Load ordered image paths and GT relation pairs for a processed split."""
    processed_dir = Path(processed_dir)
    stats = json.loads((processed_dir / "stats.json").read_text(encoding="utf-8"))
    root = Path(stats[split]["root_dir"])
    gt_by_name: dict[str, list[dict]] = collections.defaultdict(list)
    order: list[str] = []
    for line in (processed_dir / f"pairs_{split}.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        fn = r["file_name"]
        if fn not in gt_by_name:
            order.append(fn)
        gt_by_name[fn].append({
            "person_box": r["person_box"],
            "gear_box": r["gear_box"],
            "relation": r["relation"],
        })
    return [str(root / f) for f in order], [gt_by_name[f] for f in order]


def find_near_duplicate_groups(
    image_names: Sequence[str],
    duplicate_pairs: Sequence[dict | tuple[str, str]] = (),
) -> dict[str, int]:
    """Union-find grouping of image names connected by strong near-duplicate pairs."""
    names = sorted(set(image_names))
    parent = {n: n for n in names}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for p in duplicate_pairs:
        if isinstance(p, dict):
            a, b = Path(str(p.get("a", ""))).name, Path(str(p.get("b", ""))).name
        else:
            a, b = Path(p[0]).name, Path(p[1]).name
        if a in parent and b in parent:
            union(a, b)
    groups: dict[str, list[str]] = collections.defaultdict(list)
    for n in names:
        groups[find(n)].append(n)
    group_id: dict[str, int] = {}
    for gid, (_, members) in enumerate(sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[1][0]))):
        for n in members:
            group_id[n] = gid
    return group_id
