"""YOLOv8n adapter for five-class PPE detection and candidate extraction."""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from ..datasets.schema import assign_person, relation_group

DEFAULT_YOLO_CLASSES = ["person", "helmet", "no_helmet", "vest", "no_vest"]
DIRECT_MAP = {
    "helmet": "wear_helmet",
    "no_helmet": "not_wear_helmet",
    "vest": "wear_vest",
    "no_vest": "not_wear_vest",
}


def parse_yolo_result(result) -> list[dict]:
    """Convert one Ultralytics result object into person-equipment candidates."""
    if result.boxes is None or len(result.boxes) == 0:
        return []
    boxes = result.boxes.xyxy.cpu().numpy()
    cls = result.boxes.cls.cpu().numpy().astype(int)
    confs = result.boxes.conf.cpu().numpy()
    names = result.names
    person_boxes = [boxes[i] for i in range(len(cls)) if names[int(cls[i])] == "person"]
    cands = []
    for i in range(len(cls)):
        name = names[int(cls[i])]
        rel = DIRECT_MAP.get(name)
        if rel is None:
            continue
        p = assign_person(boxes[i], person_boxes)
        if p is None:
            continue
        cands.append({
            "group": relation_group(rel),
            "person_box": np.asarray(person_boxes[p], dtype=np.float32),
            "gear_box": np.asarray(boxes[i], dtype=np.float32),
            "relation": rel,
            "score": float(confs[i]),
            "det_conf": float(confs[i]),
        })
    return cands


def predict_detection_candidates(
    model,
    paths: Sequence[str | Path],
    conf_min: float = 0.05,
    imgsz: int = 640,
    device: str | int | None = None,
    batch_size: int = 32,
    verbose: bool = False,
) -> list[list[dict]]:
    """Run a loaded Ultralytics model on image paths in chunks."""
    paths = [str(p) for p in paths]
    out: list[list[dict]] = []
    for start in range(0, len(paths), batch_size):
        chunk = paths[start:start + batch_size]
        kwargs = {"conf": conf_min, "imgsz": imgsz, "verbose": verbose}
        if device is not None:
            kwargs["device"] = device
        results = model.predict(chunk, **kwargs)
        for res in results:
            out.append(parse_yolo_result(res))
    return out


def train_yolo_detector(
    data_yaml: str | Path,
    output_dir: str | Path,
    run_name: str,
    model_path: str | Path | None = None,
    epochs: int = 40,
    imgsz: int = 640,
    batch: int = 16,
    seed: int = 0,
    workers: int = 4,
    freeze: int | None = None,
    fraction: float | None = None,
    device: str = "0",
) -> Path:
    """Train or lightly fine-tune a YOLO detector with Ultralytics."""
    from ultralytics import YOLO

    model_arg = str(model_path) if model_path else "yolov8n.pt"
    model = YOLO(model_arg)
    kwargs = dict(
        data=str(data_yaml), epochs=int(epochs), imgsz=int(imgsz), batch=int(batch),
        seed=int(seed), workers=int(workers), project=str(output_dir), name=run_name,
        exist_ok=True, device=str(device), plots=False, verbose=False, deterministic=True,
    )
    if freeze is not None:
        kwargs["freeze"] = int(freeze)
    if fraction is not None:
        kwargs["fraction"] = float(fraction)
    model.train(**kwargs)
    return Path(output_dir) / run_name / "weights/last.pt"


def evaluate_yolo_detector(
    model_path: str | Path,
    data_yaml: str | Path,
    split: str = "val",
    imgsz: int = 640,
    batch: int = 16,
    device: str = "0",
    project: str | Path | None = None,
    name: str = "eval",
) -> dict:
    """Evaluate detector mAP50 / mAP50-95 and per-class AP."""
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    kwargs = dict(
        data=str(data_yaml), split=split, imgsz=int(imgsz), batch=int(batch),
        device=str(device), plots=False, verbose=False, exist_ok=True, name=name,
    )
    if project is not None:
        kwargs["project"] = str(project)
    metrics = model.val(**kwargs)
    per_class = {}
    for i, nm in model.names.items():
        try:
            per_class[str(nm)] = {"AP50": float(metrics.box.ap50[i]), "AP50_95": float(metrics.box.ap[i])}
        except Exception:
            pass
    return {
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "per_class": per_class,
    }
