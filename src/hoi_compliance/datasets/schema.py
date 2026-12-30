"""Label schema and geometry helpers for construction compliance relations."""
from __future__ import annotations

from typing import Iterable, Sequence

STANDARD_CLASSES = ["person", "helmet", "no_helmet", "vest", "no_vest"]
MERGED_CLASSES = ["person", "head", "torso"]

RELATIONS = ["wear_helmet", "not_wear_helmet", "wear_vest", "not_wear_vest"]
HEAD_RELATIONS = {"wear_helmet", "not_wear_helmet"}
TORSO_RELATIONS = {"wear_vest", "not_wear_vest"}

# Mapping from canonical class names to relation names.
GEAR_TO_RELATION = {
    "helmet": "wear_helmet",
    "no_helmet": "not_wear_helmet",
    "vest": "wear_vest",
    "no_vest": "not_wear_vest",
}

# Common aliases from Roboflow / PPE exports.
NAME_MAP = {
    "person": "person",
    "helmet": "helmet",
    "hardhat": "helmet",
    "no-helmet": "no_helmet",
    "no_helmet": "no_helmet",
    "no-hardhat": "no_helmet",
    "vest": "vest",
    "safety vest": "vest",
    "safety_vest": "vest",
    "no-vest": "no_vest",
    "no_vest": "no_vest",
    "no-safety vest": "no_vest",
    "no-safety-vest": "no_vest",
    "gloves": "gloves",
    "no-gloves": "no_gloves",
    "goggles": "goggles",
    "no-goggles": "no_goggles",
    "boots": "boots",
    "mask": "mask",
}


def normalize_class_name(name: str) -> str | None:
    key = str(name).strip().lower()
    return NAME_MAP.get(key)


def xywh_to_xyxy(box: Sequence[float]) -> list[float]:
    x, y, w, h = [float(v) for v in box]
    return [x, y, x + w, y + h]


def box_area(box: Sequence[float]) -> float:
    return max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))


def intersection_area(a: Sequence[float], b: Sequence[float]) -> float:
    x1, y1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    x2, y2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    inter = intersection_area(a, b)
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0 else 0.0


def box_center_inside(box: Sequence[float], container: Sequence[float]) -> bool:
    cx = (float(box[0]) + float(box[2])) / 2.0
    cy = (float(box[1]) + float(box[3])) / 2.0
    return float(container[0]) <= cx <= float(container[2]) and float(container[1]) <= cy <= float(container[3])


def assign_person(
    gear_box: Sequence[float],
    person_boxes: Sequence[Sequence[float]],
    min_overlap: float = 0.3,
) -> int | None:
    """Associate an equipment box with the best person box.

    The rule follows the benchmark construction protocol: prefer a person whose
    box contains the equipment center, otherwise use the largest fraction of the
    equipment box covered by a person (at least ``min_overlap``).
    """
    if len(person_boxes) == 0:
        return None
    ga = max(box_area(gear_box), 1e-9)
    best_idx: int | None = None
    best_key = (False, 0.0)
    for idx, pb in enumerate(person_boxes):
        inter = intersection_area(gear_box, pb)
        key = (box_center_inside(gear_box, pb), inter / ga)
        if key > best_key:
            best_idx, best_key = idx, key
    if best_idx is None or not (best_key[0] or best_key[1] >= min_overlap):
        return None
    return best_idx


def relation_group(relation_or_class: str) -> str:
    if relation_or_class in HEAD_RELATIONS or relation_or_class in ("helmet", "no_helmet", "head"):
        return "head"
    if relation_or_class in TORSO_RELATIONS or relation_or_class in ("vest", "no_vest", "torso"):
        return "torso"
    raise ValueError(f"unknown relation/class: {relation_or_class}")


def relation_for_class(class_name: str) -> str | None:
    return GEAR_TO_RELATION.get(class_name)


def canonicalize_categories(categories: Iterable[dict]) -> dict:
    return {str(c["id"]): str(c["name"]) for c in categories}
