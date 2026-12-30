#!/usr/bin/env python3
"""Train or fine-tune a YOLOv8n detector on a YOLO-format construction dataset."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hoi_compliance.detection.yolo import train_yolo_detector, evaluate_yolo_detector  # noqa: E402
from hoi_compliance.utils.io import save_json  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path, help="YOLO data.yaml from export_yolo_dataset.py")
    p.add_argument("--model", type=Path, default=None,
                   help="initial weights (default: yolov8n.pt from Ultralytics; use trained source weights for cross-domain fine-tuning)")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--freeze", type=int, default=None)
    p.add_argument("--fraction", type=float, default=None)
    p.add_argument("--device", default="0")
    p.add_argument("--eval-split", default=None, help="optional split to evaluate after training (e.g. val or test)")
    p.add_argument("--result-json", type=Path, default=None)
    args = p.parse_args()

    last_weights = train_yolo_detector(
        data_yaml=args.data, output_dir=args.output_dir, run_name=args.name,
        model_path=args.model, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        seed=args.seed, workers=args.workers, freeze=args.freeze, fraction=args.fraction,
        device=args.device,
    )
    out = {"weights": str(last_weights)}
    if args.eval_split:
        out["metrics"] = evaluate_yolo_detector(
            last_weights, args.data, split=args.eval_split, imgsz=args.imgsz,
            batch=args.batch, device=args.device, project=str(args.output_dir),
            name=f"{args.name}_eval_{args.eval_split}",
        )
    print(json.dumps(out, indent=2, ensure_ascii=False))
    if args.result_json:
        save_json(out, args.result_json)


if __name__ == "__main__":
    main()
