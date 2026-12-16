"""evaluate.py - evaluate trained weights on the D-Fire test split.

Prints precision, recall, F1, mAP@0.5 and mAP@0.5:0.95 per class and overall,
and writes them to runs/eval/metrics.json. The confusion matrix image is saved
by Ultralytics in the same run folder.

Usage: python evaluate.py --weights weights/best.pt --split test
"""
import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def f1(p, r):
    return 2 * p * r / (p + r) if (p + r) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/best.pt")
    ap.add_argument("--data", default="data/dfire.yaml")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.7)
    args = ap.parse_args()

    model = YOLO(args.weights)
    m = model.val(data=args.data, split=args.split, imgsz=args.imgsz, conf=args.conf,
                  iou=args.iou, plots=True, project="runs", name="eval", exist_ok=True)

    names = model.names
    out = {"per_class": {}, "overall": {}}
    for i, c in enumerate(m.box.ap_class_index):
        p, r, ap50, ap = m.box.class_result(i)
        out["per_class"][names[int(c)]] = {
            "precision": round(float(p), 3), "recall": round(float(r), 3), "f1": round(f1(p, r), 3),
            "mAP50": round(float(ap50), 3), "mAP50_95": round(float(ap), 3)}
    mp, mr = float(m.box.mp), float(m.box.mr)
    out["overall"] = {"precision": round(mp, 3), "recall": round(mr, 3), "f1": round(f1(mp, mr), 3),
                      "mAP50": round(float(m.box.map50), 3), "mAP50_95": round(float(m.box.map), 3),
                      "inference_ms_per_img": round(float(m.speed["inference"]), 2)}

    print(f"\n{'class':<10}{'P':>8}{'R':>8}{'F1':>8}{'mAP50':>8}{'mAP50-95':>10}")
    for k, v in list(out["per_class"].items()) + [("all", out["overall"])]:
        print(f"{k:<10}{v['precision']:>8}{v['recall']:>8}{v['f1']:>8}{v['mAP50']:>8}{v['mAP50_95']:>10}")

    dst = Path("runs/eval/metrics.json")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {dst}")


if __name__ == "__main__":
    main()
