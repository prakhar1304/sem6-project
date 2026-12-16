"""train.py - fine-tune YOLOv8s on the D-Fire dataset (fire + smoke).

Hyperparameters follow Table 4.3 / 4.4 of the project report.

Usage:
    python train.py                       # YOLOv8s, 100 epochs
    python train.py --model yolov8n.pt --epochs 20 --fraction 0.25   # quick baseline (iteration 1)
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


def parse_args():
    ap = argparse.ArgumentParser(description="Train YOLOv8 for fire and smoke detection")
    ap.add_argument("--model", default="yolov8s.pt", help="pre-trained COCO checkpoint")
    ap.add_argument("--data", default="data/dfire.yaml")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="'0' for GPU 0, 'cpu' for CPU")
    ap.add_argument("--fraction", type=float, default=1.0, help="fraction of training set to use")
    ap.add_argument("--name", default="fire_detection_v1")
    ap.add_argument("--resume", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    model = YOLO(args.model)

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        fraction=args.fraction,
        name=args.name,
        resume=args.resume,
        # optimiser
        optimizer="SGD",
        lr0=0.01,
        lrf=0.01,            # final lr = lr0 * lrf = 0.0001
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        # augmentation (Table 4.3)
        mosaic=1.0,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        scale=0.5,
        translate=0.1,
        # misc
        iou=0.7,
        patience=30,
        plots=True,
        seed=42,
    )

    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    if best.exists():
        Path("weights").mkdir(exist_ok=True)
        shutil.copy(best, "weights/best.pt")
        print(f"Best weights copied to weights/best.pt (from {best})")


if __name__ == "__main__":
    main()
