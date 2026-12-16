"""detect.py - run fire/smoke detection from the command line.

Examples:
    python detect.py --source samples/fire.jpg
    python detect.py --source samples/warehouse.mp4 --save
    python detect.py --source 0 --show            # webcam
"""
import argparse
import time

import cv2

from app.detector import FireDetector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/best.pt")
    ap.add_argument("--source", required=True, help="image, video, folder, webcam index or stream URL")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--show", action="store_true", help="display annotated frames")
    ap.add_argument("--save", action="store_true", help="save annotated output to runs/detect")
    args = ap.parse_args()

    det = FireDetector(args.weights, conf=args.conf, iou=args.iou)
    source = int(args.source) if args.source.isdigit() else args.source

    if isinstance(source, str) and source.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
        frame = cv2.imread(source)
        annotated, dets = det.detect(frame)
        for d in dets:
            print(f"{d['label']:<6} conf={d['conf']:.2f} box={d['box']}")
        if not dets:
            print("No fire or smoke detected.")
        if args.save:
            out = det.save_image(annotated, source)
            print(f"Saved {out}")
        if args.show:
            cv2.imshow("Fire Detection", annotated)
            cv2.waitKey(0)
        return

    cap = cv2.VideoCapture(source)
    writer = None
    frames, t0 = 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        annotated, dets = det.detect(frame)
        frames += 1
        if dets:
            print(f"[frame {frames}] " + ", ".join(f"{d['label']}:{d['conf']:.2f}" for d in dets))
        if args.save:
            if writer is None:
                writer = det.video_writer(cap, source)
            writer.write(annotated)
        if args.show:
            cv2.imshow("Fire Detection", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    dt = time.time() - t0
    if frames:
        print(f"{frames} frames in {dt:.1f}s ({frames / dt:.1f} FPS)")


if __name__ == "__main__":
    main()
