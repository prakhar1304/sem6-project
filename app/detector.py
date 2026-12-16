"""Thin wrapper around a YOLOv8 model for fire and smoke detection."""
import os
import time

import cv2
from ultralytics import YOLO

# BGR colours for drawing
COLORS = {"Fire": (0, 69, 255), "Smoke": (160, 160, 160)}


class FireDetector:
    def __init__(self, weights, conf=0.5, iou=0.7, imgsz=640):
        if not os.path.exists(weights):
            raise FileNotFoundError(
                f"Model weights not found at '{weights}'. Train with `python train.py` "
                "or place best.pt in the weights/ folder.")
        self.model = YOLO(weights)
        self.names = self.model.names
        self.conf, self.iou, self.imgsz = conf, iou, imgsz
        self.last_inference_ms = 0.0

    def detect(self, frame):
        """Run inference on one BGR frame. Returns (annotated_frame, detections)."""
        t0 = time.perf_counter()
        res = self.model.predict(frame, conf=self.conf, iou=self.iou, imgsz=self.imgsz, verbose=False)[0]
        self.last_inference_ms = (time.perf_counter() - t0) * 1000

        dets = []
        out = frame.copy()
        for box, cls, conf in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(), res.boxes.conf.tolist()):
            label = self.names[int(cls)]
            x1, y1, x2, y2 = map(int, box)
            dets.append({"label": label, "conf": float(conf), "box": [x1, y1, x2, y2]})
            color = COLORS.get(label, (0, 255, 0))
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            text = f"{label} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(out, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), color, -1)
            cv2.putText(out, text, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        status = "FIRE / SMOKE DETECTED" if dets else "No fire detected"
        cv2.putText(out, f"{status} | {self.last_inference_ms:.0f} ms", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255) if dets else (0, 160, 0), 2)
        return out, dets

    @staticmethod
    def save_image(frame, src_path, out_dir="runs/detect"):
        os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(out_dir, "det_" + os.path.basename(str(src_path)))
        cv2.imwrite(out, frame)
        return out

    @staticmethod
    def video_writer(cap, src, out_path=None, out_dir="runs/detect"):
        os.makedirs(out_dir, exist_ok=True)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if out_path is None:
            name = f"webcam_{int(time.time())}.mp4" if isinstance(src, int) else "det_" + os.path.splitext(os.path.basename(src))[0] + ".mp4"
            out_path = os.path.join(out_dir, name)
        return cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
