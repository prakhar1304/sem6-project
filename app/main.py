"""Flask web dashboard: live webcam/CCTV feed, image and video upload, alert log.

Run from the project root:  python -m app.main   ->  http://localhost:5000
"""
import os
import threading
import time
import uuid

import cv2
from flask import Flask, Response, jsonify, render_template, request, url_for

from . import config
from .alerts import AlertManager
from .detector import FireDetector

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_MB * 1024 * 1024

detector = FireDetector(config.MODEL_PATH, conf=config.CONF_THRESHOLD, iou=config.IOU_THRESHOLD)
alerts = AlertManager()

state = {"live": False, "fps": 0.0, "last_dets": [], "frames": 0}
_cam_lock = threading.Lock()


def generate_frames():
    with _cam_lock:
        cap = cv2.VideoCapture(config.CAMERA_SOURCE)
        if not cap.isOpened():
            return
        state["live"] = True
        t_last = time.time()
        try:
            while state["live"]:
                ok, frame = cap.read()
                if not ok:
                    break
                annotated, dets = detector.detect(frame)
                state["last_dets"] = dets
                state["frames"] += 1
                now = time.time()
                state["fps"] = 0.9 * state["fps"] + 0.1 * (1.0 / max(now - t_last, 1e-6))
                t_last = now
                alerts.handle(dets, annotated, source=f"camera {config.CAMERA_SOURCE}")
                ok, buf = cv2.imencode(".jpg", annotated)
                if ok:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
        finally:
            cap.release()
            state["live"] = False


@app.route("/")
def index():
    return render_template("index.html", conf=config.CONF_THRESHOLD, alert_enabled=config.ALERT_ENABLED,
                           classes=list(detector.names.values()))


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/stop", methods=["POST"])
def stop():
    state["live"] = False
    return jsonify(ok=True)


@app.route("/status")
def status():
    return jsonify(live=state["live"], fps=round(state["fps"], 1),
                   inference_ms=round(detector.last_inference_ms, 1),
                   detections=state["last_dets"], events=alerts.recent)


@app.route("/detect", methods=["POST"])
def detect_upload():
    f = request.files.get("file")
    if not f or not f.filename:
        return jsonify(error="No file uploaded"), 400
    ext = os.path.splitext(f.filename)[1].lower()
    if ext not in config.ALLOWED_IMAGE | config.ALLOWED_VIDEO:
        return jsonify(error=f"Unsupported file type {ext}"), 400

    uid = uuid.uuid4().hex[:10]
    src = os.path.join(config.UPLOAD_DIR, uid + ext)
    f.save(src)

    if ext in config.ALLOWED_IMAGE:
        frame = cv2.imread(src)
        annotated, dets = detector.detect(frame)
        out_name = uid + ".jpg"
        cv2.imwrite(os.path.join(config.OUTPUT_DIR, out_name), annotated)
        alerts.handle(dets, annotated, source=f"upload {f.filename}")
        return jsonify(type="image", url=url_for("static", filename=f"outputs/{out_name}"),
                       detections=dets, inference_ms=round(detector.last_inference_ms, 1))

    # video: annotate every frame, keep a summary
    cap = cv2.VideoCapture(src)
    out_name = uid + ".mp4"
    writer = FireDetector.video_writer(cap, src, out_path=os.path.join(config.OUTPUT_DIR, out_name))
    frames = hits = 0
    counts = {}
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        annotated, dets = detector.detect(frame)
        writer.write(annotated)
        frames += 1
        if dets:
            hits += 1
            for d in dets:
                counts[d["label"]] = counts.get(d["label"], 0) + 1
            alerts.handle(dets, annotated, source=f"upload {f.filename}")
    cap.release()
    writer.release()
    return jsonify(type="video", url=url_for("static", filename=f"outputs/{out_name}"),
                   frames=frames, frames_with_detection=hits, counts=counts)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
