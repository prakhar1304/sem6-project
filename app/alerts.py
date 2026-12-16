"""E-mail alerts and CSV event log, with a cooldown so one fire does not flood the inbox."""
import csv
import os
import smtplib
import threading
import time
from datetime import datetime
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

import cv2

from . import config


class AlertManager:
    def __init__(self):
        self._last_alert = 0.0
        self._lock = threading.Lock()
        self.log_path = os.path.join(config.LOG_DIR, "events.csv")
        if not os.path.exists(self.log_path):
            with open(self.log_path, "w", newline="") as f:
                csv.writer(f).writerow(["timestamp", "source", "labels", "max_conf", "alert_sent"])
        self.recent = []  # last events shown on the dashboard

    def handle(self, detections, frame, source="camera"):
        """Log a detection event and send an e-mail if the cooldown has passed."""
        if not detections:
            return False
        labels = sorted({d["label"] for d in detections})
        max_conf = max(d["conf"] for d in detections)
        sent = False
        with self._lock:
            now = time.time()
            if now - self._last_alert >= config.ALERT_COOLDOWN_SEC:
                self._last_alert = now
                sent = config.ALERT_ENABLED
                if sent:
                    ok, jpg = cv2.imencode(".jpg", frame)
                    threading.Thread(target=self._send_email, args=(labels, max_conf, source, jpg.tobytes() if ok else None),
                                     daemon=True).start()
                self._log(labels, max_conf, source, sent)
        return sent

    def _log(self, labels, max_conf, source, sent):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.log_path, "a", newline="") as f:
            csv.writer(f).writerow([ts, source, "+".join(labels), f"{max_conf:.2f}", sent])
        self.recent.insert(0, {"time": ts, "source": source, "labels": ", ".join(labels),
                               "conf": round(max_conf, 2), "alert": sent})
        del self.recent[20:]

    def _send_email(self, labels, max_conf, source, jpg_bytes):
        if not (config.SMTP_USER and config.SMTP_PASSWORD and config.ALERT_TO):
            print("[alert] SMTP not configured; skipping e-mail")
            return
        msg = MIMEMultipart()
        msg["Subject"] = f"FIRE ALERT: {', '.join(labels)} detected ({max_conf:.0%})"
        msg["From"] = config.SMTP_USER
        msg["To"] = ", ".join(config.ALERT_TO)
        body = (f"{', '.join(labels)} detected on {source} at {datetime.now():%d %b %Y %H:%M:%S} "
                f"with confidence {max_conf:.2f}.\n\nPlease verify immediately.")
        msg.attach(MIMEText(body))
        if jpg_bytes:
            msg.attach(MIMEImage(jpg_bytes, name="snapshot.jpg"))
        try:
            with smtplib.SMTP(config.SMTP_HOST, config.SMTP_PORT, timeout=15) as s:
                s.starttls()
                s.login(config.SMTP_USER, config.SMTP_PASSWORD)
                s.send_message(msg)
            print(f"[alert] e-mail sent to {msg['To']}")
        except Exception as e:  # never let an e-mail failure stop detection
            print(f"[alert] e-mail failed: {e}")
