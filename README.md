<div align="center">

# 🔥 FireWatch

### AI/ML-Based Fire and Smoke Detection System using YOLOv8

Real-time **fire and smoke detection** from CCTV, webcam, video and images. A **YOLOv8s** model fine-tuned on the **D-Fire** dataset feeds a **Flask dashboard**, which draws the detections, keeps an event log and sends **e-mail alerts with a snapshot**.

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="YOLOv8" src="https://img.shields.io/badge/YOLOv8-Ultralytics-111F68?style=flat-square">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white">
  <img alt="OpenCV" src="https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=flat-square&logo=opencv&logoColor=white">
  <img alt="Flask" src="https://img.shields.io/badge/Flask-3-000000?style=flat-square&logo=flask&logoColor=white">
  <img alt="Colab" src="https://img.shields.io/badge/Trained_on-Colab_T4-F9AB00?style=flat-square&logo=googlecolab&logoColor=white">
</p>

<p>
  <a href="docs/report/Fire_Smoke_Detection_YOLOv8_Report.pdf"><img alt="Read the report" src="https://img.shields.io/badge/📘_Read_the-Project_Report_(PDF)-1f4e79?style=for-the-badge"></a>
  <a href="notebooks/train_colab.ipynb"><img alt="Colab notebook" src="https://img.shields.io/badge/📓_Training-Colab_Notebook-F9AB00?style=for-the-badge"></a>
</p>

**[Results](#-results)** · **[How it works](#-how-it-works)** · **[Features](#-features)** · **[Run locally](#-run-it-locally)** · **[Training](#-training)** · **[Project report](#-project-report)** · **[Structure](#-project-structure)**

</div>

---

## 📊 Results

Results on the D-Fire **test split** (977 images), as reported in Chapter 5 of the [project report](docs/report/Fire_Smoke_Detection_YOLOv8_Report.pdf):

| Metric | 🔥 Fire | 💨 Smoke | Overall |
|---|:-:|:-:|:-:|
| Precision | 0.940 | 0.893 | **0.918** |
| Recall | 0.920 | 0.885 | **0.904** |
| F1-score | 0.930 | 0.889 | **0.911** |
| mAP@0.5 | 0.938 | 0.886 | **0.912** |
| mAP@0.5:0.95 | 0.652 | 0.594 | **0.623** |
| False-positive rate | 3.8 % | 5.2 % | **4.5 %** |

**Speed:** 12 ms per frame (≈ 83 FPS) on an NVIDIA T4.

<div align="center">
  <img src="docs/figures/confusion-matrix.png" alt="Confusion matrix" width="55%">
  <p><sub>Confusion matrix on the test set</sub></p>
</div>

Reproduce these numbers with `python evaluate.py --weights weights/best.pt --split test`.

---

## 🧠 How it works

<div align="center">
  <img src="docs/figures/architecture.png" alt="System architecture" width="85%">
  <p><sub>System architecture: input sources → pre-processing → YOLOv8 inference → post-processing → dashboard and alerts</sub></p>
</div>

1. **Input:** a webcam, a CCTV/RTSP stream, an uploaded video or an image.
2. **Pre-processing:** each frame is letterboxed to 640×640 and normalised.
3. **YOLOv8s inference:**
   - The **CSPDarknet53 + C2f** backbone extracts features.
   - A **PAN-FPN** neck fuses them across three scales, so small, distant flames are still caught.
   - A **decoupled, anchor-free head** predicts boxes for the classes `Fire` and `Smoke`.
4. **Post-processing:** NMS (IoU 0.7) and a confidence threshold of 0.5 remove duplicate and weak boxes.
5. **Action:**
   - Annotated frames are streamed to the dashboard.
   - Every detection is written to `logs/events.csv`.
   - An **e-mail alert with a snapshot** is sent. A 60-second cooldown means one fire does not flood the inbox.

<table>
  <tr>
    <td width="50%"><img src="docs/figures/yolov8-architecture.png" alt="YOLOv8 architecture"><p align="center"><b>YOLOv8</b>: backbone, neck and head</p></td>
    <td width="50%"><img src="docs/figures/flowchart.png" alt="Flowchart"><p align="center"><b>Detection pipeline</b> flowchart</p></td>
  </tr>
  <tr>
    <td><img src="docs/figures/dfd-level1.png" alt="DFD level 1"><p align="center"><b>Data flow diagram</b> (level 1)</p></td>
    <td><img src="docs/figures/use-case.png" alt="Use case diagram"><p align="center"><b>Use case diagram</b></p></td>
  </tr>
</table>

---

## ✨ Features

- **Two classes:** `Fire` and `Smoke`, each with a bounding box and confidence score
- **Live monitoring** from a webcam or any OpenCV-readable stream (RTSP/HTTP CCTV)
- **Upload** an image or a video and get the annotated result back, with a per-frame summary for videos
- **Dashboard:** live FPS, inference time, a flashing alert banner and a recent-events table
- **E-mail alerts** (SMTP, Gmail App Password) with the detection snapshot attached and a cooldown
- **CSV event log** for audit (`logs/events.csv`)
- **CLI tools** for training, evaluation and batch detection
- All settings come from **`.env`**, so no secrets are in the code

---

## 🚀 Run it locally

**Requirements:** Python 3.10+. A GPU is optional; the CPU works for images and short videos.

```bash
git clone https://github.com/prakhar1304/sem6-project.git
cd sem6-project
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env          # Linux/macOS: cp .env.example .env
```

Put the trained weights at **`weights/best.pt`** (see [Training](#-training)), then:

```bash
python -m app.main               # dashboard → http://localhost:5000
```

**Command-line detection:**

```bash
python detect.py --source samples/fire.jpg --save      # image  → runs/detect/
python detect.py --source samples/factory.mp4 --save   # video
python detect.py --source 0 --show                     # webcam (press q to quit)
```

**E-mail alerts:** in `.env`, set `ALERT_ENABLED=true` and fill in `SMTP_USER`, `SMTP_PASSWORD` (a Gmail App Password) and `ALERT_TO` (comma-separated).

---

## 🏋️ Training

The model was trained on **Google Colab (T4 GPU)**. You can open [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) or run the scripts directly.

```bash
# 1. dataset — D-Fire in YOLOv8 format from Roboflow (needs ROBOFLOW_API_KEY in .env)
python scripts/download_dataset.py --workspace <ws> --project <project> --version 1
python scripts/dataset_stats.py

# 2. train — YOLOv8s, 100 epochs; best weights are copied to weights/best.pt
python train.py

# 3. evaluate on the test split — prints per-class P / R / F1 / mAP, saves runs/eval/metrics.json
python evaluate.py --split test
```

**D-Fire dataset**

| Split | Images |
|---|:-:|
| Train | 6,856 (70 %) |
| Validation | 1,963 (20 %) |
| Test | 977 (10 %) |
| **Total** | **9,796** |

It has **29,375** boxes in total: 18,814 fire and 10,561 smoke.

**Training setup**

| Setting | Value |
|---|---|
| Base model | YOLOv8s, pre-trained on COCO |
| Image size | 640 |
| Batch size | 16 |
| Epochs | 100 |
| Optimizer | SGD, lr 0.01 → 0.0001, momentum 0.937 |
| Weight decay | 0.0005 |
| Warm-up | 3 epochs |
| Augmentation | mosaic 1.0, horizontal flip 0.5, HSV jitter (0.015 / 0.7 / 0.4), scale 0.5, translate 0.1 |

For a quick baseline (the report's iteration 1), run:

```bash
python train.py --model yolov8n.pt --epochs 20 --fraction 0.25
```

---

## 📘 Project report

Submitted as the **B.Tech CSE Semester VI major project** at Rungta College of Engineering & Technology, Bhilai (CSVTU), session 2025-26. The project followed the **Spiral Model** (SEPM).

<p>
  <a href="docs/report/Fire_Smoke_Detection_YOLOv8_Report.pdf"><img alt="PDF" src="https://img.shields.io/badge/Open-Report_PDF_(40_pages)-c0392b?style=flat-square"></a>
</p>

| # | Chapter | What it covers | Page |
|:-:|---|---|:-:|
| — | Abstract | Summary, results, keywords | i |
| 1 | Introduction | Background, motivation, problem statement, objectives, scope | 1 |
| 2 | Literature Review | Sensor-based systems, CNN fire detection, YOLOv5–v8, comparison, research gap | 4 |
| 3 | Problem Identification | Identified problems, formulation, feasibility | 7 |
| 4 | Methodology | Spiral model, architecture, YOLOv8, dataset, training, flowchart, DFD, use case, schedule, cost | 9 |
| 5 | Results and Discussion | Training results, test cases, metrics, confusion matrix, comparison | 19 |
| 6 | Conclusion | Summary, contributions, limitations, future scope | 22 |
| — | Bibliography | 14 references | 25 |
| — | Appendix | Training script, Flask dashboard, dataset config | 27 |

<details>
<summary><b>Project plan (Gantt chart and spiral model)</b></summary>
<br>
<img src="docs/figures/gantt-chart.png" alt="Gantt chart" width="100%">
<img src="docs/figures/spiral-model.png" alt="Spiral model" width="70%">
</details>

---

## 🗂️ Project structure

```text
sem6-project/
├── app/
│   ├── main.py              Flask routes: live feed, upload, status, event log
│   ├── detector.py          YOLOv8 wrapper: inference + drawing
│   ├── alerts.py            e-mail alerts with cooldown + CSV event log
│   ├── config.py            settings from .env
│   ├── templates/index.html dashboard
│   └── static/              style.css, app.js
├── data/dfire.yaml          dataset config (2 classes: Fire, Smoke)
├── scripts/
│   ├── download_dataset.py  D-Fire from Roboflow
│   └── dataset_stats.py     images / boxes per split and class
├── notebooks/train_colab.ipynb
├── train.py                 fine-tune YOLOv8s
├── evaluate.py              test-set metrics → runs/eval/metrics.json
├── detect.py                CLI detection on image / video / webcam
├── weights/                 put best.pt here (not committed)
├── docs/report/             project report (PDF)
└── docs/figures/            diagrams used in the report
```

---

<div align="center">

**Prakhar Madharia** · **Sarthak Shrivastava**
B.Tech Computer Science & Engineering, Semester VI
Rungta College of Engineering & Technology, Bhilai · Chhattisgarh Swami Vivekanand Technical University

Guided by **Prof. Richa Sharma**, Associate Professor

</div>
