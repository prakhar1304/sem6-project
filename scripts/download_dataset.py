"""Download the D-Fire dataset (YOLOv8 format) from Roboflow Universe.

Usage:
    set ROBOFLOW_API_KEY in .env, then
    python scripts/download_dataset.py --workspace <ws> --project <project> --version <n>

The dataset ends up in ./D-fire with train/valid/test folders, matching data/dfire.yaml.
"""
import argparse
import os
import shutil

from dotenv import load_dotenv


def main():
    load_dotenv()
    ap = argparse.ArgumentParser(description="Download D-Fire from Roboflow")
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--project", required=True)
    ap.add_argument("--version", type=int, default=1)
    ap.add_argument("--out", default="D-fire")
    args = ap.parse_args()

    key = os.getenv("ROBOFLOW_API_KEY")
    if not key:
        raise SystemExit("ROBOFLOW_API_KEY is not set (see .env.example)")

    from roboflow import Roboflow

    rf = Roboflow(api_key=key)
    ds = rf.workspace(args.workspace).project(args.project).version(args.version).download("yolov8")
    if os.path.abspath(ds.location) != os.path.abspath(args.out):
        if os.path.exists(args.out):
            shutil.rmtree(args.out)
        shutil.move(ds.location, args.out)
    print(f"Dataset ready in {args.out}/")


if __name__ == "__main__":
    main()
