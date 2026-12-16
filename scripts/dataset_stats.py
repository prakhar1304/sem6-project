"""Print image and annotation counts per split and per class (Table 4.1 of the report).

Usage: python scripts/dataset_stats.py --data data/dfire.yaml
"""
import argparse
from collections import Counter
from pathlib import Path

import yaml


def count_split(root: Path, images_rel: str, names):
    img_dir = root / images_rel
    lbl_dir = img_dir.parent / "labels"
    images = [p for p in img_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
    per_class, empty = Counter(), 0
    for img in images:
        lbl = lbl_dir / (img.stem + ".txt")
        lines = [l for l in lbl.read_text().splitlines() if l.strip()] if lbl.exists() else []
        if not lines:
            empty += 1
        for line in lines:
            per_class[names[int(line.split()[0])]] += 1
    return len(images), per_class, empty


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dfire.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.data))
    root = Path(cfg.get("path", "."))
    names = cfg["names"]

    total_imgs, total = 0, Counter()
    print(f"{'split':<8}{'images':>8}{'background':>12}" + "".join(f"{n:>10}" for n in names))
    for split in ("train", "val", "test"):
        if split not in cfg:
            continue
        n, cls, empty = count_split(root, cfg[split], names)
        total_imgs += n
        total.update(cls)
        print(f"{split:<8}{n:>8}{empty:>12}" + "".join(f"{cls[c]:>10}" for c in names))
    print(f"{'total':<8}{total_imgs:>8}{'':>12}" + "".join(f"{total[c]:>10}" for c in names))
    print(f"annotations: {sum(total.values())}")


if __name__ == "__main__":
    main()
