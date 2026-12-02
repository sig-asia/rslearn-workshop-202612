"""Tag each window in the dataset with options["split"] = "train" or "val".

The windows are split deterministically by hashing the window name (about 12.5% go to val).
Windows that already have a split tag are left unchanged.
Windows in the "predict" group are skipped.

Usage:
    python split_windows.py /home/tkunlamai/olmoEarth/data/datasets/labels
"""

import hashlib
import sys

import tqdm
from upath import UPath

from rslearn.dataset import Dataset

ds_path = UPath(sys.argv[1])
dataset = Dataset(ds_path)
windows = dataset.load_windows(show_progress=True, workers=32)

counts = {"train": 0, "val": 0, "kept": 0}
for window in tqdm.tqdm(windows):
    if window.group == "predict":
        continue
    if window.options.get("split") in ("train", "val"):
        counts["kept"] += 1
        continue
    first_hex = hashlib.sha256(window.name.encode()).hexdigest()[0]
    split = "val" if first_hex in ["0", "1"] else "train"
    window.options["split"] = split
    window.save()
    counts[split] += 1

print(counts)
