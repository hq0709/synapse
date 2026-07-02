"""Download the LoCoMo benchmark data (not redistributed with this repo).

Source: https://github.com/snap-research/locomo (Maharana et al., 2024).

Usage:
  python scripts/download_data.py
"""
from __future__ import annotations
import json
import os
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
DEST = os.path.join(ROOT, "data", "locomo10.json")


def main():
    os.makedirs(os.path.dirname(DEST), exist_ok=True)
    if os.path.exists(DEST):
        print(f"already present: {DEST}")
        return
    print(f"downloading {URL} ...")
    urllib.request.urlretrieve(URL, DEST)
    data = json.load(open(DEST))
    n_qa = sum(len(c["qa"]) for c in data)
    print(f"saved {DEST}: {len(data)} conversations, {n_qa} QA pairs")


if __name__ == "__main__":
    main()
