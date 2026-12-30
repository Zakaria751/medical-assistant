"""Download PneumoniaMNIST (MedMNIST, CC BY 4.0) and save 20 labeled test X-rays."""
import csv
import hashlib
import tempfile
from pathlib import Path

import numpy as np
import requests
from PIL import Image

URL = "https://zenodo.org/records/10519652/files/pneumoniamnist_224.npz?download=1"
MD5 = "d6a3c71de1b945ea11211b03746c1fe1"
LABELS = {0: "normal", 1: "pneumonia"}
PER_CLASS = 10
FOLDER = Path("data/images")


def download(path: Path):
    digest, done = hashlib.md5(), 0
    with requests.get(URL, stream=True, timeout=60) as response, path.open("wb") as file:
        response.raise_for_status()
        for chunk in response.iter_content(1 << 20):
            file.write(chunk)
            digest.update(chunk)
            done += len(chunk)
            print(f"\rDownloaded {done / 1e6:.0f} MB", end="")
    print()
    if digest.hexdigest() != MD5:
        raise SystemExit("The download is damaged. Run the script again.")


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "pneumoniamnist_224.npz"
        download(path)
        with np.load(path) as data:
            images, labels = data["test_images"], data["test_labels"].flatten()
    rows, rng = [], np.random.default_rng(42)
    for number, label in LABELS.items():
        chosen = rng.choice(np.flatnonzero(labels == number), PER_CLASS, replace=False)
        for position, index in enumerate(chosen, start=1):
            name = f"{label}_{position:02d}.png"
            Image.fromarray(images[index]).save(FOLDER / name)
            rows.append([name, label, int(index)])
    with open("data/labels.csv", "w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows([["file", "label", "test_index"], *rows])
    print(f"Saved {len(rows)} images in {FOLDER} and their labels in data/labels.csv")


if __name__ == "__main__":
    main()
