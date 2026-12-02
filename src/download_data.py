"""Download the two Kaggle datasets (they are not in the repo, see README "Data sources").

Needs the Kaggle CLI and an API token:
    pip install kaggle
    # put kaggle.json in ~/.kaggle/ (Kaggle -> Settings -> Create New Token)
    python src/download_data.py

The UCI heart files are already in data/raw/heart/.
"""
import shutil
import subprocess
import sys
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

DATASETS = {
    "stroke": ("fedesoriano/stroke-prediction-dataset", "healthcare-dataset-stroke-data.csv"),
    "cardio": ("sulianova/cardiovascular-disease-dataset", "cardio_train.csv"),
}


def main():
    if shutil.which("kaggle") is None:
        sys.exit("kaggle CLI not found - pip install kaggle, or download the files by hand (README).")
    for folder, (slug, fname) in DATASETS.items():
        dest = RAW / folder
        dest.mkdir(parents=True, exist_ok=True)
        if (dest / fname).exists():
            print(f"{fname} already there, skipping")
            continue
        print(f"downloading {slug} ...")
        subprocess.run(["kaggle", "datasets", "download", "-d", slug, "-p", str(dest), "--unzip"], check=True)
        if not (dest / fname).exists():
            sys.exit(f"expected {dest / fname} after download - check the folder")
    print("done")


if __name__ == "__main__":
    main()
