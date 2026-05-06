"""Download a ready-made public YOLOv8 MOT20 checkpoint and training curves.

This project already supports training YOLOv8 on MOT20 from scratch via
``scripts/train_yolov8_mot20.py``. When you only need a ready-made detector for
local experiments, this helper downloads a public YOLOv8n checkpoint and its
training-curve visualisation into the directory layout expected by this repo.

Default source
--------------
Repository: ``ibraheemsag/Multi-Object-Detection``
Files:
  - ``notebooks/yolov8nbest.pt``
  - ``assets/results.png``
  - ``notebooks/yolo_run.ipynb``

Outputs
-------
  - ``models/yolov8n_mot20.pt``
  - ``runs/detect/yolov8n_mot20/weights/best.pt``
  - ``runs/detect/yolov8n_mot20/results.png``
  - ``runs/detect/yolov8n_mot20/source_notebook.ipynb``
  - ``runs/detect/yolov8n_mot20/source.json``

Notes
-----
The upstream repository did not publish formal release assets when this script
was added, so the files are downloaded from GitHub raw URLs for local
experimentation. Verify redistribution rights before re-hosting the downloaded
artifacts elsewhere.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from urllib.request import Request, urlopen


SOURCE = {
    "repo": "ibraheemsag/Multi-Object-Detection",
    "weight_url": "https://raw.githubusercontent.com/ibraheemsag/Multi-Object-Detection/main/notebooks/yolov8nbest.pt",
    "results_url": "https://raw.githubusercontent.com/ibraheemsag/Multi-Object-Detection/main/assets/results.png",
    "notebook_url": "https://raw.githubusercontent.com/ibraheemsag/Multi-Object-Detection/main/notebooks/yolo_run.ipynb",
    "model_name": "yolov8n",
    "run_name": "yolov8n_mot20",
}


def _download(url: str, destination: Path, force: bool) -> None:
    if destination.exists() and destination.stat().st_size > 0 and not force:
        print(f"Skip existing: {destination}")
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={"User-Agent": "DeepSORT-MOT-trained downloader"})
    print(f"Downloading {url} -> {destination}")
    with urlopen(request, timeout=60) as response, destination.open("wb") as handle:
        shutil.copyfileobj(response, handle)

    if destination.stat().st_size <= 0:
        raise RuntimeError(f"Downloaded empty file from {url}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Redownload files even if they already exist.")
    parser.add_argument(
        "--repo-root",
        default=str(Path(__file__).resolve().parents[1]),
        help="Project root. Defaults to the repository containing this script.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()

    model_path = repo_root / "models" / f"{SOURCE['run_name']}.pt"
    run_root = repo_root / "runs" / "detect" / SOURCE["run_name"]
    best_path = run_root / "weights" / "best.pt"
    results_path = run_root / "results.png"
    notebook_path = run_root / "source_notebook.ipynb"
    metadata_path = run_root / "source.json"

    _download(SOURCE["weight_url"], model_path, args.force)
    best_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(model_path, best_path)

    _download(SOURCE["results_url"], results_path, args.force)
    _download(SOURCE["notebook_url"], notebook_path, args.force)

    metadata = {
        "source_repo": SOURCE["repo"],
        "weight_url": SOURCE["weight_url"],
        "results_url": SOURCE["results_url"],
        "notebook_url": SOURCE["notebook_url"],
        "local_weight": str(model_path.relative_to(repo_root)),
        "local_best": str(best_path.relative_to(repo_root)),
        "local_results_png": str(results_path.relative_to(repo_root)),
        "license_note": (
            "Upstream repository license was not declared when this file was added. "
            "Treat downloaded artifacts as local-use only unless you verify reuse rights."
        ),
        "usage": {
            "track": (
                "python main.py track --config configs/deepsort_mot20.yaml "
                "--detector yolov8n --weights models/yolov8n_mot20.pt --sequence MOT20-01"
            ),
            "gui": "In GUI, choose MOT20 and detector yolov8n; the app will auto-prefer models/yolov8n_mot20.pt.",
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\nReady:")
    print(f"  weights: {model_path}")
    print(f"  best.pt: {best_path}")
    print(f"  curves : {results_path}")
    print(f"  source : {metadata_path}")
    print("\nSuggested use:")
    print("  python main.py track --config configs/deepsort_mot20.yaml --detector yolov8n --weights models/yolov8n_mot20.pt --sequence MOT20-01")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Download failed: {exc}", file=sys.stderr)
        raise SystemExit(1)