"""
Fine-tune YOLOv8m on MOT20 for single-class pedestrian detection.

Hardware target
---------------
NVIDIA RTX 5090 (32 GB) — same recipe as MOT17 training, but MOT20
images are 1920×1080 with much higher crowd density (up to 170+
pedestrians per frame), so small-pedestrian recall is critical.

Training recipe
---------------
- Backbone: ``yolov8m.pt`` pretrained on COCO (same as MOT17 recipe).
- Image size 1280 for small-pedestrian retention.
- SGD + cosine LR + 3-epoch warmup.
- Mosaic + MixUp + copy-paste; ``close_mosaic=10`` turns mosaic off for
  the final 10 epochs.
- 60 epochs with ``patience=30`` early stopping — MOT20 is denser than
  MOT17, so the model may need a few extra epochs to converge.

Target metrics
--------------
Expect AP50 ≥ 0.85 / AP50-95 ≥ 0.55 on MOT20 val split. The denser
crowd scenes make detection harder than MOT17, so a small AP drop is
expected.

Usage
-----
::

    # 1. Convert MOT20 GT into YOLO format.
    python scripts/convert_mot20_to_yolo.py \\
        --mot-root data/MOT20 --out-root data/MOT20_yolo

    # 2. Train.
    python scripts/train_yolov8_mot20.py \\
        --data data/MOT20_yolo/dataset.yaml \\
        --weights models/yolov8m.pt \\
        --epochs 60 --batch 16 --imgsz 1280 --device 0

The best weights are written to
``runs/detect/yolov8m_mot20/weights/best.pt``; the script also copies
them to ``models/yolov8m_mot20.pt`` for use by the tracker configs.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from loguru import logger


def _resolve_repo_path(path_str: str, repo_root: Path) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return repo_root / path


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", default="data/MOT20_yolo/dataset.yaml",
                    help="Path to the Ultralytics dataset YAML produced by convert_mot20_to_yolo.py.")
    ap.add_argument("--weights", default="models/yolov8m.pt",
                    help="Initial weights. COCO-pretrained yolov8m.pt is recommended.")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=16,
                    help="Batch size. Use -1 for Ultralytics auto-batch (~60%% VRAM).")
    ap.add_argument("--imgsz", type=int, default=1280,
                    help="Training image size. 1280 preserves small pedestrians.")
    ap.add_argument("--device", default="0", help="CUDA device id, e.g. '0' or '0,1'.")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--project", default="runs/detect")
    ap.add_argument("--name", default="yolov8m_mot20")
    ap.add_argument("--patience", type=int, default=30,
                    help="Early-stopping patience in epochs.")
    ap.add_argument("--resume", action="store_true",
                    help="Resume from the last checkpoint of {project}/{name}.")
    ap.add_argument("--cache", default="ram", choices=["ram", "disk", "false"],
                    help="Image cache location. 'ram' is fastest; 'false' disables caching.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--export-to", default="models/yolov8m_mot20.pt",
                    help="Copy the best checkpoint here after training (set to '' to skip).")
    ap.add_argument("--no-val", action="store_true",
                    help="Skip the final val pass (useful for throughput-only runs).")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]

    try:
        import torch
        from ultralytics import YOLO
    except ImportError as e:
        raise SystemExit(
            "Ultralytics is required. Install with `pip install ultralytics>=8.1.0`."
        ) from e

    if torch.cuda.is_available():
        logger.info(f"CUDA: {torch.cuda.get_device_name(0)} — {torch.cuda.device_count()} device(s)")
    else:
        logger.warning("CUDA not available. YOLOv8m training on CPU is not practical.")

    data_yaml = _resolve_repo_path(args.data, repo_root)
    if not data_yaml.is_file():
        raise SystemExit(
            f"Dataset YAML not found: {data_yaml}. Run scripts/convert_mot20_to_yolo.py first."
        )

    cache = False if args.cache == "false" else args.cache

    weights_path = _resolve_repo_path(args.weights, repo_root)
    project_dir = _resolve_repo_path(args.project, repo_root)
    export_path = _resolve_repo_path(args.export_to, repo_root) if args.export_to else None

    model = YOLO(str(weights_path))

    train_kwargs = dict(
        data=str(data_yaml),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        project=str(project_dir),
        name=args.name,
        exist_ok=True,
        resume=args.resume,
        seed=args.seed,
        patience=args.patience,
        cache=cache,
        # --- optimizer / schedule -----------------------------------------
        optimizer="SGD",
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        cos_lr=True,
        # --- loss weights -------------------------------------------------
        box=7.5,
        cls=0.5,
        dfl=1.5,
        # --- regularisation / augmentation --------------------------------
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.15,         # slightly more mixup for dense crowd scenes
        copy_paste=0.15,    # slightly more copy-paste for crowd diversity
        close_mosaic=10,
        # --- runtime ------------------------------------------------------
        amp=True,
        rect=False,
        multi_scale=False,
        plots=True,
        val=not args.no_val,
        save=True,
        save_period=-1,
        verbose=True,
    )

    logger.info("Launching MOT20 training with the following key arguments:")
    for k in ("data", "epochs", "batch", "imgsz", "device", "optimizer", "lr0", "cos_lr",
              "mosaic", "mixup", "close_mosaic", "amp", "cache"):
        logger.info(f"  {k}: {train_kwargs[k]}")

    if train_kwargs["imgsz"] < 1280:
        logger.warning(
            f"imgsz={train_kwargs['imgsz']} < 1280: MOT20 crowd scenes (1920x1080 native) "
            "contain many small pedestrians; recall will drop with smaller image sizes."
        )

    results = model.train(**train_kwargs)

    if results is not None and hasattr(results, "save_dir"):
        save_dir = Path(results.save_dir)
    else:
        save_dir = project_dir / args.name

    best = save_dir / "weights" / "best.pt"
    if best.is_file():
        logger.info(f"Training finished. Best weights: {best}")
        if export_path is not None:
            export_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(best, export_path)
            logger.info(f"Exported best weights to {export_path}")
    else:
        logger.warning(f"Could not find best.pt under {best.parent}")

    if results is not None and hasattr(results, "results_dict"):
        logger.info("Final metrics:")
        for k, v in results.results_dict.items():
            logger.info(f"  {k}: {v}")


if __name__ == "__main__":
    main()
