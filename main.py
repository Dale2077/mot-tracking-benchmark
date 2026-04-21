"""
Multi-Object Tracking System — Main Entry Point

Usage:
    # Run tracking on a sequence
    python main.py track --config configs/deepsort.yaml --sequence MOT17-02-SDP

    # Run tracking on MOT20 (override data root from CLI)
    python main.py track --config configs/deepsort.yaml \
        --data-root data/MOT20 --sequence MOT20-01

    # Run all experiments (defaults to MOT17; pass --data-root data/MOT20 for MOT20)
    python main.py experiment --exp all
    python main.py experiment --exp 1 --data-root data/MOT20

    # Launch GUI
    python main.py gui
"""

import os
import sys
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from loguru import logger

from src.detector.base import build_detector
from src.tracker.sort import SORTTracker
from src.tracker.deepsort import DeepSORTTracker
from src.tracker.bytetrack import ByteTracker
from src.reid.feature_extractor import ReIDExtractor
from src.utils.io import load_config, load_sequences, save_tracks, get_image_path
from src.utils.visualization import Visualizer
from src.utils.metrics import MOTEvaluator


def build_tracker(config: dict):
    """Build tracker from config."""
    name = config["tracker"]["name"]
    if name == "SORT":
        return SORTTracker.from_config(config)
    elif name == "DeepSORT":
        return DeepSORTTracker.from_config(config)
    elif name == "ByteTrack":
        return ByteTracker.from_config(config)
    else:
        raise ValueError(f"Unknown tracker: {name}")


def cmd_track(args):
    """Run tracking on specified sequences."""
    config = load_config(args.config)

    # Override from CLI
    if args.sequence:
        config["dataset"]["sequences"] = [args.sequence]
    if args.detector:
        config["detector"]["name"] = args.detector
    if args.data_root:
        config["dataset"]["root"] = args.data_root
    if args.split:
        config["dataset"]["split"] = args.split

    data_root = config["dataset"]["root"]
    split = config["dataset"]["split"]
    output_dir = config["output"]["dir"]
    sequences = load_sequences(data_root, split, config["dataset"].get("sequences"))

    if not sequences:
        logger.error("No sequences found.")
        return

    # Build components
    detector = build_detector(config["detector"])
    tracker = build_tracker(config)

    need_reid = config["tracker"]["name"] == "DeepSORT"
    reid = None
    if need_reid and "reid" in config:
        reid = ReIDExtractor(
            model_name=config["reid"].get("model", "osnet_x0_25"),
            weights=config["reid"].get("weights"),
            input_size=tuple(config["reid"].get("input_size", [256, 128])),
            batch_size=config["reid"].get("batch_size", 32),
        )

    evaluator = MOTEvaluator()

    for seq_info in sequences:
        logger.info(f"\nProcessing: {seq_info['name']} ({seq_info['seq_length']} frames)")
        tracker.reset()
        detector.load(seq_info["det_file"])

        # Setup visualization
        vis = None
        if config["output"].get("save_video") or config["output"].get("visualize"):
            video_path = os.path.join(output_dir, "videos", f"{seq_info['name']}.mp4") if config["output"].get("save_video") else None
            vis = Visualizer(
                im_width=seq_info["im_width"],
                im_height=seq_info["im_height"],
                save_video=config["output"].get("save_video", False),
                output_path=video_path,
                fps=seq_info["frame_rate"],
            )
            vis.start()

        tracks_per_frame = {}
        total_time = 0.0

        for frame_id in range(1, seq_info["seq_length"] + 1):
            img_path = get_image_path(seq_info["img_dir"], frame_id, seq_info.get("im_ext", ".jpg"))
            image = cv2.imread(img_path) if os.path.isfile(img_path) else None
            detections = detector.detect(frame_id, image)

            t0 = time.perf_counter()

            features = None
            if need_reid and reid is not None and image is not None and len(detections) > 0:
                bboxes = np.array([d.tlbr for d in detections])
                features = reid.extract(image, bboxes)

            if isinstance(tracker, DeepSORTTracker):
                outputs = tracker.update(detections, features=features)
            else:
                outputs = tracker.update(detections)

            total_time += time.perf_counter() - t0
            tracks_per_frame[frame_id] = outputs

            # Visualization
            if vis is not None and image is not None:
                annotated = vis.draw_frame(image, outputs, frame_id, detections)
                if config["output"].get("visualize"):
                    cv2.imshow(f"Tracking: {seq_info['name']}", annotated)
                    key = cv2.waitKey(1)
                    if key == 27:  # ESC
                        break

            if frame_id % 100 == 0:
                fps = frame_id / max(total_time, 1e-6)
                logger.info(f"  Frame {frame_id}/{seq_info['seq_length']} | FPS: {fps:.1f}")

        if vis is not None:
            vis.finish()
            if config["output"].get("visualize"):
                cv2.destroyAllWindows()

        # Save tracking results
        if config["output"].get("save_tracks", True):
            tracker_name = config["tracker"]["name"]
            track_file = os.path.join(output_dir, "tracks", tracker_name, f"{seq_info['name']}.txt")
            save_tracks(tracks_per_frame, track_file)

        # Evaluate
        fps = seq_info["seq_length"] / max(total_time, 1e-6)
        logger.info(f"  Total time: {total_time:.2f}s | FPS: {fps:.1f}")

        gt_file = seq_info["gt_file"]
        if os.path.isfile(gt_file) and config["output"].get("save_tracks", True):
            track_file = os.path.join(output_dir, "tracks", tracker_name, f"{seq_info['name']}.txt")
            metrics = evaluator.evaluate(track_file, gt_file, seq_info["name"])
            logger.info(evaluator.format_results(metrics, seq_info["name"]))


def cmd_experiment(args):
    """Run experiment scripts."""
    exp_map = {
        "1": "experiments/exp1_algorithm_compare.py",
        "2": "experiments/exp2_deepsort_ablation.py",
        "3": "experiments/exp3_detector_ablation.py",
    }

    if args.exp == "all":
        exps = ["1", "2", "3"]
    else:
        exps = [args.exp]

    for exp_id in exps:
        script = exp_map.get(exp_id)
        if script is None:
            logger.error(f"Unknown experiment: {exp_id}")
            continue
        logger.info(f"\nRunning Experiment {exp_id}: {script}")
        os.system(f"{sys.executable} {script} --data-root {args.data_root}")


def cmd_gui(args):
    """Launch GUI."""
    from gui.app import main as gui_main
    gui_main()


def main():
    parser = argparse.ArgumentParser(
        description="Multi-Object Tracking System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Track command
    p_track = subparsers.add_parser("track", help="Run tracking on sequences")
    p_track.add_argument("--config", required=True, help="Path to config YAML")
    p_track.add_argument("--sequence", default=None, help="Specific sequence name")
    p_track.add_argument("--detector", default=None, help="Override detector")
    p_track.add_argument("--data-root", default=None,
                         help="Override dataset.root in config (e.g. data/MOT20)")
    p_track.add_argument("--split", default=None,
                         help="Override dataset.split in config (train|test)")
    p_track.set_defaults(func=cmd_track)

    # Experiment command
    p_exp = subparsers.add_parser("experiment", help="Run experiments")
    p_exp.add_argument("--exp", default="all", choices=["1", "2", "3", "all"], help="Experiment number")
    p_exp.add_argument("--data-root", default="data/MOT17",
                       help="Dataset root (e.g. data/MOT17 or data/MOT20)")
    p_exp.set_defaults(func=cmd_experiment)

    # GUI command
    p_gui = subparsers.add_parser("gui", help="Launch GUI")
    p_gui.set_defaults(func=cmd_gui)

    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        return

    # Configure logging
    logger.remove()
    logger.add(sys.stderr, level="INFO", format="<green>{time:HH:mm:ss}</green> | <level>{level:<7}</level> | {message}")
    logger.add("outputs/logs/{time:YYYY-MM-DD}.log", rotation="10 MB", level="DEBUG")

    args.func(args)


if __name__ == "__main__":
    main()
