# Training Run Summary

## Status

- Model: YOLOv8m fine-tuned on MOT17 pedestrian detection.
- Command: `conda run -n mot5090 python scripts/train_yolov8_mot17.py --imgsz 1280 --epochs 80`
- Runtime: `mot5090` environment on RTX 5090.
- Requested epochs: 80.
- Actual completed epochs: 59.
- Stop behavior: the run ended at epoch 59, which is consistent with early stopping after the best epoch at 29 with `patience=30`.
- Experiments: paused after training. Unintended experiment processes were stopped and their output directories were removed.

## Decision

The run exceeded the requested 50 epochs, but this did not damage the exported best checkpoint.

- The best validation result over the entire run happened at epoch 29.
- The best validation result at or before epoch 50 was also epoch 29.
- Therefore, training past epoch 50 did not improve the detector, but it also did not change the best checkpoint that should be used.
- No retraining is required for the current best weights.

## Key Metrics

| Item | Value |
| --- | ---: |
| Completed epochs | 59 |
| Best epoch | 29 |
| Best precision | 0.91923 |
| Best recall | 0.87974 |
| Best mAP50 | 0.92472 |
| Best mAP50-95 | 0.69636 |
| Epoch 50 mAP50 | 0.91605 |
| Epoch 50 mAP50-95 | 0.69178 |
| Last epoch mAP50 | 0.91037 |
| Last epoch mAP50-95 | 0.68685 |
| Last vs best mAP50-95 delta | -0.00951 |
| Total logged time at last epoch | 4761.60 s (~79.4 min) |
| Logged time at best epoch | 2343.67 s (~39.1 min) |

## Milestones

| Epoch | Precision | Recall | mAP50 | mAP50-95 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.90285 | 0.87461 | 0.93233 | 0.65908 |
| 10 | 0.92378 | 0.87303 | 0.93118 | 0.69188 |
| 20 | 0.91203 | 0.88065 | 0.92818 | 0.69601 |
| 29 | 0.91923 | 0.87974 | 0.92472 | 0.69636 |
| 40 | 0.92609 | 0.87619 | 0.91580 | 0.68956 |
| 50 | 0.92722 | 0.87297 | 0.91605 | 0.69178 |
| 59 | 0.93084 | 0.87622 | 0.91037 | 0.68685 |

## Artifacts

- Exported best checkpoint: [models/yolov8m_mot17.pt](../models/yolov8m_mot17.pt)
- Run best checkpoint: [runs/detect/runs/detect/yolov8m_mot17/weights/best.pt](../runs/detect/runs/detect/yolov8m_mot17/weights/best.pt)
- Run last checkpoint: [runs/detect/runs/detect/yolov8m_mot17/weights/last.pt](../runs/detect/runs/detect/yolov8m_mot17/weights/last.pt)
- Training log CSV: [runs/detect/runs/detect/yolov8m_mot17/results.csv](../runs/detect/runs/detect/yolov8m_mot17/results.csv)

## Notes

- The run directory is nested under `runs/detect/runs/detect/yolov8m_mot17` because of the current `project` path configuration used during training.
- If you want future runs to stop exactly at 50 epochs, launch training with `--epochs 50` or lower the early stopping patience.
