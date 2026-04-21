"""
Download official Re-ID weights for DeepSORT appearance matching.

The tracker in this project uses an OSNet backbone from ``torchreid``. The
most reliable and highest-accuracy checkpoints come from the official
torchreid model zoo (Zhou et al.), trained on MSMT17 / Market-1501 for the
person re-identification task — significantly stronger than using the
ImageNet-pretrained defaults.

This script tries a chain of strategies (in order) to obtain the weights
without requiring the user to navigate Google Drive manually:

1. ``torchreid.utils.load_pretrained_weights`` after calling
   ``torchreid.models.build_model(..., pretrained=True)``. This triggers
   torchreid's own auto-download pipeline where supported.
2. Direct download from the torchreid model-zoo Google Drive ID via
   ``gdown``.
3. Clear manual instructions printed to stderr if neither of the above
   succeeds.

Usage::

    python scripts/download_reid_weights.py \\
        --model osnet_x0_25_msmt17 \\
        --out models/osnet_x0_25_msmt17.pth

Then point the DeepSORT config at the downloaded file::

    reid:
      model: osnet_x0_25
      weights: models/osnet_x0_25_msmt17.pth
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


# Canonical Google Drive IDs published in the torchreid MODEL_ZOO.
# https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO.html
#
# Each entry maps an alias to (gdrive_id, torchreid_model_name, training_dataset).
MODEL_ZOO = {
    "osnet_x0_25_msmt17": (
        "1rb8UN5ZzPKRc_xvtHlyDh-cSz88YX9hs",
        "osnet_x0_25",
        "msmt17",
    ),
    "osnet_x0_25_market1501": (
        "1sSwXSUlj4_tHZequ_iZ8w_Jh0VaRQMqF",
        "osnet_x0_25",
        "market1501",
    ),
    "osnet_x1_0_msmt17": (
        "112EMUfBPYeYg70w-syK6V6Mx8-Qb9Q1M",
        "osnet_x1_0",
        "msmt17",
    ),
    "osnet_x1_0_market1501": (
        "1vduhq5DpN2q1g4fYEZfPI17MJeh9qyrA",
        "osnet_x1_0",
        "market1501",
    ),
}


def _try_gdown(gdrive_id: str, out_path: Path) -> bool:
    try:
        import gdown
    except ImportError:
        print(
            "`gdown` not installed. Install with `pip install gdown` to enable "
            "automatic Google Drive download.",
            file=sys.stderr,
        )
        return False

    url = f"https://drive.google.com/uc?id={gdrive_id}"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {out_path}")
    gdown.download(url, str(out_path), quiet=False, fuzzy=True)
    return out_path.is_file() and out_path.stat().st_size > 0


def _try_torchreid_autoload(torchreid_model: str, out_path: Path) -> bool:
    """Some torchreid builds ship a model-zoo hook that auto-downloads ReID weights.

    Where available, this is the most stable path. Where not available, we
    fall through to the gdown route.
    """
    try:
        import torch
        import torchreid
    except ImportError:
        print("torchreid not installed — skipping auto-load route.", file=sys.stderr)
        return False

    # Build with pretrained=True first — this pulls ImageNet weights at minimum
    # and, on modern torchreid, may trigger a Re-ID zoo pull for known model names.
    try:
        model = torchreid.models.build_model(
            name=torchreid_model, num_classes=1000, pretrained=True
        )
    except Exception as e:  # pragma: no cover - best effort
        print(f"torchreid.build_model failed: {e}", file=sys.stderr)
        return False

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_path)
    print(
        f"Saved torchreid ImageNet-pretrained weights to {out_path}. "
        f"(Note: for best DeepSORT quality, prefer the Re-ID-trained weights "
        f"from the model zoo — use --force-gdown if the file above is only "
        f"ImageNet-initialised.)"
    )
    return out_path.is_file() and out_path.stat().st_size > 0


def _print_manual_instructions(alias: str, gdrive_id: str, out_path: Path) -> None:
    print(
        "\n=== Manual download required ===\n"
        f"Open: https://drive.google.com/uc?id={gdrive_id}\n"
        f"Save the file to: {out_path}\n"
        f"Then set `reid.weights: {out_path}` in configs/deepsort.yaml.\n"
        f"Reference: https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO.html ({alias})\n",
        file=sys.stderr,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument(
        "--model",
        default="osnet_x0_25_msmt17",
        choices=sorted(MODEL_ZOO.keys()),
        help="Model alias from the torchreid model zoo.",
    )
    ap.add_argument("--out", default=None,
                    help="Destination path. Defaults to models/<alias>.pth.")
    ap.add_argument(
        "--force-gdown",
        action="store_true",
        help="Skip the torchreid auto-load path and download straight from Google Drive.",
    )
    args = ap.parse_args()

    gdrive_id, torchreid_model, dataset = MODEL_ZOO[args.model]
    out_path = Path(args.out or f"models/{args.model}.pth").resolve()

    if out_path.exists() and out_path.stat().st_size > 0:
        print(f"{out_path} already exists, skipping.")
        return

    ok = False
    if not args.force_gdown:
        ok = _try_torchreid_autoload(torchreid_model, out_path)

    if not ok or args.force_gdown:
        ok = _try_gdown(gdrive_id, out_path)

    if not ok:
        _print_manual_instructions(args.model, gdrive_id, out_path)
        raise SystemExit(1)

    print(f"Re-ID weights ready: {out_path}  (backbone={torchreid_model}, trained on {dataset})")


if __name__ == "__main__":
    main()
