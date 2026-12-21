"""Command-line entry point for model downloads and inference."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .inference import RetargetingFace, dino_residual
from .models import DIMENSIONS
from .weights import download


def main() -> None:
    parser = argparse.ArgumentParser(prog="retargetingface")
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("download", help="Get the projector and target weights")
    fetch.add_argument(
        "--targets", nargs="+", choices=list(DIMENSIONS), default=list(DIMENSIONS)
    )
    infer = commands.add_parser("predict", help="Predict native controls")
    for command in (fetch, infer):
        command.add_argument("--weights", type=Path, default=Path("weights"))
    inputs = infer.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--residual", type=Path, help="Expressive minus neutral CLS (.npy)"
    )
    inputs.add_argument("--expression", type=Path, help="Expressive render")
    infer.add_argument("--neutral", type=Path, help="Matched neutral render")
    infer.add_argument("--backbone", type=Path, help="Local DINOv3 ViT-B/16 directory")
    infer.add_argument("--target", required=True, choices=list(DIMENSIONS))
    infer.add_argument(
        "--device", default="cpu", help="PyTorch device, e.g. cpu or cuda:0"
    )
    infer.add_argument("--output", required=True, type=Path, help="Output .npy file")
    args = parser.parse_args()
    if args.command == "download":
        download(args.weights, args.targets)
        return

    if args.output.suffix != ".npy":
        infer.error("--output needs a .npy file extension")
    if args.residual is not None:
        if args.neutral or args.backbone:
            infer.error("Use --neutral and --backbone only with --expression")
        if args.output.resolve() == args.residual.resolve():
            infer.error("Choose a different file for the output")
        residual = np.load(args.residual, allow_pickle=False)
    else:
        if not args.neutral or not args.backbone:
            infer.error("--expression requires --neutral and --backbone")
        residual = dino_residual(
            args.expression, args.neutral, args.backbone, args.device
        )
    model = RetargetingFace(args.weights, device=args.device)
    controls = model.infer_residual(residual, args.target)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, controls, allow_pickle=False)
    print(f"Saved {args.target} controls {controls.shape} to {args.output}")


if __name__ == "__main__":
    main()
