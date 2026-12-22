# ./training/rec/average.py
"""
Average the weights of recognizer checkpoints that were fine-tuned from one another.

    .venv-train/Scripts/python training/rec/average.py training/runs/hrec-r7/best.pt training/runs/hrec-r9/best.pt --out training/runs/hrec-r9avg

A fine-tuned model gains on what it was tuned for and loses a little elsewhere; the average of the model before and
after often keeps most of both. The batch-norm statistics are averaged too, which only holds if the fine-tune kept them
(train.py --freeze-bn). Writes best.pt and config.json, which export.py, package.py and train.py --init read as a run's.
"""

import argparse
import json
from pathlib import Path

import torch


def average(states):
    """The mean of each weight; integer buffers are the last state's."""
    return {k: sum(s[k] for s in states) / len(states) if v.is_floating_point() else v for k, v in states[-1].items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoints", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True, help="the run folder to write")
    args = ap.parse_args()
    cks = [torch.load(p, map_location="cpu") for p in args.checkpoints]
    config = cks[-1]["config"] | {"name": args.out.name, "average_of": [p.parent.name for p in args.checkpoints]}
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"model": average([c["model"] for c in cks]), "config": config, "iter": cks[-1]["iter"], "val": None},
               args.out / "best.pt")
    (args.out / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    print(f"wrote {args.out / 'best.pt'}: the average of {', '.join(config['average_of'])}")


if __name__ == "__main__":
    main()
