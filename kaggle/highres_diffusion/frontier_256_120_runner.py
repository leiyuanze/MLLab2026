import subprocess
import sys
from pathlib import Path


source = Path(__file__).with_name("train_frontier_256.py")
command = [
    sys.executable,
    "-u",
    str(source),
    "--epochs",
    "120",
    "--batch-size",
    "16",
    "--image-size",
    "256",
    "--num-steps",
    "1000",
    "--base-channels",
    "64",
    "--learning-rate",
    "0.0002",
    "--ema-decay",
    "0.9995",
    "--label-dropout",
    "0.1",
    "--guidance-scale",
    "4.0",
    "--ddim-steps",
    "100",
    "--eval-every",
    "10",
    "--max-train-minutes",
    "360",
    "--data-root",
    "/kaggle/input",
    "--output-root",
    "/kaggle/working",
]
process = subprocess.run(command, check=False)
raise SystemExit(process.returncode)
