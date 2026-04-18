"""
Fine-tune SmolVLA on 4 LIBERO suites (spatial/goal/object/10),
tasks 1-9 only (task 0 reserved for DPO)

Usage:
    conda run -n smolvla python train_smolvla.py

输出 checkpoint: checkpoints/smolvla_base_multitask/
"""

import json
import subprocess
import sys
from pathlib import Path

PRETRAINED  = "/home/haodong/566/checkpoints/smolvla_base_multitask/checkpoints/015000/pretrained_model"
OUTPUT_DIR  = Path("/home/haodong/566/checkpoints/smolvla_base_multitask_30k")
STEPS       = 15000
BATCH_SIZE  = 16
SAVE_FREQ   = 5000

train_episodes = json.loads(Path("/data/haodong/data_DPO/train_episodes.json").read_text())
episodes_str = "[" + ",".join(str(e) for e in train_episodes) + "]"

cmd = [
    sys.executable, "-m", "lerobot.scripts.lerobot_train",
    "--policy.type=smolvla",
    f"--policy.pretrained_path={PRETRAINED}",
    "--dataset.repo_id=local/libero_all_smolvla",
    "--dataset.root=/data/haodong/data_DPO/libero_all_smolvla",
    f"--dataset.episodes={episodes_str}",
    f"--output_dir={OUTPUT_DIR}",
    f"--steps={STEPS}",
    f"--batch_size={BATCH_SIZE}",
    f"--save_freq={SAVE_FREQ}",
    "--log_freq=100",
    "--wandb.enable=true",
    "--wandb.project=smolvla_libero",
    "--policy.push_to_hub=false",
]

print("[train] Command:")
print(" ".join(cmd))
print()

import os
env = os.environ.copy()
env["HF_HUB_OFFLINE"] = "1"
env["CUDA_VISIBLE_DEVICES"] = "3"
result = subprocess.run(cmd, cwd="/home/haodong/566", env=env)
sys.exit(result.returncode)
