"""
Mixed-Reference Flow-Matching DPO for SmolVLA.

实现论文公式 (2)：
  L = -log σ(β(log π_θ(τ+) - log π_θ(τ-)
              - λ(log π_old(τ+) - log π_old(τ-))
              - (1-λ)(log π_new(τ+) - log π_new(τ-))))

在 Flow Matching 中 log π(τ) ≈ -FM_loss(τ)，展开后：
  margin = (FM_π(τ-) - FM_π(τ+))
           + λ * (FM_old(τ+) - FM_old(τ-))
           + (1-λ) * (FM_new(τ+) - FM_new(τ-))
  L = -log σ(β * margin)

特殊情况：
  λ=1  → 只用 π_old 作参考，退化为标准 DPO
  λ=0  → 只用 π_new 作参考
  0<λ<1 → 两个参考混合

需要 6 次 forward：π_θ(τ+), π_θ(τ-), π_old(τ+), π_old(τ-), π_new(τ+), π_new(τ-)

用法：
    PYTHONPATH=/home/haodong/openpi_memory/third_party/libero \\
    /home/haodong/miniconda3/envs/smolvla/bin/python train_dual_dpo.py \\
        --checkpoint .../015000/pretrained_model \\
        --ref-old-checkpoint .../015000/pretrained_model \\
        --ref-new-checkpoint .../015000/pretrained_model \\
        --beta 0.1 --lam 0.5 \\
        --pairs-dir /home/haodong/566/data/preference_pairs/all_tasks \\
        --steps 200 --lr 2e-6 --gpu 0
"""
import argparse
import json
import pathlib
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW

STATS_PATH     = pathlib.Path("/data/haodong/data_DPO/libero_all_smolvla/meta/stats.json")
OUTPUT_DIR     = pathlib.Path("/home/haodong/566/checkpoints/smolvla_dual_dpo")
CHUNK_SIZE     = 50
STEPS_PER_TRAJ = 8
LOG_FREQ       = 50
SAVE_FREQ      = 1000


# ---------------------------------------------------------------------------
# Normalization (shared with train_dpo.py)
# ---------------------------------------------------------------------------

def load_stats(path: pathlib.Path):
    if not path.exists():
        print(f"[warn] stats file not found at {path}, using identity normalization")
        return None
    s = json.loads(path.read_text())
    stats = {}
    for key in ("observation.state", "action"):
        if key in s:
            stats[key] = {
                "mean": np.array(s[key]["mean"], dtype=np.float32),
                "std":  np.array(s[key]["std"],  dtype=np.float32),
            }
            stats[key]["std"] = np.clip(stats[key]["std"], 1e-6, None)
    return stats


def normalize(x: np.ndarray, stats, key: str) -> np.ndarray:
    if stats is None or key not in stats:
        return x
    return (x - stats[key]["mean"]) / stats[key]["std"]


# ---------------------------------------------------------------------------
# Batch construction (same as train_dpo.py)
# ---------------------------------------------------------------------------

def load_trajectory(npz_path: pathlib.Path, stats, chunk_size: int, steps: int, device):
    d = np.load(str(npz_path))
    cam1    = d["images_cam1"]
    cam2    = d["images_cam2"]
    states  = d["states"]
    actions = d["actions"]
    T = len(actions)

    if T > steps:
        idxs = np.linspace(0, T - 1, steps, dtype=int)
    else:
        idxs = np.arange(T)

    cam1_list, cam2_list, state_list, action_list = [], [], [], []
    for t in idxs:
        c1 = torch.from_numpy(cam1[t]).float().permute(2, 0, 1) / 255.0
        c2 = torch.from_numpy(cam2[t]).float().permute(2, 0, 1) / 255.0
        st = normalize(states[t], stats, "observation.state")

        end   = min(t + chunk_size, T)
        chunk = actions[t:end].copy()
        if len(chunk) < chunk_size:
            pad   = np.zeros((chunk_size - len(chunk), chunk.shape[1]), dtype=np.float32)
            chunk = np.concatenate([chunk, pad], axis=0)
        chunk = normalize(chunk, stats, "action")

        cam1_list.append(c1)
        cam2_list.append(c2)
        state_list.append(torch.from_numpy(st.copy()).float())
        action_list.append(torch.from_numpy(chunk).float())

    N = len(idxs)
    batch = {
        "observation.images.camera1": torch.stack(cam1_list).to(device),
        "observation.images.camera2": torch.stack(cam2_list).to(device),
        "observation.state":          torch.stack(state_list).to(device),
        "action":                     torch.stack(action_list).to(device),
    }
    return batch, N


def tokenize_task(task_desc: str, tokenizer, seq_len: int, device):
    enc = tokenizer(
        task_desc,
        return_tensors="pt",
        padding="max_length",
        max_length=seq_len,
        truncation=True,
    )
    return enc["input_ids"].to(device), enc["attention_mask"].bool().to(device)


def add_lang_tokens(batch, lang_tokens, lang_mask):
    from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK
    N = batch["action"].shape[0]
    batch[OBS_LANGUAGE_TOKENS]         = lang_tokens.expand(N, -1)
    batch[OBS_LANGUAGE_ATTENTION_MASK] = lang_mask.expand(N, -1)
    return batch


def compute_fm_loss(policy, batch, noise, time):
    per_sample, _ = policy.forward(batch, noise=noise, time=time, reduction="none")
    return per_sample  # (N,)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class PreferencePairDataset:
    def __init__(self, pairs_dir: pathlib.Path):
        meta_file = pairs_dir / "metadata.json"
        if meta_file.exists():
            self.metadata = json.loads(meta_file.read_text())
        else:
            self.metadata = [
                {"pair_id": int(p.name.split("_")[1]),
                 "task_desc": (p / "task.txt").read_text().strip()}
                for p in sorted(pairs_dir.glob("pair_*"))
                if (p / "winner.npz").exists() and (p / "loser.npz").exists()
            ]
        self.pairs_dir = pairs_dir
        print(f"[dataset] {len(self.metadata)} preference pairs from {pairs_dir}")

    def sample(self):
        meta     = random.choice(self.metadata)
        pid      = meta["pair_id"]
        pair_dir = self.pairs_dir / f"pair_{pid:04d}"
        return (
            pair_dir / "winner.npz",
            pair_dir / "loser.npz",
            meta.get("task_desc", (pair_dir / "task.txt").read_text().strip()),
        )


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def load_frozen_ref(ckpt_path: str, device):
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    ref = SmolVLAPolicy.from_pretrained(ckpt_path, local_files_only=True).to(device).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    return ref


_PROCESSOR_FILES = [
    "policy_preprocessor.json",
    "policy_preprocessor_step_5_normalizer_processor.safetensors",
    "policy_postprocessor.json",
    "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
]

def _copy_processor_files(src_ckpt: pathlib.Path, dst: pathlib.Path):
    import shutil
    for fname in _PROCESSOR_FILES:
        src = src_ckpt / fname
        if src.exists():
            shutil.copy2(src, dst / fname)


def train(args):
    import os
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    device  = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt    = pathlib.Path(args.checkpoint)
    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stats = load_stats(STATS_PATH)

    # Policy to train
    print(f"[dual-dpo] Loading policy from {ckpt}")
    policy = SmolVLAPolicy.from_pretrained(str(ckpt), local_files_only=True).to(device).train()

    # π_old reference
    ref_old_path = args.ref_old_checkpoint or str(ckpt)
    print(f"[dual-dpo] Loading π_old from {ref_old_path}")
    ref_old = load_frozen_ref(ref_old_path, device)

    # π_new reference (can be same as π_old)
    ref_new_path = args.ref_new_checkpoint or ref_old_path
    if ref_new_path == ref_old_path:
        print(f"[dual-dpo] π_new = π_old (same checkpoint, λ controls weighting)")
        ref_new = ref_old
    else:
        print(f"[dual-dpo] Loading π_new from {ref_new_path}")
        ref_new = load_frozen_ref(ref_new_path, device)

    tokenizer = policy.model.vlm_with_expert.processor.tokenizer

    trainable = [p for p in policy.parameters() if p.requires_grad]
    print(f"[dual-dpo] Trainable: {sum(p.numel() for p in trainable) / 1e6:.1f}M params")
    print(f"[dual-dpo] β={args.beta}, λ={args.lam}")

    optimizer = AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    dataset   = PreferencePairDataset(pathlib.Path(args.pairs_dir))

    losses_log, margins_log = [], []

    for step in range(1, args.steps + 1):
        winner_path, loser_path, task_desc = dataset.sample()

        batch_w, N_w = load_trajectory(winner_path, stats, CHUNK_SIZE, STEPS_PER_TRAJ, device)
        batch_l, N_l = load_trajectory(loser_path,  stats, CHUNK_SIZE, STEPS_PER_TRAJ, device)

        N = min(N_w, N_l)
        for k in batch_w:
            batch_w[k] = batch_w[k][:N]
        for k in batch_l:
            batch_l[k] = batch_l[k][:N]

        lang_tokens, lang_mask = tokenize_task(task_desc, tokenizer, seq_len=48, device=device)
        batch_w = add_lang_tokens(batch_w, lang_tokens, lang_mask)
        batch_l = add_lang_tokens(batch_l, lang_tokens, lang_mask)

        # Same noise & time for all 6 forward passes
        action_shape = (N, CHUNK_SIZE, policy.config.max_action_dim)
        noise = policy.model.sample_noise(action_shape, device)
        time  = policy.model.sample_time(N, device)

        # π_θ forward (with grad)
        loss_pi_w = compute_fm_loss(policy, batch_w, noise, time).mean()
        loss_pi_l = compute_fm_loss(policy, batch_l, noise, time).mean()

        # Reference forward (no grad)
        with torch.no_grad():
            loss_old_w = compute_fm_loss(ref_old, batch_w, noise, time).mean()
            loss_old_l = compute_fm_loss(ref_old, batch_l, noise, time).mean()
            if ref_new is ref_old:
                loss_new_w, loss_new_l = loss_old_w, loss_old_l
            else:
                loss_new_w = compute_fm_loss(ref_new, batch_w, noise, time).mean()
                loss_new_l = compute_fm_loss(ref_new, batch_l, noise, time).mean()

        # 论文公式 (2)，FM loss ≈ -log π，所以 log π(τ) ≈ -FM(τ)
        # margin = (FM_π(τ-) - FM_π(τ+))
        #        + λ * (FM_old(τ+) - FM_old(τ-))
        #        + (1-λ) * (FM_new(τ+) - FM_new(τ-))
        lam = args.lam
        margin = (loss_pi_l - loss_pi_w) \
               + lam * (loss_old_w - loss_old_l) \
               + (1 - lam) * (loss_new_w - loss_new_l)

        dual_dpo_loss = -F.logsigmoid(args.beta * margin)

        optimizer.zero_grad()
        dual_dpo_loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
        optimizer.step()

        losses_log.append(dual_dpo_loss.item())
        margins_log.append(margin.item())

        if step % LOG_FREQ == 0:
            avg_loss   = sum(losses_log[-LOG_FREQ:]) / LOG_FREQ
            avg_margin = sum(margins_log[-LOG_FREQ:]) / LOG_FREQ
            print(f"step {step:5d} | loss {avg_loss:.4f} | margin {avg_margin:+.4f} | β*margin {(args.beta * margin).item():+.4f}")

        if step in (50, 100, 200) or step % SAVE_FREQ == 0:
            save_path = out_dir / f"step_{step:06d}"
            policy.save_pretrained(str(save_path))
            _copy_processor_files(ckpt, save_path)
            print(f"[dual-dpo] Saved → {save_path}")

    final_path = out_dir / "final"
    policy.save_pretrained(str(final_path))
    _copy_processor_files(ckpt, final_path)
    print(f"[dual-dpo] Training done → {final_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Policy checkpoint to fine-tune")
    parser.add_argument("--ref-old-checkpoint", default=None, help="π_old reference (default: same as --checkpoint)")
    parser.add_argument("--ref-new-checkpoint", default=None, help="π_new reference (default: same as π_old)")
    parser.add_argument("--pairs-dir", default="/home/haodong/566/data/preference_pairs/all_tasks")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--beta", type=float, default=0.1, help="β: overall KL regularization strength")
    parser.add_argument("--lam", type=float, default=0.5, help="λ: mix weight for π_old (1=only π_old, 0=only π_new)")
    parser.add_argument("--lr", type=float, default=2e-6)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    train(args)
