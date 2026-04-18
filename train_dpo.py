"""
Flow-Matching DPO fine-tuning for SmolVLA.

基于 Diffusion-DPO (Wallace et al. 2023) 的思想：
  FM loss ≈ -log π(y|x)，因此 log(π/π_ref) ≈ FM_loss_ref(y) - FM_loss_π(y)

DPO loss:
  L = -log σ(β * (logr_winner - logr_loser))
  where logr = FM_loss_ref(y|x) - FM_loss_π(y|x)

只训练 expert 层 (train_expert_only=True 默认冻结 VLM backbone)。

用法：
    conda run -n smolvla python train_dpo.py \
        --checkpoint /home/haodong/566/checkpoints/smolvla_base_multitask/checkpoints/020000/pretrained_model \
        --pairs-dir /home/haodong/566/data/preference_pairs \
        --steps 3000 --beta 0.1 --lr 5e-6
"""
import argparse
import json
import pathlib
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW

STATS_PATH   = pathlib.Path("/data/haodong/data_DPO/libero_all_smolvla/meta/stats.json")
OUTPUT_DIR   = pathlib.Path("/home/haodong/566/checkpoints/smolvla_dpo")
CHUNK_SIZE   = 50   # must match policy config
STEPS_PER_TRAJ = 8  # timesteps sampled per trajectory per iteration
LOG_FREQ     = 50
SAVE_FREQ    = 500


# ---------------------------------------------------------------------------
# Normalization helpers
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
# Batch construction
# ---------------------------------------------------------------------------

def load_trajectory(npz_path: pathlib.Path, stats, chunk_size: int, steps: int, device):
    """
    Load one trajectory npz and return a batch dict for policy.forward().

    Returns:
        batch: dict with keys expected by SmolVLAPolicy.forward()
        lang_tokens, lang_mask: tokenized task (shape (1, seq_len))
    """
    d = np.load(str(npz_path))
    cam1    = d["images_cam1"]   # (T, H, W, 3) uint8
    cam2    = d["images_cam2"]
    states  = d["states"]        # (T, 8) float32  -- raw env-space
    actions = d["actions"]       # (T, 7) float32  -- raw env-space
    T = len(actions)

    # Sample timesteps uniformly
    if T > steps:
        idxs = np.linspace(0, T - 1, steps, dtype=int)
    else:
        idxs = np.arange(T)

    cam1_list, cam2_list, state_list, action_list = [], [], [], []
    for t in idxs:
        # Image → (C, H, W) float [0, 1]
        c1 = torch.from_numpy(cam1[t]).float().permute(2, 0, 1) / 255.0
        c2 = torch.from_numpy(cam2[t]).float().permute(2, 0, 1) / 255.0

        # State: normalize
        st = normalize(states[t], stats, "observation.state")

        # Action chunk: pad to chunk_size, normalize
        end = min(t + chunk_size, T)
        chunk = actions[t:end].copy()
        if len(chunk) < chunk_size:
            pad = np.zeros((chunk_size - len(chunk), chunk.shape[1]), dtype=np.float32)
            chunk = np.concatenate([chunk, pad], axis=0)
        chunk = normalize(chunk, stats, "action")

        cam1_list.append(c1)
        cam2_list.append(c2)
        state_list.append(torch.from_numpy(st.copy()).float())
        action_list.append(torch.from_numpy(chunk).float())

    N = len(idxs)
    batch = {
        "observation.images.camera1": torch.stack(cam1_list).to(device),   # (N, C, H, W)
        "observation.images.camera2": torch.stack(cam2_list).to(device),
        "observation.state":          torch.stack(state_list).to(device),  # (N, 8)
        "action":                     torch.stack(action_list).to(device), # (N, chunk_size, 7)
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
    """Expand language tokens to match batch size N."""
    from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK
    N = batch["action"].shape[0]
    batch[OBS_LANGUAGE_TOKENS]         = lang_tokens.expand(N, -1)
    batch[OBS_LANGUAGE_ATTENTION_MASK] = lang_mask.expand(N, -1)
    return batch


# ---------------------------------------------------------------------------
# FM loss helpers
# ---------------------------------------------------------------------------

def compute_fm_loss(policy, batch, noise, time):
    """
    Compute flow-matching loss per sample (B,) using provided noise & time.
    Gradients flow through policy parameters.
    """
    per_sample, _ = policy.forward(batch, noise=noise, time=time, reduction="none")
    return per_sample  # (N,)


# ---------------------------------------------------------------------------
# Pair Dataset
# ---------------------------------------------------------------------------

class PreferencePairDataset:
    def __init__(self, pairs_dir: pathlib.Path):
        meta_file = pairs_dir / "metadata.json"
        if meta_file.exists():
            self.metadata = json.loads(meta_file.read_text())
        else:
            # Auto-discover pairs
            self.metadata = [
                {"pair_id": int(p.name.split("_")[1]), "task_desc": (p / "task.txt").read_text().strip()}
                for p in sorted(pairs_dir.glob("pair_*"))
                if (p / "winner.npz").exists() and (p / "loser.npz").exists()
            ]
        self.pairs_dir = pairs_dir
        print(f"[dataset] {len(self.metadata)} preference pairs loaded from {pairs_dir}")

    def __len__(self):
        return len(self.metadata)

    def sample(self):
        """Return a random (winner_path, loser_path, task_desc) tuple."""
        meta = random.choice(self.metadata)
        pid  = meta["pair_id"]
        pair_dir = self.pairs_dir / f"pair_{pid:04d}"
        return (
            pair_dir / "winner.npz",
            pair_dir / "loser.npz",
            meta.get("task_desc", (pair_dir / "task.txt").read_text().strip()),
        )


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(args):
    import os
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt   = pathlib.Path(args.checkpoint)
    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stats = load_stats(STATS_PATH)

    # Load policy to train
    print(f"[dpo] Loading policy from {ckpt}")
    policy = SmolVLAPolicy.from_pretrained(str(ckpt), local_files_only=True).to(device).train()

    # Load frozen reference policy (same checkpoint)
    print(f"[dpo] Loading reference policy (frozen)")
    ref_policy = SmolVLAPolicy.from_pretrained(str(ckpt), local_files_only=True).to(device).eval()
    for p in ref_policy.parameters():
        p.requires_grad_(False)

    tokenizer = policy.model.vlm_with_expert.processor.tokenizer

    # Only optimize trainable params (expert layers, frozen by policy config)
    trainable = [p for p in policy.parameters() if p.requires_grad]
    print(f"[dpo] Trainable params: {sum(p.numel() for p in trainable) / 1e6:.1f}M")

    optimizer = AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    dataset   = PreferencePairDataset(pathlib.Path(args.pairs_dir))

    losses_log = []
    margins_log = []

    for step in range(1, args.steps + 1):
        winner_path, loser_path, task_desc = dataset.sample()

        # Build batches
        batch_w, N_w = load_trajectory(winner_path, stats, CHUNK_SIZE, STEPS_PER_TRAJ, device)
        batch_l, N_l = load_trajectory(loser_path,  stats, CHUNK_SIZE, STEPS_PER_TRAJ, device)

        # Use the smaller N for both (same number of steps)
        N = min(N_w, N_l)
        for k in batch_w:
            batch_w[k] = batch_w[k][:N]
        for k in batch_l:
            batch_l[k] = batch_l[k][:N]

        lang_tokens, lang_mask = tokenize_task(task_desc, tokenizer, seq_len=48, device=device)
        batch_w = add_lang_tokens(batch_w, lang_tokens, lang_mask)
        batch_l = add_lang_tokens(batch_l, lang_tokens, lang_mask)

        # Sample same noise & time for policy and reference
        action_shape = (N, CHUNK_SIZE, policy.config.max_action_dim)
        noise = policy.model.sample_noise(action_shape, device)
        time  = policy.model.sample_time(N, device)

        # Policy forward (gradients)
        loss_pi_w = compute_fm_loss(policy, batch_w, noise, time).mean()
        loss_pi_l = compute_fm_loss(policy, batch_l, noise, time).mean()

        # Reference forward (no gradients)
        with torch.no_grad():
            loss_ref_w = compute_fm_loss(ref_policy, batch_w, noise, time).mean()
            loss_ref_l = compute_fm_loss(ref_policy, batch_l, noise, time).mean()

        # DPO loss: logr = FM_ref(y) - FM_π(y) ≈ log(π/π_ref)
        logr_w = loss_ref_w - loss_pi_w
        logr_l = loss_ref_l - loss_pi_l
        dpo_loss = -F.logsigmoid(args.beta * (logr_w - logr_l))

        optimizer.zero_grad()
        dpo_loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
        optimizer.step()

        losses_log.append(dpo_loss.item())
        margins_log.append((logr_w - logr_l).item())

        if step % LOG_FREQ == 0:
            avg_loss   = sum(losses_log[-LOG_FREQ:]) / LOG_FREQ
            avg_margin = sum(margins_log[-LOG_FREQ:]) / LOG_FREQ
            print(f"step {step:5d} | loss {avg_loss:.4f} | margin {avg_margin:+.4f} | "
                  f"logr_w {logr_w.item():+.4f} | logr_l {logr_l.item():+.4f}")

        if step in (50, 100, 200, 500) or step % SAVE_FREQ == 0:
            save_path = out_dir / f"step_{step:06d}"
            policy.save_pretrained(str(save_path))
            print(f"[dpo] Saved checkpoint → {save_path}")

    # Final save
    policy.save_pretrained(str(out_dir / "final"))
    print(f"[dpo] Training done. Final checkpoint → {out_dir / 'final'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--pairs-dir", default="/home/haodong/566/data/preference_pairs")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--gpu", type=int, default=1)
    args = parser.parse_args()
    train(args)
