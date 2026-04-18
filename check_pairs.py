"""检查 preference pairs 质量：计算 base model 对每对 winner/loser 的 FM loss"""
import json, pathlib, sys, numpy as np, torch
sys.path.insert(0, '/home/haodong/openpi_memory/third_party/libero')

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "2"

CKPT       = "/home/haodong/566/checkpoints/smolvla_base_multitask_30k/checkpoints/015000/pretrained_model"
PAIRS_DIRS = [
    "/home/haodong/566/data/preference_pairs_v2/black_bowl",
    "/home/haodong/566/data/preference_pairs_v2/middle_drawer",
    "/home/haodong/566/data/preference_pairs_v2/push_plate",
]
STATS_PATH = pathlib.Path("/data/haodong/data_DPO/libero_all_smolvla/meta/stats.json")
CHUNK_SIZE = 50
STEPS      = 4

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK

device = "cuda"
policy = SmolVLAPolicy.from_pretrained(CKPT, local_files_only=True).to(device).eval()
tokenizer = policy.model.vlm_with_expert.processor.tokenizer

import json as _json
stats_raw = _json.loads(STATS_PATH.read_text())
stats = {k: {"mean": np.array(v["mean"], np.float32),
             "std":  np.clip(np.array(v["std"], np.float32), 1e-6, None)}
         for k, v in stats_raw.items() if k in ("observation.state", "action")}

def load_traj(path, task_desc):
    d = np.load(str(path))
    cam1, cam2, states, actions = d["images_cam1"], d["images_cam2"], d["states"], d["actions"]
    T = len(actions)
    idxs = np.linspace(0, T-1, min(STEPS, T), dtype=int)
    imgs1, imgs2, sts, acts = [], [], [], []
    for t in idxs:
        imgs1.append(torch.from_numpy(cam1[t]).float().permute(2,0,1) / 255.0)
        imgs2.append(torch.from_numpy(cam2[t]).float().permute(2,0,1) / 255.0)
        st = (states[t] - stats["observation.state"]["mean"]) / stats["observation.state"]["std"]
        sts.append(torch.from_numpy(st).float())
        end = min(t+CHUNK_SIZE, T)
        chunk = actions[t:end].copy()
        if len(chunk) < CHUNK_SIZE:
            chunk = np.concatenate([chunk, np.zeros((CHUNK_SIZE-len(chunk), chunk.shape[1]), np.float32)])
        chunk = (chunk - stats["action"]["mean"]) / stats["action"]["std"]
        acts.append(torch.from_numpy(chunk).float())
    N = len(idxs)
    enc = tokenizer(task_desc, return_tensors="pt", padding="max_length", max_length=48, truncation=True)
    batch = {
        "observation.images.camera1": torch.stack(imgs1).to(device),
        "observation.images.camera2": torch.stack(imgs2).to(device),
        "observation.state":          torch.stack(sts).to(device),
        "action":                     torch.stack(acts).to(device),
        OBS_LANGUAGE_TOKENS:          enc["input_ids"].to(device).expand(N, -1),
        OBS_LANGUAGE_ATTENTION_MASK:  enc["attention_mask"].bool().to(device).expand(N, -1),
    }
    return batch, N

print(f"\n{'='*60}")
print(f"{'Task':<30} {'pair':>4} {'FM_winner':>10} {'FM_loser':>10} {'diff(+好)':>10} {'ok':>4}")
print(f"{'='*60}")

for pairs_dir in PAIRS_DIRS:
    p = pathlib.Path(pairs_dir)
    meta_file = p / "metadata.json"
    if meta_file.exists():
        meta = json.loads(meta_file.read_text())
    else:
        meta = [{"pair_id": int(d.name.split("_")[1]),
                 "task_desc": (d/"task.txt").read_text().strip()}
                for d in sorted(p.glob("pair_*"))
                if (d/"winner.npz").exists() and (d/"loser.npz").exists()]

    diffs = []
    for m in meta:
        pid = m["pair_id"]
        task_desc = m.get("task_desc", (p/f"pair_{pid:04d}/task.txt").read_text().strip())
        w_path = p / f"pair_{pid:04d}/winner.npz"
        l_path = p / f"pair_{pid:04d}/loser.npz"
        with torch.no_grad():
            bw, _ = load_traj(w_path, task_desc)
            bl, _ = load_traj(l_path, task_desc)
            noise_shape = (bw["action"].shape[0], CHUNK_SIZE, policy.config.max_action_dim)
            noise = policy.model.sample_noise(noise_shape, device)
            time  = policy.model.sample_time(bw["action"].shape[0], device)
            lw, _ = policy.forward(bw, noise=noise, time=time, reduction="none")
            ll, _ = policy.forward(bl, noise=noise, time=time, reduction="none")
            fw = lw.mean().item()
            fl = ll.mean().item()
        diff = fl - fw  # 正数说明 loser loss 更高，pair 质量好
        diffs.append(diff)
        task_short = task_desc[:28]
        print(f"{task_short:<30} {pid:>4} {fw:>10.4f} {fl:>10.4f} {diff:>+10.4f} {'✓' if diff>0 else '✗':>4}")

    pos = sum(1 for d in diffs if d > 0)
    print(f"  → {p.name}: {pos}/{len(diffs)} pairs 质量合格, avg diff = {np.mean(diffs):+.4f}\n")
