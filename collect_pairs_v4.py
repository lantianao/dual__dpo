"""
collect_pairs_v4.py

收集更多 preference pairs，直接 append 到现有 preference_pairs 目录。
基于 v3，修改：
  - GPUs: 2, 3, 4 (避开 GPU 7 的 Run 12 训练)
  - 每任务 30 对
  - 输出追加到 /home/haodong/566/data/preference_pairs/{task_name}/
    从现有 pair_XXXX 编号之后继续
  - 删除 metadata.json（让训练脚本自动发现所有 pair_*）
"""

import math
import multiprocessing
import os
import pathlib
import sys
import time
import traceback

import numpy as np
import torch

CHECKPOINT   = "/home/haodong/566/checkpoints/smolvla_base_multitask_30k/checkpoints/015000/pretrained_model"
STATS_PATH   = pathlib.Path("/data/haodong/data_DPO/libero_all_smolvla/meta/stats.json")
OUTPUT_ROOT  = pathlib.Path("/home/haodong/566/data/preference_pairs")
LOG_PATH     = pathlib.Path("/home/haodong/566/collect_pairs_v4.log")

PAIRS_PER_TASK     = 30
ROLLOUTS_PER_STATE = 4
MAX_STEPS          = 220
NUM_STEPS_WAIT     = 10
CHUNK_SIZE         = 50
FM_STEPS           = 4

TASKS = [
    {"name": "black_bowl",    "suite": "libero_spatial", "query": "black bowl between", "gpu": 2},
    {"name": "middle_drawer", "suite": "libero_goal",    "query": "middle drawer",      "gpu": 3},
    {"name": "push_plate",    "suite": "libero_goal",    "query": "push the plate",     "gpu": 4},
]


def log(msg: str, log_path: pathlib.Path = LOG_PATH):
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with log_path.open("a", buffering=1) as f:
        f.write(line + "\n")


def quat2axisangle(quat):
    quat = quat.copy().astype(np.float64)
    quat[3] = float(np.clip(quat[3], -1, 1))
    den = math.sqrt(max(0.0, 1.0 - quat[3] ** 2))
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def get_state_from_obs(obs):
    return np.concatenate([
        obs["robot0_eef_pos"].astype(np.float32),
        quat2axisangle(obs["robot0_eef_quat"]).astype(np.float32),
        obs["robot0_gripper_qpos"].astype(np.float32),
    ])


def save_traj(path: pathlib.Path, cam1, cam2, states, actions):
    np.savez_compressed(
        str(path),
        images_cam1=np.array(cam1, dtype=np.uint8),
        images_cam2=np.array(cam2, dtype=np.uint8),
        states=np.array(states, dtype=np.float32),
        actions=np.array(actions, dtype=np.float32),
    )


def compute_traj_fm_loss(policy, traj_data: dict, stats: dict, device: str) -> float:
    from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK

    cam1      = traj_data["images_cam1"]
    cam2      = traj_data["images_cam2"]
    states    = traj_data["states"]
    actions   = traj_data["actions"]
    task_desc = traj_data["task_desc"]
    T = len(actions)
    idxs = np.linspace(0, T - 1, min(FM_STEPS, T), dtype=int)

    imgs1_list, imgs2_list, sts_list, acts_list = [], [], [], []
    for t in idxs:
        imgs1_list.append(torch.from_numpy(cam1[t]).float().permute(2, 0, 1) / 255.0)
        imgs2_list.append(torch.from_numpy(cam2[t]).float().permute(2, 0, 1) / 255.0)
        st = (states[t] - stats["observation.state"]["mean"]) / stats["observation.state"]["std"]
        sts_list.append(torch.from_numpy(st).float())
        end = min(t + CHUNK_SIZE, T)
        chunk = actions[t:end].copy()
        if len(chunk) < CHUNK_SIZE:
            pad = np.zeros((CHUNK_SIZE - len(chunk), chunk.shape[1]), dtype=np.float32)
            chunk = np.concatenate([chunk, pad])
        chunk = (chunk - stats["action"]["mean"]) / stats["action"]["std"]
        acts_list.append(torch.from_numpy(chunk).float())

    N = len(idxs)
    tokenizer = policy.model.vlm_with_expert.processor.tokenizer
    enc = tokenizer(task_desc, return_tensors="pt", padding="max_length", max_length=48, truncation=True)

    batch = {
        "observation.images.camera1": torch.stack(imgs1_list).to(device),
        "observation.images.camera2": torch.stack(imgs2_list).to(device),
        "observation.state":          torch.stack(sts_list).to(device),
        "action":                     torch.stack(acts_list).to(device),
        OBS_LANGUAGE_TOKENS:         enc["input_ids"].to(device).expand(N, -1),
        OBS_LANGUAGE_ATTENTION_MASK: enc["attention_mask"].bool().to(device).expand(N, -1),
    }

    with torch.no_grad():
        noise = policy.model.sample_noise((N, CHUNK_SIZE, policy.config.max_action_dim), device)
        time_t = policy.model.sample_time(N, device)
        loss_val, _ = policy.forward(batch, noise=noise, time=time_t, reduction="none")
        return loss_val.mean().item()


def do_rollout(env, policy, preprocessor, postprocessor, task_desc, init_state, device):
    policy.reset()
    env.reset()
    obs = env.set_init_state(init_state)
    cam1, cam2, states, actions = [], [], [], []
    done = False
    for t in range(MAX_STEPS + NUM_STEPS_WAIT):
        if t < NUM_STEPS_WAIT:
            obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
            continue
        img   = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        state = get_state_from_obs(obs)
        cam1.append(img.copy())
        cam2.append(wrist.copy())
        states.append(state)
        raw_obs = {
            "observation.images.camera1": torch.from_numpy(img).float().permute(2, 0, 1) / 255.0,
            "observation.images.camera2": torch.from_numpy(wrist).float().permute(2, 0, 1) / 255.0,
            "observation.state":          torch.from_numpy(state),
            "task":                       task_desc,
        }
        with torch.no_grad():
            action_norm = policy.select_action(preprocessor(raw_obs))
        action_env = postprocessor(action_norm).squeeze(0).cpu().numpy().astype(np.float32)
        actions.append(action_env)
        obs, _, done, _ = env.step(action_env.tolist())
        if done:
            break
    return {
        "images_cam1": np.array(cam1, dtype=np.uint8),
        "images_cam2": np.array(cam2, dtype=np.uint8),
        "states":      np.array(states, dtype=np.float32),
        "actions":     np.array(actions, dtype=np.float32),
        "success":     bool(done),
    }


def run_task(task_cfg: dict):
    task_name  = task_cfg["name"]
    suite_name = task_cfg["suite"]
    query      = task_cfg["query"]
    gpu_id     = task_cfg["gpu"]

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, "/home/haodong/openpi_memory/third_party/libero")

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors
    import json as _json

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    log(f"[{task_name}] Starting on GPU {gpu_id}")

    stats_raw = _json.loads(STATS_PATH.read_text())
    stats = {
        k: {
            "mean": np.array(v["mean"], dtype=np.float32),
            "std":  np.clip(np.array(v["std"], dtype=np.float32), 1e-6, None),
        }
        for k, v in stats_raw.items()
        if k in ("observation.state", "action")
    }

    policy = SmolVLAPolicy.from_pretrained(CHECKPOINT, local_files_only=True).to(device).eval()
    preprocessor, postprocessor = make_pre_post_processors(policy.config, pretrained_path=CHECKPOINT)
    log(f"[{task_name}] Policy loaded.")

    suite = benchmark.get_benchmark_dict()[suite_name]()
    matches = [(i, suite.get_task(i).language)
               for i in range(suite.get_num_tasks())
               if query.lower() in suite.get_task(i).language.lower()]
    if not matches:
        raise ValueError(f"[{task_name}] No task matched '{query}'")
    task_id, task_desc = matches[0]
    log(f"[{task_name}] Task: {task_desc}")

    task        = suite.get_task(task_id)
    init_states = suite.get_task_init_states(task_id)
    n_states    = len(init_states)

    bddl = (pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file)
    env  = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
    env.seed(42)

    out_dir = OUTPUT_ROOT / task_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Find starting pair index (append after existing pairs)
    existing = sorted(out_dir.glob("pair_*"))
    start_idx = len(existing)
    log(f"[{task_name}] Found {start_idx} existing pairs, will append from pair_{start_idx:04d}")

    # Remove metadata.json so training auto-discovers all pairs
    meta_file = out_dir / "metadata.json"
    if meta_file.exists():
        meta_file.unlink()
        log(f"[{task_name}] Removed metadata.json (will auto-discover all pairs)")

    pairs_collected = 0
    rng = np.random.default_rng(seed=123)  # different seed from v3 for variety
    indices = list(range(n_states)) * 10
    rng.shuffle(indices)

    for idx in indices:
        if pairs_collected >= PAIRS_PER_TASK:
            break

        log(f"[{task_name}] pair {pairs_collected+1}/{PAIRS_PER_TASK} | init_state[{idx}] ...")

        rollout_results = []
        try:
            for r in range(ROLLOUTS_PER_STATE):
                res = do_rollout(env, policy, preprocessor, postprocessor, task_desc, init_states[idx], device)
                rollout_results.append(res)
                log(f"[{task_name}]   rollout {r+1}: success={res['success']}")
        except Exception as e:
            log(f"[{task_name}] ERROR: {e}")
            continue

        successes = [r for r in rollout_results if r["success"]]
        failures  = [r for r in rollout_results if not r["success"]]

        if not successes or not failures:
            log(f"[{task_name}]   skip (all {'success' if not failures else 'fail'})")
            continue

        log(f"[{task_name}]   Computing FM losses ({len(successes)} wins, {len(failures)} fails)...")

        best_winner, best_winner_loss = None, float("inf")
        for r in successes:
            r["task_desc"] = task_desc
            try:
                fl = compute_traj_fm_loss(policy, r, stats, device)
                r["fm_loss"] = fl
                if fl < best_winner_loss:
                    best_winner_loss, best_winner = fl, r
            except Exception as e:
                log(f"[{task_name}]   WARN FM loss failed: {e}")

        worst_loser, worst_loser_loss = None, float("-inf")
        for r in failures:
            r["task_desc"] = task_desc
            try:
                fl = compute_traj_fm_loss(policy, r, stats, device)
                r["fm_loss"] = fl
                if fl > worst_loser_loss:
                    worst_loser_loss, worst_loser = fl, r
            except Exception as e:
                log(f"[{task_name}]   WARN FM loss failed: {e}")

        if best_winner is None or worst_loser is None:
            log(f"[{task_name}]   skip (FM loss failed)")
            continue

        log(f"[{task_name}]   winner={best_winner_loss:.4f} loser={worst_loser_loss:.4f} diff={worst_loser_loss-best_winner_loss:+.4f}")

        pair_id  = start_idx + pairs_collected
        pair_dir = out_dir / f"pair_{pair_id:04d}"
        pair_dir.mkdir(exist_ok=True)
        save_traj(pair_dir / "winner", best_winner["images_cam1"], best_winner["images_cam2"],
                  best_winner["states"], best_winner["actions"])
        save_traj(pair_dir / "loser",  worst_loser["images_cam1"], worst_loser["images_cam2"],
                  worst_loser["states"], worst_loser["actions"])
        (pair_dir / "task.txt").write_text(task_desc)

        log(f"[{task_name}] SAVED pair_{pair_id:04d}")
        pairs_collected += 1

    env.close()
    total_now = start_idx + pairs_collected
    log(f"[{task_name}] DONE: added {pairs_collected} pairs → total {total_now} pairs in {out_dir}")
    return {"task_name": task_name, "added": pairs_collected, "total": total_now}


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("w") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] collect_pairs_v4.py starting\n")

    log(f"Appending to: {OUTPUT_ROOT}")
    log(f"Pairs to add per task: {PAIRS_PER_TASK}")

    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(processes=len(TASKS)) as pool:
        results = pool.map(run_task, TASKS)

    log("\n" + "=" * 60)
    log("SUMMARY")
    for r in results:
        log(f"  {r['task_name']:<20} added={r['added']}  total={r['total']}")
    log("=" * 60)


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    main()
