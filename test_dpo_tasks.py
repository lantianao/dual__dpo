"""
测试 4 个 DPO task 的成功率，每个任务 10 次 rollout
task0 (bowl):   libero_spatial task_id=0  (pick up the black bowl between plate and ramekin)  baseline=60%
task1 (drawer): libero_goal    task_id=0  (open the middle drawer of the cabinet)             baseline=40%
task2 (push):   libero_goal    task_id=5  (push the plate to the front of the stove)          baseline=40%
task3 (stove):  libero_goal    task_id=1  (put the bowl on the stove)                         baseline=40%
"""
import argparse, math, pathlib, sys
sys.path.insert(0, '/home/haodong/openpi_memory/third_party/libero')
import numpy as np
import torch
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors

_parser = argparse.ArgumentParser()
_parser.add_argument("--checkpoint", default="/home/haodong/566/checkpoints/smolvla_base_multitask_30k/checkpoints/015000/pretrained_model")
_parser.add_argument("--n-rollouts", type=int, default=10)
_args, _ = _parser.parse_known_args()

CHECKPOINT_DIR = pathlib.Path(_args.checkpoint)
N_ROLLOUTS     = _args.n_rollouts
MAX_STEPS      = 220
NUM_STEPS_WAIT = 10
DEVICE         = "cuda:0" if torch.cuda.is_available() else "cpu"

DPO_TASKS = [
    ("libero_spatial", 0),  # pick up the black bowl between plate and ramekin  baseline=40%
    ("libero_goal",    0),  # open the middle drawer of the cabinet              baseline=60%
    ("libero_goal",    5),  # push the plate to the front of the stove           baseline=40%
    ("libero_goal",    1),  # put the bowl on the stove                          baseline=50%
]

def quat2axisangle(quat):
    quat[3] = float(np.clip(quat[3], -1, 1))
    den = math.sqrt(1.0 - quat[3]**2)
    if math.isclose(den, 0.0): return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den

def get_state(obs):
    return np.concatenate([obs["robot0_eef_pos"].astype(np.float32),
                           quat2axisangle(obs["robot0_eef_quat"]).astype(np.float32),
                           obs["robot0_gripper_qpos"].astype(np.float32)])

print("Loading policy...")
policy = SmolVLAPolicy.from_pretrained(str(CHECKPOINT_DIR), local_files_only=True).to(DEVICE).eval()
preprocessor, postprocessor = make_pre_post_processors(
    policy.config, pretrained_path=str(CHECKPOINT_DIR)
)
print("Policy loaded.\n")

import pandas as pd
_tasks_df = pd.read_parquet("/data/haodong/data_DPO/libero_all_smolvla/meta/tasks.parquet")
_task_names = list(_tasks_df.index)

results = {}

for suite_name, task_id in DPO_TASKS:
    suite = benchmark.get_benchmark_dict()[suite_name]()
    task  = suite.get_task(task_id)
    init_states = suite.get_task_init_states(task_id)

    full_desc = task.language
    # Prefer exact match first, then substring
    task_desc = next((name for name in _task_names if name == full_desc), None)
    if task_desc is None:
        task_desc = next((name for name in _task_names if full_desc in name), None)
    if task_desc is None:
        task_desc = next((name for name in _task_names if name in full_desc), full_desc)
    print(f"=== {suite_name} task_id={task_id} ===")
    print(f"  benchmark: {full_desc}")
    print(f"  training:  {task_desc}")

    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
    env.seed(42)

    successes = 0
    for i in range(N_ROLLOUTS):
        policy.reset()
        env.reset()
        obs = env.set_init_state(init_states[i % len(init_states)])

        for t in range(MAX_STEPS + NUM_STEPS_WAIT):
            if t < NUM_STEPS_WAIT:
                obs, _, _, _ = env.step([0,0,0,0,0,0,-1])
                continue

            img   = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
            wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
            state = get_state(obs)

            raw_obs = {
                "observation.images.camera1": torch.from_numpy(img).float().permute(2,0,1) / 255.0,
                "observation.images.camera2": torch.from_numpy(wrist).float().permute(2,0,1) / 255.0,
                "observation.state":          torch.from_numpy(state),
                "task":                       task_desc,
            }
            obs_processed = preprocessor(raw_obs)
            action_raw = policy.select_action(obs_processed)
            action = postprocessor(action_raw)
            action_np = action.squeeze(0).cpu().numpy() if isinstance(action, torch.Tensor) else np.array(action)
            obs, _, done, _ = env.step(action_np.tolist())
            if done: break

        successes += int(done)
        print(f"  rollout {i+1:02d}/{N_ROLLOUTS}: {'SUCCESS' if done else 'FAIL'}")

    env.close()
    rate = successes / N_ROLLOUTS * 100
    results[f"{suite_name}/task{task_id}"] = (successes, N_ROLLOUTS, rate)
    print(f"  --> {successes}/{N_ROLLOUTS} = {rate:.0f}%\n")

BASELINES = {"bowl": 60, "drawer": 40, "push": 40, "stove": 40}
TASK_NAMES = ["bowl", "drawer", "push", "stove"]
print("=" * 50)
print(f"Summary ({CHECKPOINT_DIR.name}):")
for (k, (s, n, r)), name in zip(results.items(), TASK_NAMES):
    b = BASELINES[name]
    mark = "✓" if r > b else ("=" if r == b else "✗")
    print(f"  {name:8s} ({k:30s}): {s}/{n} = {r:.0f}%  baseline={b}%  {mark}")
