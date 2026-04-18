"""快速测试：跑 N 次 rollout，统计成功率"""
import argparse, math, pathlib, sys
sys.path.insert(0, '/home/haodong/openpi_memory/third_party/libero')
import numpy as np
import torch
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.processor.converters import transition_to_policy_action, policy_action_to_transition

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", default="/home/haodong/566/checkpoints/smolvla_dpo_beta05/step_000100")
parser.add_argument("--suite",      default="libero_goal")
parser.add_argument("--task",       default="open the middle drawer of the cabinet")
parser.add_argument("--rollouts",   type=int, default=10)
parser.add_argument("--gpu",        type=int, default=0)
args = parser.parse_args()

import os; os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

CHECKPOINT_DIR = pathlib.Path(args.checkpoint)
TASK_SUITE     = args.suite
TASK_NAME      = args.task
N_ROLLOUTS     = args.rollouts
MAX_STEPS      = 220
NUM_STEPS_WAIT = 10
DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"

def quat2axisangle(quat):
    quat[3] = float(np.clip(quat[3], -1, 1))
    den = math.sqrt(1.0 - quat[3]**2)
    if math.isclose(den, 0.0): return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den

def hdf5_to_task_instruction(full_desc: str) -> str:
    """Match the truncation done in convert_data_smolvla.py"""
    parts = full_desc.replace(" ", "_").split("_", 2)
    if len(parts) >= 3:
        return parts[2].replace("_", " ")
    return full_desc

def get_state(obs):
    return np.concatenate([obs["robot0_eef_pos"].astype(np.float32),
                           quat2axisangle(obs["robot0_eef_quat"]).astype(np.float32),
                           obs["robot0_gripper_qpos"].astype(np.float32)])

print("Loading policy...")
policy = SmolVLAPolicy.from_pretrained(str(CHECKPOINT_DIR), local_files_only=True).to(DEVICE).eval()
preprocessor, postprocessor = make_pre_post_processors(
    policy.config, pretrained_path=str(CHECKPOINT_DIR)
)
print("Policy and processors loaded.")

suite = benchmark.get_benchmark_dict()[TASK_SUITE]()
matches = [(i, suite.get_task(i).language) for i in range(suite.get_num_tasks())
           if TASK_NAME.lower() in suite.get_task(i).language.lower()]
if len(matches) == 0:
    raise ValueError(f"No task matched '{TASK_NAME}' in {TASK_SUITE}")
if len(matches) > 1:
    raise ValueError(f"Ambiguous match for '{TASK_NAME}': {[m[1] for m in matches]}")
TASK_ID   = matches[0][0]
task_desc = matches[0][1]
print(f"Matched task id={TASK_ID}: {task_desc}")
task        = suite.get_task(TASK_ID)
init_states = suite.get_task_init_states(TASK_ID)

bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
env.seed(42)

successes = 0
for i in range(N_ROLLOUTS):
    policy.reset()
    env.reset()
    obs = env.set_init_state(init_states[i % len(init_states)])
    done = False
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

        # preprocess: normalize + tokenize + add batch dim + move to device
        obs_processed = preprocessor(raw_obs)

        action_raw = policy.select_action(obs_processed)

        # postprocess: unnormalize action + move to cpu
        action = postprocessor(action_raw)
        action_np = action.squeeze(0).cpu().numpy() if isinstance(action, torch.Tensor) else np.array(action)

        obs, _, done, _ = env.step(action_np.tolist())
        if done: break

    successes += int(done)
    print(f"  rollout {i+1}/{N_ROLLOUTS}: {'SUCCESS' if done else 'FAIL'}")

print(f"\nSuccess rate: {successes}/{N_ROLLOUTS} = {successes/N_ROLLOUTS*100:.0f}%")
env.close()
