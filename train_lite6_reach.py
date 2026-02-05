import os
import sys
import numpy as np

# (Optional) helps reduce CPU oversubscription
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

sys.path.append(os.path.join(os.path.dirname(__file__), "../panda-gym"))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import gymnasium as gym
import envs.uf_tasks.lite6_tasks  # noqa: F401  (register envs)
import panda_gym  # noqa: F401

from collections import OrderedDict
from stable_baselines3 import TD3, HerReplayBuffer
from stable_baselines3.common.noise import NormalActionNoise

import torch


def main():
    # ---------- ENV ----------
    # For faster training, set render_mode=None. Keep rgb_array only if you really need visuals.
    env = gym.make("Lite6Reach-v1", render_mode="rgb_array")

    # ---------- DEVICE (GPU/CPU) ----------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("torch:", torch.__version__)
    print("cuda available:", torch.cuda.is_available())
    print("selected device:", device)
    if device == "cuda":
        print("gpu:", torch.cuda.get_device_name(0))

    # ---------- ACTION NOISE (exploration) ----------
    n_actions = env.action_space.shape[0]
    action_noise = NormalActionNoise(
        mean=np.zeros(n_actions),
        sigma=0.1 * np.ones(n_actions),  # try 0.05 if too noisy
    )

    # ---------- HYPERPARAMETERS ----------
    hyperparameters = OrderedDict([
        ("policy", "MultiInputPolicy"),
        ("batch_size", 512),
        ("buffer_size", 1_000_000),
        ("gamma", 0.98),
        ("learning_rate", 3e-4),
        ("learning_starts", 1000),
        ("policy_kwargs", dict(net_arch=[512, 512], n_critics=2)),
        ("replay_buffer_class", HerReplayBuffer),
        ("replay_buffer_kwargs", dict(goal_selection_strategy="future", n_sampled_goal=4)),
        ("tau", 0.005),
        ("policy_delay", 2),
        ("target_policy_noise", 0.2),
        ("target_noise_clip", 0.5),
        ("action_noise", action_noise),
    ])

    # ---------- MODEL ----------
    model = TD3(
        **hyperparameters,
        env=env,
        device=device,  # <--- force SB3 to use GPU if available
        verbose=1,
        tensorboard_log="lite6_custom/logs/td3-Lite6Reach-v45",
    )
    print("SB3 device:", model.device)

    # ---------- TRAIN ----------
    try:
        model.learn(total_timesteps=500_000)
    except KeyboardInterrupt:
        print("KeyboardInterrupt detected!")

    # ---------- SAVE ----------
    os.makedirs("./lite6_custom/model/multi_point", exist_ok=True)
    model.save("./lite6_custom/model/multi_point/td3-Lite6Reach-v45.pkl")

    env.close()


if __name__ == "__main__":
    main()