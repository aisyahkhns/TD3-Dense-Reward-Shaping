# Lite6 Reach (TD3 + HER) — PyBullet + PandaGym (with Action Noise)

This repository contains my robotics reinforcement learning project that trains a **goal-conditioned reaching policy** for a **Lite6 robotic arm** in simulation using **TD3 + HER** (Stable-Baselines3) on **PyBullet + PandaGym**. The training setup uses **action noise** to encourage exploration in continuous control.

---

## Key Features
- Goal-conditioned RL for reaching / manipulation-style control
- **TD3 + HER** (Stable-Baselines3) for improved stability and sample efficiency
- **Action noise** during training for exploration (continuous action space)
- Custom reach environment with goal sampling, dense reward, and success criteria
- Training + testing scripts, logging, and model checkpoint saving

---

## Repository Contents
- `train_lite6_reach.py` — training script (**TD3 + HER**, **action noise**, logging, checkpoint saving)
- `test_lite6_reach.py` — testing/evaluation script (load checkpoint and run episodes)
- `reach_env.py` — custom reach task (goal sampling + dense reward + success definition)
- `lite6_tasks.py` — Lite6 task wrapper (`RobotTaskEnv` / task selection)
- `custom_lite6.py` — Lite6 robot definition (URDF loading, action space, control/IK)
- `td3-Lite6Reach-v45.pkl` — example trained model checkpoint (if included)

---

## Requirements
- Python **3.9+** (recommended)
- `numpy`
- `gymnasium`
- `pybullet`
- `panda-gym`
- `stable-baselines3`

Install dependencies:
```bash
pip install numpy gymnasium pybullet panda-gym stable-baselines3

Optional (recommended) — TensorBoard:

pip install tensorboard


⸻

URDF / Assets Notes (Important)

The robot is loaded from a URDF path defined in custom_lite6.py (e.g., urdf/urdf/lite6.urdf).
If you encounter pybullet.error: Cannot load URDF file, please verify:
	1.	the URDF file exists in the expected path
	2.	all mesh files referenced by the URDF are present
	3.	the working directory matches your relative paths

⸻

How It Works (High Level)

Environment (Goal-Conditioned Reach)

The environment samples a target goal and the agent must move the Lite6 end-effector to reach it.
Typical components:
	•	observation includes state + desired goal (+ achieved goal for HER)
	•	reward is dense (distance-based), optionally with step/action penalties
	•	success is defined by a distance threshold (tolerance)

Algorithm (TD3 + HER)
	•	TD3 improves training stability using:
	•	twin critics (min-Q to reduce overestimation)
	•	target policy smoothing
	•	delayed actor updates
	•	HER relabels failed trajectories with achieved goals to learn effectively in goal-based tasks.

Exploration (Action Noise)

During training, the agent uses action noise (e.g., NormalActionNoise) to explore continuous actions. This helps the policy discover successful behaviors more reliably, especially early in training.

⸻

Training

Run:

python train_lite6_reach.py

What to expect:
	•	model checkpoints saved periodically / at the end (e.g., td3-Lite6Reach-v45.pkl)
	•	training logs printed to console
	•	optional TensorBoard logs if enabled in the script

Monitor with TensorBoard (if logging is enabled)

tensorboard --logdir <your_log_dir>


⸻

Testing / Evaluation

Run:

python test_lite6_reach.py

Recommended evaluation settings:
	•	use deterministic actions (no exploration noise)
	•	report:
	•	success_rate
	•	average episode_length
	•	final distance_to_goal statistics (if you log it)

Tip: If your reward includes step penalties, success_rate is often more meaningful than raw episode return.


⸻

Reproducibility

To improve reproducibility:
	•	fix random seeds (Python/NumPy/PyTorch + environment)
	•	log hyperparameters (learning rate, batch size, gamma, tau, noise parameters)
	•	save model checkpoints and evaluation summaries

⸻

Acknowledgements

This project builds on widely used open-source tools and research:
	•	Stable-Baselines3 for TD3 implementation and training utilities
	•	HER: Andrychowicz et al., Hindsight Experience Replay
	•	TD3: Fujimoto et al., Addressing Function Approximation Error in Actor-Critic Methods
	•	PyBullet for physics simulation
	•	PandaGym for robotics environments and goal-conditioned task structure

⸻

Author

Huda Aisyah Khoirunissa

