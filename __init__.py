# LITE6_GYM/envs/__init__.py

# This line imports and triggers the registration
from envs.uf_tasks import lite6_tasks
from gymnasium.envs.registration import register

register(
    id="Lite6Reach-v1",
    entry_point="envs.uf_tasks.lite6_tasks:Lite6ReachEnv",
    max_episode_steps=50,
)
