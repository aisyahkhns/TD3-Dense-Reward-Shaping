import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '../panda-gym')) # the directory of 'panda-gym'
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import time
import gymnasium as gym
import panda_gym
import envs
from stable_baselines3 import DDPG, TD3
from stable_baselines3.common.vec_env.dummy_vec_env import DummyVecEnv
# import envs.uf_tasks.lite6_tasks  # Force registration to run

# target test environment
env_name = "Lite6Reach-v1"

env = gym.make(env_name, render_mode="human")
env = DummyVecEnv([lambda : env])
model = TD3.load("./lite6_custom/model/multi_point/td3-Lite6Reach-v45.pkl", device="cuda:0", env=env) # DDPG + HER ---> Multi Point Model
# model = DDPG.load("./lite6_custom/model/single_point/ddpg-Lite6Reach-v3.pkl", device="cuda:0", env=env) # DDPG + HER ---> Single Point Model

# test for 50 episodes:
episodes = 50
sum_score = 0.0

for episode in range(1, episodes+1):
    state = env.reset()
    done = False
    score = 0
    steps = 0
    while not done:
        steps = steps +1
        action, _states = model.predict(state)
        state, reward, done, info = env.step(action)
        score += reward
        env.render()
        time.sleep(0.2)
    print("Episode : {}, Score : {}".format(episode, score))
    sum_score = sum_score + score

print("***************************\nAverage score: {}\n***************************".format(sum_score/episodes))

env.close()