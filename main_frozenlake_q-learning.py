import gymnasium as gym
import numpy as np
import random
import time
import os
import json
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tqdm import tqdm

# ==========================================
# ⚙️ CONFIGURATION (FROZENLAKE)
# ==========================================
ENV_NAME = "FrozenLake-v1"
MAP_NAME = "4x4"
IS_SLIPPERY = False         

TRAIN_EPISODES = 15000      
MAX_STEPS = 200

LEARNING_RATE = 0.8
DISCOUNT_RATE = 0.95

EPSILON_START = 1.0
EPSILON_DECAY = 0.0001      
EPSILON_MIN = 0.05

LLM_MAP_FILE = os.path.join("maps", "llm_map.json")


def load_llm_desc():
    """
    If maps/llm_map.json exists -> use it as desc.
    Else -> use map_name MAP_NAME.
    """
    if not os.path.exists(LLM_MAP_FILE):
        return None

    try:
        with open(LLM_MAP_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        rows = data.get("map")
        if not rows:
            return None
        return np.asarray([list(r) for r in rows], dtype="c")
    except Exception:
        return None


def make_env(render=False):
    desc = load_llm_desc()

    if render:
        if desc is not None:
            return gym.make(ENV_NAME, desc=desc, is_slippery=IS_SLIPPERY, render_mode="human")
        return gym.make(ENV_NAME, map_name=MAP_NAME, is_slippery=IS_SLIPPERY, render_mode="human")

    if desc is not None:
        return gym.make(ENV_NAME, desc=desc, is_slippery=IS_SLIPPERY)
    return gym.make(ENV_NAME, map_name=MAP_NAME, is_slippery=IS_SLIPPERY)


def save_plots(rewards):
    plt.figure(figsize=(10, 5))
    plt.plot(rewards, alpha=0.3, label="Raw Reward")

    window_size = 500
    if len(rewards) >= window_size:
        moving_avg = np.convolve(rewards, np.ones(window_size) / window_size, mode="valid")
        plt.plot(range(window_size - 1, len(rewards)), moving_avg, linewidth=2, label=f"Moving Avg ({window_size})")

    plt.title(f"Learning Progress ({ENV_NAME}) | slippery={IS_SLIPPERY}")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.legend()
    plt.grid(True, alpha=0.3)

    folder_path = "experiments"
    os.makedirs(folder_path, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{folder_path}/frozenlake_q-learning_metrics_{timestamp}.png"

    plt.savefig(filename)
    print(f"📊 Metrics saved to {filename}")
    plt.close()


def watch_agent(qtable=None, delay=1.0):
    env = make_env(render=True)
    state, info = env.reset()
    total_reward = 0.0

    print("\n🎬 Simulation Started...")

    for _ in range(MAX_STEPS):
        if qtable is None:
            action = env.action_space.sample()
        else:
            action = int(np.argmax(qtable[state, :]))

        new_state, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        state = new_state

        time.sleep(delay)
        if terminated or truncated:
            break

    print(f"🏁 Episode finished. Total Score: {total_reward}\n")
    env.close()


def train_agent():
    env = make_env(render=False)

    state_size = env.observation_space.n
    action_size = env.action_space.n
    qtable = np.zeros((state_size, action_size), dtype=np.float32)

    epsilon = EPSILON_START
    rewards_history = []

    print(f"🔄 Training for {TRAIN_EPISODES} episodes...")

    for _ in tqdm(range(TRAIN_EPISODES)):
        state, info = env.reset()
        episode_reward = 0.0

        for _ in range(MAX_STEPS):
            if random.uniform(0, 1) < epsilon:
                action = env.action_space.sample()
            else:
                action = int(np.argmax(qtable[state, :]))

            new_state, reward, terminated, truncated, info = env.step(action)

            current_q = qtable[state, action]
            max_future_q = np.max(qtable[new_state, :])
            qtable[state, action] = current_q + LEARNING_RATE * (
                float(reward) + DISCOUNT_RATE * max_future_q - current_q
            )

            state = new_state
            episode_reward += float(reward)

            if terminated or truncated:
                break

        rewards_history.append(episode_reward)
        epsilon = max(EPSILON_MIN, epsilon - EPSILON_DECAY)

    env.close()

    save_plots(rewards_history)
    np.save("qtable_frozenlake.npy", qtable)
    print("✅ Saved Q-table to qtable_frozenlake.npy")
    return qtable


if __name__ == "__main__":
    print(f"🧊 Q-Learning with Metrics ({ENV_NAME}) | map={MAP_NAME} | slippery={IS_SLIPPERY}")

    if os.path.exists(LLM_MAP_FILE):
        print(f"✅ LLM map detected: {LLM_MAP_FILE} (FrozenLake will use it)")
    else:
        print(f"ℹ️ No LLM map found at {LLM_MAP_FILE} (FrozenLake will use default map_name={MAP_NAME})")

    input("\n❌ Press [Enter] to watch UNTRAINED agent...")
    watch_agent(qtable=None, delay=0.25)

    input("💪 Press [Enter] to TRAIN and generate plots...")
    trained_qtable = train_agent()
    print("✅ Training Complete! Check experiments/*.png")

    while True:
        input("🏆 Press [Enter] to watch TRAINED agent...")
        watch_agent(qtable=trained_qtable, delay=0.25)
