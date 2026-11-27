import gymnasium as gym 
# PPO (Proximal Policy Optimization)
from stable_baselines3 import PPO

# 1.Train withour rendering
train_env = gym.make("CartPole-v1", render_mode="human" )
# MlpPolicy = Multi-Layer This feed-forward (positions, angles, velocities)
# verbose=1 is print progress table
model = PPO("MlpPolicy", train_env, verbose=1)
model.learn(total_timesteps=25_000)
train_env.close()

# 2. Open a windown and watch the trained agent balance the pole
test_env =gym.make("CartPole-v1", render_mode="human")
obs, info = test_env.reset(seed=42)

for _ in range(1000):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = test_env.step(action)
    if terminated or truncated:
        obs, info = test_env.reset()

test_env.close()
