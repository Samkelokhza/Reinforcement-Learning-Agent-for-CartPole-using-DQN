import gymnasium as gym
import numpy as np
import random
from collections import deque
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

# ============================================================
# 1. Hyperparameters
# ============================================================
ENV_NAME        = "CartPole-v1"
GAMMA           = 0.99        # discount factor
LR              = 1e-3        # learning rate
BATCH_SIZE      = 64
BUFFER_SIZE     = 50_000
MIN_BUFFER      = 1_000       # min samples before learning starts
EPS_START       = 1.0         # initial exploration rate
EPS_END         = 0.01        # final exploration rate
EPS_DECAY       = 0.995       # per-episode decay
TARGET_UPDATE   = 10          # episodes between target network syncs
NUM_EPISODES    = 500
MAX_STEPS       = 500
HIDDEN          = 128
DEVICE          = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# 2. Q-Network: maps state -> Q-values for each action
# ============================================================
class QNetwork(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)

# ============================================================
# 3. Experience Replay Buffer
#    Breaks correlation between consecutive samples
# ============================================================
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        s, a, r, s2, d = zip(*batch)
        return (np.array(s, dtype=np.float32),
                np.array(a, dtype=np.int64),
                np.array(r, dtype=np.float32),
                np.array(s2, dtype=np.float32),
                np.array(d, dtype=np.float32))

    def __len__(self):
        return len(self.buffer)

# ============================================================
# 4. DQN Agent
# ============================================================
class DQNAgent:
    def __init__(self, obs_dim, n_actions):
        self.n_actions = n_actions
        self.policy_net = QNetwork(obs_dim, n_actions).to(DEVICE)
        self.target_net = QNetwork(obs_dim, n_actions).to(DEVICE)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=LR)
        self.loss_fn   = nn.MSELoss()
        self.buffer    = ReplayBuffer(BUFFER_SIZE)
        self.epsilon   = EPS_START

    def select_action(self, state):
        """ε-greedy: explore with prob ε, otherwise exploit."""
        if random.random() < self.epsilon:
            return random.randrange(self.n_actions)
        with torch.no_grad():
            s = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            return int(self.policy_net(s).argmax(dim=1).item())

    def learn(self):
        """One gradient step on a random mini-batch from replay."""
        if len(self.buffer) < MIN_BUFFER:
            return None

        s, a, r, s2, d = self.buffer.sample(BATCH_SIZE)
        s  = torch.tensor(s,  device=DEVICE)
        a  = torch.tensor(a,  device=DEVICE)
        r  = torch.tensor(r,  device=DEVICE)
        s2 = torch.tensor(s2, device=DEVICE)
        d  = torch.tensor(d,  device=DEVICE)

        # Current Q-values for chosen actions
        q_values = self.policy_net(s).gather(1, a.unsqueeze(1)).squeeze(1)

        # Target: r + γ * max_a' Q_target(s', a')   (0 if terminal)
        with torch.no_grad():
            max_next_q = self.target_net(s2).max(dim=1)[0]
            targets = r + GAMMA * max_next_q * (1.0 - d)

        loss = self.loss_fn(q_values, targets)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
        self.optimizer.step()

        return loss.item()

    def update_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def decay_epsilon(self):
        self.epsilon = max(EPS_END, self.epsilon * EPS_DECAY)

# ============================================================
# 5. Training Loop
# ============================================================
def train():
    env = gym.make(ENV_NAME)
    obs_dim    = env.observation_space.shape[0]
    n_actions  = env.action_space.n

    agent = DQNAgent(obs_dim, n_actions)

    episode_rewards = []
    losses          = []

    for ep in range(1, NUM_EPISODES + 1):
        state, _ = env.reset()
        total_reward = 0.0

        for step in range(MAX_STEPS):
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            agent.buffer.push(state, action, reward, next_state, float(done))
            loss = agent.learn()
            if loss is not None:
                losses.append(loss)

            state = next_state
            total_reward += reward
            if done:
                break

        agent.decay_epsilon()

        if ep % TARGET_UPDATE == 0:
            agent.update_target()

        episode_rewards.append(total_reward)

        if ep % 20 == 0:
            avg = np.mean(episode_rewards[-20:])
            print(f"Ep {ep:4d} | reward {total_reward:6.1f} | "
                  f"avg(20) {avg:6.1f} | ε {agent.epsilon:.3f} | "
                  f"loss {np.mean(losses[-200:]):.4f}" if losses else "")

        # Early stopping: solved CartPole (avg >= 475 over 100 eps)
        if len(episode_rewards) >= 100 and np.mean(episode_rewards[-100:]) >= 475:
            print(f"\n✅ Solved at episode {ep} "
                  f"(avg last 100: {np.mean(episode_rewards[-100:]):.1f})")
            break

    env.close()
    return agent, episode_rewards, losses

# ============================================================
# 6. Evaluation & Visualization
# ============================================================
def evaluate(agent, n_episodes=5, render=False):
    env = gym.make(ENV_NAME, render_mode="human" if render else None)
    scores = []
    for _ in range(n_episodes):
        state, _ = env.reset()
        total, done = 0.0, False
        while not done:
            with torch.no_grad():
                s = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
                action = int(agent.policy_net(s).argmax(dim=1).item())
            state, r, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total += r
        scores.append(total)
    env.close()
    print(f"Evaluation scores: {scores} | mean={np.mean(scores):.1f}")
    return scores

def plot_results(rewards, losses):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    axes[0].plot(rewards, alpha=0.4, label="episode reward")
    if len(rewards) >= 20:
        moving = np.convolve(rewards, np.ones(20)/20, mode="valid")
        axes[0].plot(range(19, len(rewards)), moving,
                     color="red", label="moving avg (20)")
    axes[0].set_xlabel("Episode"); axes[0].set_ylabel("Reward")
    axes[0].set_title("Learning Curve"); axes[0].legend(); axes[0].grid(True)

    if losses:
        axes[1].plot(losses, alpha=0.3)
        axes[1].set_xlabel("Gradient step"); axes[1].set_ylabel("Loss")
        axes[1].set_title("TD Loss"); axes[1].grid(True)

    plt.tight_layout()
    plt.savefig("dqn_cartpole_results.png", dpi=120)
    plt.show()

# ============================================================
# 7. Entry point
# ============================================================
if __name__ == "__main__":
    agent, rewards, losses = train()
    evaluate(agent, n_episodes=5, render=False)
    plot_results(rewards, losses)
    torch.save(agent.policy_net.state_dict(), "dqn_cartpole.pth")
    print("Model saved to dqn_cartpole.pth")
