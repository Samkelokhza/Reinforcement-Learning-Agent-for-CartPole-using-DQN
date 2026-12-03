# Reinforcement Learning Agent for CartPole using DQN

A complete implementation of a **Deep Q-Network (DQN)** agent that learns to solve the classic `CartPole-v1` environment from OpenAI Gymnasium. 

This project demonstrates core reinforcement learning (RL) concepts, including Q-learning, experience replay, target networks, and the exploration vs. exploitation trade-off.

##  Project Overview
The objective of the CartPole environment is to balance a pole on a cart by moving the cart left or right. The agent receives a reward of +1 for every step the pole remains upright. The environment is considered "solved" when the agent achieves an average reward of 475 over 100 consecutive episodes.

This implementation uses PyTorch to build and train the neural networks that approximate the Q-values.

## Key Features & RL Concepts
*   **Deep Q-Network (DQN):** Uses a neural network to map continuous state spaces (cart position, velocity, pole angle, etc.) to discrete action values.
*   **Experience Replay Buffer:** Stores past transitions `(state, action, reward, next_state, done)` in a memory buffer and samples random mini-batches to break the correlation between consecutive experiences, stabilizing training.
*   **Target Network:** Utilizes a separate, slowly updated network to calculate target Q-values, preventing the "moving target" problem and stabilizing learning.
*   **ε-Greedy Exploration:** Balances exploration (taking random actions) and exploitation (taking the best-known action) by decaying the epsilon value over time.
*   **Early Stopping:** Automatically stops training once the environment is solved (average reward ≥ 475 over 100 episodes).

## Prerequisites
Before running the project, ensure you have **Python 3.8+** installed on your system. 

