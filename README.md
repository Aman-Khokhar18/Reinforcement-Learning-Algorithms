# Reinforcement Learning Algorithms (Gymnasium)

This repository contains **basic implementations of core Reinforcement Learning (RL) algorithms** using the **Gymnasium** framework.  
The primary goal of this project is to build a **clear and practical understanding** of foundational RL methods by implementing them from scratch with minimal abstractions.

The implementations focus on **clarity, correctness, and learning**, rather than performance optimizations.

---

## 📌 Implemented Algorithms

### 1. Temporal Difference (TD) Learning
- TD(0) for state-value function estimation
- Online learning using bootstrapping
- Suitable for understanding value prediction without a full model

---

### 2. Q-Learning
- Off-policy, model-free value-based algorithm
- Learns optimal action-value function using ε-greedy exploration
- Demonstrates convergence to optimal policies in discrete environments

---

### 3. Deep Q-Learning (DQN)
- Extension of Q-learning using neural networks
- Uses experience replay and target networks
- Handles larger or continuous state spaces
- Implemented using PyTorch

---

### 4. Actor-Critic
- Combines policy-based (Actor) and value-based (Critic) methods
- Actor updates the policy directly
- Critic estimates the value function to reduce variance
- Demonstrates the bridge between value-based and policy-gradient methods

---

## 🧰 Frameworks & Tools
- **Python**
- **Gymnasium**
- **NumPy**
- **PyTorch** (for Deep Q-Learning and Actor-Critic)

---

## 🎯 Environments
The algorithms are tested on standard Gymnasium environments such as:
- CartPole
- FrozenLake
- Lunar Lander


