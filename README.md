# An Investigation of RL-Based Optimization  
## A Case Study on TL;DR via RLHF

<p align="center">
  <!-- Insert figure here -->
  <img src="figures/Pipeline.png" width="100%">
</p>

This repository provides the code implementation for the paper:

> **An Investigation of RL-Based Optimization: A Case Study on TL;DR via RLHF**

We systematically study different reinforcement learning–based optimization strategies for abstractive summarization on the TL;DR task, with a particular focus on reward design, reward hacking behavior, and the use of large language models (LLMs) as evaluators.

---

## Repository Structure

```text
.
├── sft/            # Supervised Fine-Tuning (SFT) training
├── ppo_base/       # PPO training with the baseline reward model
├── ppo_reward/     # PPO training with the improved reward design
├── ppo_llm/        # PPO training using an LLM as a reward model (RM replacement)
│
├── dataset/        # Dataset loading and preprocessing
├── config/         # Configuration files for SFT training
├── hack_detect/    # Metrics and qualitative evaluation 
├── eval_sft/       # Simple qualitative evaluation of SFT model outputs
└── README.md
