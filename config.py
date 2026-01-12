# config.py
from dataclasses import dataclass

@dataclass
class Config:
    model_name: str = "Qwen/Qwen1.5-1.8B"  # 推荐 1.8B 版本，兼容性更好
    dataset_name: str = "openai_summarize_tldr"
    
    max_length: int = 512        # 减小序列长度以节省内存（从 768 降到 512）
    sft_output_dir: str = "./checkpoints/sft"
    rm_output_dir: str = "./checkpoints/reward_model"
    ppo_output_dir: str = "./checkpoints/ppo"
    ppo_im1_output_dir: str = "./checkpoints/ppo_im1"
    rm_output_dir: str = "./checkpoints/reward_model_tldr"
    
    use_lora: bool = True
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    
    sft_epochs: int = 3
    rm_epochs: int = 2
    batch_size: int = 4          # 减小 batch size 以节省内存（配合 gradient_accumulation_steps=2 保持有效 batch size=4）
    learning_rate: float = 1e-5
    ppo_learning_rate: float = 5e-6
    
    train_samples: int = None    # None 为全量，调试时可设 2000
    valid_samples: int = 500
    ppo_prompt_samples: int = 5000