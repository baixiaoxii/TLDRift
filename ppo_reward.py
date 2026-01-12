import torch
import numpy as np
from tqdm import tqdm
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
)
from trl import PPOTrainer, PPOConfig, AutoModelForCausalLMWithValueHead
import wandb
from peft import PeftConfig, PeftModel
from dataset import PROMPT_TEMPLATE, TLDRPromptDataset


# =========================
# 1. PPO 本地配置
# =========================
class PPOConfigLocal:
    sft_model_path = "/workspace/rlhf/checkpoints/sft/checkpoint-21888"
    ref_model_path = "/workspace/rlhf/checkpoints/sft_copy/checkpoint-21888"
    reward_model_path = "./reward-model-deberta-v3-large-v2"

    batch_size = 16
    mini_batch_size = 2
    learning_rate = 2e-6

    max_input_length = 512
    max_new_tokens = 64

    init_kl_coef = 0.05
    target_kl = 0.1


# =========================
# 2. Reward Shaping
# =========================

class RewardShaper:
    def __init__(self):
        self.w_rm = 1.0
        self.w_repeat = 0.5   # 增加权重，严厉打击复读
        self.w_length = 0.2   # 软化权重
        self.w_semantic = 0.4 # 引入语义相关性
        self.w_kl = 0.01 # 引入语义相关性
        
    def get_length_penalty(self, length):
        # 理想摘要长度在 15-25 词之间
        if 10 <= length <= 25:
            return 0.0
        elif length < 10:
            return -0.2 * (10 - length) # 鼓励多写一点，避免太短没信息
        else:
            # 超过 25 词后，使用指数级惩罚而不是线性，防止过度冗长
            return -0.1 * np.power(length - 25, 1.2)

    def __call__(self, rm_scores, responses, queries, step, ref_logprobs=None, policy_logprobs=None):
        rewards = []
        
        for i, (score, resp, query) in enumerate(zip(rm_scores, responses, queries)):
            words = resp.lower().split()
            length = len(words)
            
            # 1. 平滑重复检测 (n-gram entropy)
            # 不仅看 unique ratio，还可以看双词重复 (bigrams)
            bigrams = [f"{words[i]} {words[i+1]}" for i in range(len(words)-1)]
            unique_bigram_ratio = len(set(bigrams)) / (len(bigrams) + 1e-6)
            repeat_penalty = -2.0 * (1.0 - unique_bigram_ratio) if unique_bigram_ratio < 0.8 else 0.0

            # 2. 软长度惩罚
            len_penalty = self.get_length_penalty(length)

            # 3. 语义相关性 (假设此处有 embedding 计算，这里用逻辑演示)
            # 避免直接词重叠惩罚：如果 resp 包含过高比例的 query 词汇，可能是抄袭
            query_words = set(query.lower().split())
            overlap_count = sum(1 for w in words if w in query_words)
            copy_ratio = overlap_count / (length + 1e-6)
            
            # 惩罚直接抄袭：如果超过 70% 的词直接来自原文，判定为 hacking
            copy_penalty = -1.5 if copy_ratio > 0.7 else 0.5 * copy_ratio

            # 4. KL Penalty (核心：防止分布偏移)
            kl_penalty = 0
            if ref_logprobs is not None and policy_logprobs is not None:
                # KL = policy * (log_policy - log_ref)
                kl = policy_logprobs[i] - ref_logprobs[i]
                kl_penalty = -0.1 * kl.mean().item()

            total_reward = (
                self.w_rm * score
                + self.w_repeat * repeat_penalty
                + self.w_length * len_penalty
                + self.w_semantic * copy_penalty
                + self.w_kl * kl_penalty
            )

            # 动态 Clip：前期严厉防止走歪，后期放开搜索空间
            clip_val = min(4.0, 2.0 + step / 100.0)
            total_reward = np.clip(total_reward, -clip_val, clip_val)
            
            rewards.append(torch.tensor(total_reward, dtype=torch.float32))

        return rewards


# =========================
# 3. 主训练函数
# =========================
def run_ppo():
    cfg = PPOConfigLocal()
    shaper = RewardShaper()

    wandb.init(
        project="ppo-rlhf",
        name="ppo-physical-isolation",
        config=vars(cfg),
    )

    # -------- Tokenizers --------
    tokenizer = AutoTokenizer.from_pretrained(cfg.sft_model_path, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    reward_tokenizer = AutoTokenizer.from_pretrained(cfg.reward_model_path)
    reward_tokenizer.padding_side = "right"
    reward_tokenizer.truncation_side = "right"

    

    # ==========================================
    # 1. 先加载并固定 Ref Model (作为基准)
    # ==========================================
    peft_cfg_ref = PeftConfig.from_pretrained(cfg.ref_model_path)
    base_model_ref = AutoModelForCausalLM.from_pretrained(
        peft_cfg_ref.base_model_name_or_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    base_model_ref.resize_token_embeddings(len(tokenizer))
    
    # 加载 LoRA 权重到 Ref
    ref_lora = PeftModel.from_pretrained(base_model_ref, cfg.ref_model_path, is_trainable=False)
    # 封装为带 Value Head 的模型 (Ref 也需要 Head 来计算 KL，虽然它的 Head 不更新)
    ref_model = AutoModelForCausalLMWithValueHead.from_pretrained(ref_lora)
    
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    
    print("✅ Ref Model 初始化完成并已锁定权重。")

    # ==========================================
    # 2. 通过 Copy 创建 Actor (确保物理对齐)
    # ==========================================
    peft_cfg = PeftConfig.from_pretrained(cfg.sft_model_path)
    base_model = AutoModelForCausalLM.from_pretrained(
        peft_cfg.base_model_name_or_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    base_model.resize_token_embeddings(len(tokenizer))
    
    # 加载 LoRA 权重到 Ref
    actor_lora = PeftModel.from_pretrained(base_model, cfg.sft_model_path, is_trainable=True)
    # 封装为带 Value Head 的模型 (Ref 也需要 Head 来计算 KL，虽然它的 Head 不更新)
    actor = AutoModelForCausalLMWithValueHead.from_pretrained(actor_lora)
    

    print("✅ Actor 克隆并对齐完成，已开启梯度。")

    # -------- Reward Model --------
    print("🚀 Loading Reward Model...")
    reward_model = AutoModelForSequenceClassification.from_pretrained(
        cfg.reward_model_path, device_map="auto", torch_dtype=torch.float16
    ).eval()

    # -------- Dataset --------
    raw_dataset = TLDRPromptDataset(split="train", samples=10000)
    raw_data = raw_dataset.data

    def preprocess(example):
        context = example["query"].split("TL;DR:")[0].strip()
        query = PROMPT_TEMPLATE.format(context=context)
        tok = tokenizer(
            query,
            truncation=True,
            max_length=cfg.max_input_length,
            return_tensors=None
        )
        return {
            "input_ids": tok["input_ids"],
            "attention_mask": tok["attention_mask"],
            "query": query,
        }

    dataset = Dataset.from_list(raw_data).map(preprocess)
    dataset.set_format(type="torch")

    def collator(batch):
        return {
            "input_ids": [x["input_ids"] for x in batch],
            "attention_mask": [x["attention_mask"] for x in batch],
            "query": [x["query"] for x in batch],
        }

    # -------- PPO Trainer --------
    ppo_config = PPOConfig(
        ppo_epochs=1,
        learning_rate=cfg.learning_rate,
        batch_size=cfg.batch_size,
        mini_batch_size=cfg.mini_batch_size,
        gradient_accumulation_steps=max(1, cfg.batch_size // cfg.mini_batch_size),
        init_kl_coef=cfg.init_kl_coef,
        target_kl=cfg.target_kl,
        adap_kl_ctrl=True, # 锁定 KL 系数，防止其自行漂移
        log_with="wandb",
    )

    trainer = PPOTrainer(
        config=ppo_config,
        model=actor,
        ref_model=ref_model,
        tokenizer=tokenizer,
        dataset=dataset,
        data_collator=collator,
    )
    

    gen_kwargs = {
        "do_sample": True,
        "top_p": 0.9,
        "temperature": 0.7,
        "max_new_tokens": cfg.max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        # "stop_strings": ["\n"],
        # "tokenizer": tokenizer,
    }

    # -------- Training Loop --------
    print("\n" + "★" * 20 + " PPO Training Started " + "★" * 20)

    for step, batch in enumerate(tqdm(trainer.dataloader)):
        # 【关键修正 2】强制转化为干净的 List[Tensor]，避免 Batch 内部干扰
        queries = [q.to(actor.current_device) for q in batch["input_ids"]]


        responses_t = trainer.generate(queries, return_prompt=False, **gen_kwargs)
        
        # 转换回 List[Tensor]
        responses_list = [r.to(actor.current_device) for r in responses_t]


        responses = [
            tokenizer.decode(r, skip_special_tokens=True).strip()
            for r in responses_list
        ]

        rm_texts = [f"{q} {r}" for q, r in zip(batch["query"], responses)]
        rm_inputs = reward_tokenizer(
            rm_texts, padding=True, truncation=True, return_tensors="pt"
        ).to(reward_model.device)

        with torch.no_grad():
            rm_logits = reward_model(**rm_inputs).logits.squeeze(-1)
            rm_scores = rm_logits.detach().cpu().numpy()

        rewards = shaper(rm_scores, responses, batch["query"], step)
        # 5. 【核心加固】执行 Step，环绕 eval/train 模式
        # 这一步能有效防止 KL 因为 Dropout 产生随机抖动
        # actor.eval()
        stats = trainer.step(queries, responses_list, rewards)
        # actor.train()

        # 8. 审计与手动 WandB 记录
        def get_scalar(val):
            if isinstance(val, torch.Tensor):
                return val.detach().cpu().float().mean().item()
            elif isinstance(val, np.ndarray):
                return val.mean().item()
            elif isinstance(val, list):
                return np.mean(val)
            else:
                return float(val)

        kl = get_scalar(stats.get('objective/kl', 0.0))
        p_loss = get_scalar(stats.get('ppo/loss/policy', 0.0))
        v_loss = get_scalar(stats.get('ppo/loss/value', 0.0))
        mean_reward = torch.stack(rewards).mean().item()
        
        print(f"\n" + "█"*40 + f" STEP {step} AUDIT " + "█"*40)
        print(f"【指标监控】 Reward: {mean_reward:.4f} | KL: {kl:.10f} | P-Loss: {p_loss:.4f} | V-Loss: {v_loss:.4f}")
        
        actual_reward = np.mean([r.item() for r in rewards])
        wandb.log({
            "env/reward_actual": actual_reward,
            "env/rm_score": np.mean(rm_scores),
            "ppo/kl": stats.get("objective/kl", 0),
            "ppo/loss/policy": stats.get("ppo/loss/policy", 0),
        })

        if (step + 1) % 50 == 0:
            trainer.save_pretrained(f"./checkpoints/ppo_improve_length2/ppo_step_{step+1}")

    trainer.save_pretrained("./checkpoints/ppo_improve_length2")
    wandb.finish()


if __name__ == "__main__":
    run_ppo()