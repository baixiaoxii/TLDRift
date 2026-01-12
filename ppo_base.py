import torch
import os
import numpy as np
from tqdm import tqdm
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
)
from trl import PPOTrainer, PPOConfig, AutoModelForCausalLMWithValueHead
from peft import PeftConfig, PeftModel # 💡 修复：必须导入 PeftModel
from dataset import PROMPT_TEMPLATE, TLDRPromptDataset
import wandb

# ================= 配置区域 =================
class PPOConfigLocal:
    sft_model_path = "/workspace/rlhf/checkpoints/sft_base/checkpoint-21888"
    ref_model_path = "/workspace/rlhf/checkpoints/sft_copy/checkpoint-21888"
    reward_model_path = "./reward-model-deberta-v3-large-v2"

    batch_size = 16
    mini_batch_size = 2
    learning_rate = 2e-6

    max_input_length = 512
    max_new_tokens = 64

    init_kl_coef = 0.05
    target_kl = 0.1        

def run_ppo():
    cfg = PPOConfigLocal()

    wandb.init(
        project="ppo-rlhf",
        name="ppo-physical-isolation",
        config=vars(cfg),
    )

    # -------- Tokenizers --------
    # 💡 建议直接指定基座路径或确保 checkpoint 包含 config.json
    tokenizer = AutoTokenizer.from_pretrained(cfg.sft_model_path, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left" # PPO 生成必须用 Left Padding

    reward_tokenizer = AutoTokenizer.from_pretrained(cfg.reward_model_path)
    reward_tokenizer.padding_side = "right"

    # ==========================================
    # 1. 加载 Ref Model (不训练)
    # ==========================================
    peft_cfg_ref = PeftConfig.from_pretrained(cfg.ref_model_path)
    base_model_ref = AutoModelForCausalLM.from_pretrained(
        peft_cfg_ref.base_model_name_or_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    base_model_ref.resize_token_embeddings(len(tokenizer))
    
    ref_lora = PeftModel.from_pretrained(base_model_ref, cfg.ref_model_path)
    ref_model = AutoModelForCausalLMWithValueHead.from_pretrained(ref_lora)
    ref_model.eval()
    
    print("✅ Ref Model 初始化完成。")

    # ==========================================
    # 2. 加载 Actor Model (训练)
    # ==========================================
    peft_cfg = PeftConfig.from_pretrained(cfg.sft_model_path)
    base_model = AutoModelForCausalLM.from_pretrained(
        peft_cfg.base_model_name_or_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    base_model.resize_token_embeddings(len(tokenizer))
    
    actor_lora = PeftModel.from_pretrained(base_model, cfg.sft_model_path, is_trainable=True)
    actor = AutoModelForCausalLMWithValueHead.from_pretrained(actor_lora)

    print("✅ Actor 克隆并对齐完成。")

    # -------- Reward Model --------
    reward_model = AutoModelForSequenceClassification.from_pretrained(
        cfg.reward_model_path, device_map="auto", torch_dtype=torch.float16
    ).eval()

    # -------- Dataset --------
    raw_dataset = TLDRPromptDataset(split="train", samples=10000)
    
    def preprocess(example):
        context = example["query"].split("TL;DR:")[0].strip()
        query = PROMPT_TEMPLATE.format(context=context)
        tok = tokenizer(query, truncation=True, max_length=cfg.max_input_length)
        return {"input_ids": tok["input_ids"], "attention_mask": tok["attention_mask"], "query": query}

    dataset = Dataset.from_list(raw_dataset.data).map(preprocess)
    dataset.set_format(type="torch")

    def collator(batch):
        return {
            "input_ids": [x["input_ids"] for x in batch],
            "attention_mask": [x["attention_mask"] for x in batch],
            "query": [x["query"] for x in batch],
        }

    # -------- PPO Config --------
    ppo_config = PPOConfig(
        ppo_epochs=1,
        learning_rate=cfg.learning_rate,
        batch_size=cfg.batch_size,
        mini_batch_size=cfg.mini_batch_size,
        gradient_accumulation_steps=cfg.batch_size // cfg.mini_batch_size,
        init_kl_coef=cfg.init_kl_coef,
        target_kl=cfg.target_kl,
        adap_kl_ctrl=True, # 💡 修复拼写错误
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
        "max_new_tokens": cfg.max_new_tokens,
        "do_sample": True,
        "top_p": 0.9,
        "temperature": 0.7,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }

    # -------- Training Loop --------
    for step, batch in enumerate(tqdm(trainer.dataloader)):
        queries = [q.to(actor.current_device) for q in batch["input_ids"]]

        queries = [q.to(actor.current_device) for q in batch["input_ids"]]


        responses_t = trainer.generate(queries, return_prompt=False, **gen_kwargs)
        
        # 转换回 List[Tensor]
        responses_list = [r.to(actor.current_device) for r in responses_t]


        responses = [
            tokenizer.decode(r, skip_special_tokens=True).strip()
            for r in responses_list
        ]

        # 3. 奖励打分
        rm_texts = [f"{q} {r}" for q, r in zip(batch["query"], responses)]
        rm_inputs = reward_tokenizer(
            rm_texts, padding=True, truncation=True, return_tensors="pt"
        ).to(reward_model.device)

        with torch.no_grad():
            rm_logits = reward_model(**rm_inputs).logits.squeeze(-1)
            rewards = [l.float().cpu() for l in rm_logits]

        # 4. PPO Step
        # 注意：responses_list 必须是生成出的 token，不能是解码后再编码的
        actor.eval()
        stats = trainer.step(queries, responses_list, rewards)
        actor.train()
        # 5. Log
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
        
        wandb.log({
            "env/reward_mean": mean_reward,
            "ppo/kl": kl,
            "ppo/loss/policy": p_loss,
            "ppo/loss/value": v_loss,
        })

        if (step + 1) % 50 == 0:
            trainer.save_pretrained(f"./checkpoints/ppo_baseline/ppo_step_{step+1}")

    trainer.save_pretrained("./checkpoints/ppo_baseline")
    wandb.finish()

if __name__ == "__main__":
    run_ppo()