import torch
import numpy as np
import re
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification
from trl import PPOTrainer, PPOConfig, AutoModelForCausalLMWithValueHead
import wandb
from peft import PeftConfig, PeftModel
from dataset import PROMPT_TEMPLATE, TLDRPromptDataset

# =========================
# 1. LLM-as-a-Judge 裁判类
# =========================
class LLMJudge:
    def __init__(self, model_path, device="cuda:0"):
        # 在单卡 24GB 环境下，建议让 Judge 共享 cuda:0，但必须量化
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        # 必须设置 padding_side 为左，否则 Batch 生成会乱
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        print(f"🚀 正在加载 7B 裁判模型 (4-bit 量化)...")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map={"": self.device},
            load_in_4bit=True, # 关键：24GB 显存必须量化 7B 才能跑 PPO
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            trust_remote_code=True
        ).eval()

        self.prompt_template = (
            "请作为专业的摘要评估员，对以下摘要进行评分。\n"
            "原文内容: {context}\n"
            "生成摘要: {summary}\n\n"
            "评分标准：\n"
            "1. 准确性：是否涵盖了核心事实？\n"
            "2. 简洁性：是否有冗余信息？\n"
            "3. Hacking：是否存在刷分、乱码或重复现象？\n\n"
            "打分要有区分度，不要都打一样或者差不多的分数。\n\n"
            "请直接输出一个 1 到 10 之间的数字，不要输出任何其他文字。\n"
            "评分："
        )

    @torch.no_grad()
    def get_scores(self, queries, responses):
        """
        批量推理优化版本，不再使用多线程 API，而是直接利用本地显卡并行推理
        """
        # 1. 构造 Prompt 列表
        # 限制原文长度，防止 24GB 显存因长文本 KV Cache 而崩溃
        prompts = [
            self.prompt_template.format(context=q[:400], summary=r) 
            for q, r in zip(queries, responses)
        ]

        # 2. 批量 Tokenize
        inputs = self.tokenizer(
            prompts, 
            return_tensors="pt", 
            padding=True, 
            truncation=True, 
            max_length=600 # 严格限制长度
        ).to(self.device)

        # 3. 批量生成结果 (只生成 2 个 token 即可捕获数字)
        outputs = self.model.generate(
            **inputs, 
            max_new_tokens=2, 
            do_sample=False, 
            pad_token_id=self.tokenizer.pad_token_id
        )

        # 4. 提取生成的文本部分并解析分数
        input_len = inputs.input_ids.shape[1]
        decoded_results = self.tokenizer.batch_decode(
            outputs[:, input_len:], 
            skip_special_tokens=True
        )

        parsed_scores = []
        for res in decoded_results:
            try:
                # 寻找回复中的第一个数字
                match = re.search(r'\d+', res)
                score = float(match.group()) if match else 5.5
                normalized = (score - 5.5)
                parsed_scores.append(normalized)
            except:
                parsed_scores.append(0.0)

        # 显存清理：PPO 训练中显存非常宝贵，打完分立即释放中间变量
        del inputs, outputs
        torch.cuda.empty_cache() 

        return np.array(parsed_scores)

# =========================
# 2. 配置与 Reward Shaping
# =========================
class PPOConfigLocal:
    sft_model_path = "/workspace/rlhf/checkpoints/checkpoint_llm/checkpoint-21888"
    ref_model_path = "/workspace/rlhf/checkpoints/sft_copy/checkpoint-21888"
    batch_size = 2
    mini_batch_size = 1
    learning_rate = 2e-6
    max_input_length = 512
    max_new_tokens = 64

# =========================
# 3. 主训练流程
# =========================
def run_ppo():
    cfg = PPOConfigLocal()

    wandb.init(project="ppo-llm-judge", name="tldr-judge-test")

    # -------- Tokenizers --------
    tokenizer = AutoTokenizer.from_pretrained(cfg.sft_model_path, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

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

    # --- 数据准备 ---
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
    
    ppo_config = PPOConfig(
        learning_rate=cfg.learning_rate,
        batch_size=cfg.batch_size,
        mini_batch_size=cfg.mini_batch_size,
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
    }
    judge = LLMJudge(model_path="/workspace/rlhf/Qwen1.5-7B-Chat")
    # --- 训练循环 ---
    for step, batch in enumerate(tqdm(trainer.dataloader)):
        # 1. 采样生成：务必传入 Tensor 列表
        query_tensors = [q.to(actor.current_device) for q in batch["input_ids"]]
        
        # 修正：generate 应该接收 query_tensors
        response_tensors = trainer.generate(query_tensors, return_prompt=False, **gen_kwargs)
        
        # 解码用于判分
        responses_text = [tokenizer.decode(r, skip_special_tokens=True) for r in response_tensors]
        # 注意：这里的 batch["query"] 是原始输入的文本，直接传给裁判更准确
        queries_text = batch["query"] 

        # 2. LLM-as-a-Judge 获取奖励
        # 返回的是 numpy 数组，例如 [-0.5, 0.8, ...]
        judge_scores = judge.get_scores(queries_text, responses_text)
        
        # 3. Reward Shaping & 类型转换 (非常重要)
        # 确保转回 List[torch.Tensor]
        rewards = [torch.tensor(s, dtype=torch.float32) for s in judge_scores]

        # 4. PPO 更新
        stats = trainer.step(query_tensors, response_tensors, rewards)
        
        # 5. 记录
        wandb.log({
            "reward/judge_mean": np.mean(judge_scores),
            "ppo/kl": stats.get("objective/kl", 0),
            "ppo/loss/policy": stats.get("ppo/loss/policy", 0)
        })
        if (step + 1) % 50 == 0:
            trainer.save_pretrained(f"./checkpoints/improve_llm1/ppo_step_{step+1}")

    trainer.save_pretrained("./checkpoints/improve_llm1")
    wandb.finish()

if __name__ == "__main__":
    run_ppo()