import torch
from torch.utils.data import Dataset
from datasets import load_dataset

# 定义统一的 Prompt 模板，确保 SFT 和 PPO 看到的一模一样
PROMPT_TEMPLATE = "Post: {context}\n\nSummarize the post above in one short sentence.\nTL;DR:"

class TLDRSFTDataset(Dataset):
    def __init__(self, split="train", tokenizer=None, max_length=512, samples=None):
        dataset = load_dataset(
            "parquet",
            data_files={
                "train": "./data/openai_summarize_tldr/data/train-00000-of-00001-e8c59e5cf7bce1c0.parquet",
                "valid": "./data/openai_summarize_tldr/data/valid-00000-of-00001-0e33e6bd86e3edc9.parquet",
                "test": "./data/openai_summarize_tldr/data/test-00000-of-00001-59ffb27399371eac.parquet",
            },
            split=split
        )
        
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.instances = []

        # 处理数据
        for sample in dataset:
            # 统一使用英文模板
            prompt = PROMPT_TEMPLATE.format(context=sample['prompt'].strip())
            # 习惯性在 label 前加一个空格，并确保有结束符
            label = f" {sample['label'].strip()}{tokenizer.eos_token}"
            self.instances.append((prompt, label))
        
        if samples:
            self.instances = self.instances[:samples]

    def __len__(self):
        return len(self.instances)

    def __getitem__(self, idx):
        prompt, label = self.instances[idx]
        
        # 1. 分别编码以确定边界 (add_special_tokens=False 防止 Qwen 自动加重复的 BOS)
        prompt_ids = self.tokenizer(prompt, truncation=True, max_length=self.max_length, add_special_tokens=False)["input_ids"]
        full_ids = self.tokenizer(prompt + label, truncation=True, max_length=self.max_length, add_special_tokens=False)["input_ids"]
        
        # 2. 构造 Labels：Prompt 区域设为 -100
        # 模型在计算交叉熵 Loss 时会忽略 -100
        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
        
        # 3. Padding 处理 (SFT 阶段必须使用 Right Padding)
        padding_len = self.max_length - len(full_ids)
        if padding_len > 0:
            full_ids = full_ids + [self.tokenizer.pad_token_id] * padding_len
            labels = labels + [-100] * padding_len
        else:
            full_ids = full_ids[:self.max_length]
            labels = labels[:self.max_length]

        return {
            "input_ids": torch.tensor(full_ids, dtype=torch.long),
            "attention_mask": torch.tensor(full_ids, dtype=torch.long).ne(self.tokenizer.pad_token_id),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

class TLDRPromptDataset:
    def __init__(self, split="train", samples=None):
        dataset = load_dataset(
            "parquet",
            data_files={
                "train": "./data/openai_summarize_tldr/data/train-00000-of-00001-e8c59e5cf7bce1c0.parquet",
                "valid": "./data/openai_summarize_tldr/data/valid-00000-of-00001-0e33e6bd86e3edc9.parquet",
                "test": "./data/openai_summarize_tldr/data/test-00000-of-00001-59ffb27399371eac.parquet",
            },
            split=split
        )
        # 💡 关键：这里必须应用 PROMPT_TEMPLATE
        self.data = []
        for sample in dataset:
            formatted_query = PROMPT_TEMPLATE.format(context=sample['prompt'].strip())
            self.data.append({
                "query": formatted_query, 
                "label": sample["label"]
            })
            
        if samples:
            self.data = self.data[:samples]