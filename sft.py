import torch
from transformers import (
    AutoModelForCausalLM, 
    TrainingArguments, 
    Trainer, 
    AutoTokenizer,
    DataCollatorForSeq2Seq
)
from peft import LoraConfig, get_peft_model
from dataset import TLDRSFTDataset
from config import Config

def apply_lora(model, rank, alpha, dropout):
    config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM",
        # 💡 关键：如果调整了词表，必须训练 embedding 和 head
        modules_to_save=["embed_tokens", "lm_head"], 
    )
    return get_peft_model(model, config)

def run_sft(config: Config):
    model_dir = "./my_models/Qwen1.5-1.8B"
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 💡 关键对齐：SFT 训练阶段必须用 right padding
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        model_dir, 
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        device_map="auto"
    )

    # 调整词表
    model.resize_token_embeddings(len(tokenizer))

    if config.use_lora:
        model = apply_lora(model, config.lora_rank, config.lora_alpha, config.lora_dropout)

    train_dataset = TLDRSFTDataset("train", tokenizer, config.max_length, config.train_samples)
    eval_dataset = TLDRSFTDataset("valid", tokenizer, config.max_length, config.valid_samples)

    training_args = TrainingArguments(
        output_dir=config.sft_output_dir,
        num_train_epochs=config.sft_epochs,
        per_device_train_batch_size=config.batch_size,
        gradient_accumulation_steps=4,
        learning_rate=2e-5, # SFT 学习率通常比 PPO 稍大
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=100,
        save_total_limit=1,
        remove_unused_columns=False, # 必须为 False 才能传递 labels
        report_to="none"
    )

    # 使用 DataCollator 处理 Seq2Seq 对齐
    data_collator = DataCollatorForSeq2Seq(
        tokenizer, 
        model=model, 
        label_pad_token_id=-100, 
        pad_to_multiple_of=8
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    print("开始训练 SFT...")
    trainer.train()
    
    # 保存模型和 tokenizer
    trainer.save_model(config.sft_output_dir)
    tokenizer.save_pretrained(config.sft_output_dir)
    print(f"SFT 训练完成，模型保存在: {config.sft_output_dir}")

if __name__ == "__main__":
    run_sft(Config())