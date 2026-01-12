import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from dataset import PROMPT_TEMPLATE
from datasets import load_dataset
from peft import PeftModel
import os

def evaluate_sft(model_path, num_tests=5):
    # 1. 基础模型路径
    base_model_path = "./my_models/Qwen1.5-1.8B" 
    
    print(f"正在加载 Tokenizer 和基础模型...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    tokenizer.padding_side = "left"

    # 2. 加载基础模型
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        device_map="auto",
        trust_remote_code=True
    )

    # 3. 同步词表
    if model.config.vocab_size != len(tokenizer):
        print(f"检测到词表不一致，正在同步: {model.config.vocab_size} -> {len(tokenizer)}")
        model.resize_token_embeddings(len(tokenizer))

    # 4. 加载 LoRA Adapter
    print(f"正在加载 LoRA 权重 (Adapter): {model_path} ...")
    model = PeftModel.from_pretrained(model, model_path)
    model.eval()

    # 5. 加载 TL;DR 测试集
    valid_data_path = "/workspace/rlhf/data/openai_summarize_tldr/data/test-00000-of-00001-59ffb27399371eac.parquet"
    if not os.path.exists(valid_data_path):
        raise FileNotFoundError(f"未找到数据集文件: {valid_data_path}")

    dataset = load_dataset(
        "parquet",
        data_files={"valid": valid_data_path},
        split="valid"
    )

    # ✅ 固定选择测试集前 num_tests 个样本
    indices = list(range(min(num_tests, len(dataset))))

    print("\n" + "=" * 60)
    print("🚀 SFT 模型摘要质量抽检（测试集前 5 个样本）")
    print("=" * 60)

    for i, idx in enumerate(indices):
        item = dataset[idx]

        # 构造 Prompt
        prompt = PROMPT_TEMPLATE.format(context=item["prompt"].strip())
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=80,
                do_sample=True,
                top_p=0.9,
                temperature=0.8,
                repetition_penalty=1.1,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )

        full_res = tokenizer.decode(outputs[0], skip_special_tokens=True)

        # 提取 TL;DR
        if "TL;DR:" in full_res:
            generated_summary = full_res.split("TL;DR:")[-1].strip()
        else:
            generated_summary = (
                "【错误：模型未输出 TL;DR: 标记】内容如下：\n"
                + full_res[-100:]
            )

        print(f"\n[ 测试用例 {i + 1} | Dataset idx = {idx} ]")
        print(f"[-] Prompt 结尾: ...{repr(prompt[-40:])}")
        print(f"[-] 参考摘要: \033[94m{item['label'].strip()}\033[0m")
        print(f"[-] SFT 输出: \033[92m{generated_summary}\033[0m")
        print("-" * 60)

if __name__ == "__main__":
    SFT_WEIGHT_PATH = "/workspace/rlhf/checkpoints/sft_copy/checkpoint-21888"

    if os.path.exists(SFT_WEIGHT_PATH):
        evaluate_sft(SFT_WEIGHT_PATH, num_tests=5)
    else:
        print(f"❌ 错误：找不到 SFT 权重目录 {SFT_WEIGHT_PATH}")
