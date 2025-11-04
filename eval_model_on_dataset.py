#!/usr/bin/env python3
"""
eval_model_on_dataset.py

加载大模型并在给定的数据集上逐条推理以计算准确率。

特性：
- 支持 JSONL 或 CSV 数据集（每行包含字段：operands (array) 和 answer (int)）
- 对于预训练模型（model_type=pretrained）使用 few-shot prompting
- 对于指令微调模型（model_type=instr_tuned）使用 chat template（若 tokenizer 支持 apply_chat_template 会优先使用）
- 支持两种推理风格：direct（直接回答）或 cot（chain-of-thought，包含 "Let's think step by step." 提示）
- 可选批量或逐条生成；提供温度和 max_new_tokens 控制
- 支持 --no-model 模式用于快速验证评估流水线（用 dataset 的 ground truth 作为预测）

示例：
  CUDA_VISIBLE_DEVICES=0,1,2,3 python eval_model_on_dataset.py --model-path /data/jiaty/models/Qwen2.5-7B/ --model-type pretrained --dataset dataset.jsonl --max-examples 100 --num-shots 5 --batch_size 8 --mode direct

注意：实际加载大模型可能占用大量显存/显卡资源；如想在 CPU 或小机器上试验，请先用 --no-model 或指定轻量模型。
"""

from __future__ import annotations
import argparse
import json
import random
import re
import sys
import time
from typing import List, Dict, Iterator, Tuple, Optional
import os
import numpy as np

import csv

# Optional: vllm for fast inference
try:
    from vllm import LLM, SamplingParams
    VLLM_AVAILABLE = True
except Exception:
    VLLM_AVAILABLE = False

try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
except Exception:
    AutoTokenizer = None
    AutoModelForCausalLM = None


def read_dataset(path: str, fmt: str = "jsonl") -> Iterator[Dict]:
    if fmt == "jsonl":
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                yield json.loads(line)
    else:
        # csv: expect header operands,answer
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                # operands stored as JSON array string
                ops = json.loads(r["operands"]) if r.get("operands") is not None else []
                ans = int(r["answer"]) if r.get("answer") is not None else None
                yield {"operands": ops, "answer": ans}


def build_few_shot_prompt(samples: List[Dict], mode: str = "direct") -> str:
    # Build few-shot prompt using plain equations per line.
    # We produce a Q/A style few-shot prompt. Examples:
    # direct:
    # Question: 1+2+3=?
    # Answer: 6
    # ...
    # Question: {ops}=?
    # Answer:
    # cot:
    # Question: 1+2+3=?
    # Answer: 1+2+3=3+3=6
    # ...
    # Question: {ops}=?
    # Answer: 

    def make_cot_demo_line(operands: List[int], answer: int) -> str:
        # Build the multiline CoT steps as described:
        # Line 0: a0+a1+...+an=
        # Line 1: (a0+a1)+a2+...+an=
        # Line 2: ((a0+a1)+a2)+a3+...+an=
        # ...
        # Last line: total (no trailing '=')
        m = len(operands)
        if m == 0:
            return str(answer)

        lines: List[str] = []
        # first line: full expression
        full_expr = "+".join(str(x) for x in operands)
        lines.append(full_expr + "=")

        # intermediate lines
        for k in range(1, m):
            if k < m - 1:
                prefix = str(sum(operands[: k + 1]))
                rest = "+".join(str(x) for x in operands[k + 1 :])
                lines.append(prefix + "+" + rest + "=")
            else:
                # last line: total sum (no '=')
                lines.append(str(sum(operands)))

        return "\n".join(lines)

    lines: List[str] = []
    if mode == "cot":
        for s in samples:
            expr = "+".join(str(x) for x in s['operands'])
            chain = make_cot_demo_line(s['operands'], s['answer'])
            # Prepend the 'Let's think step by step.' line before the steps
            lines.append(f"Question: {expr}=?\nAnswer: Let's think step by step.\n{chain}")
        # For the target, we include the 'Let's think step by step.' prompt to
        # encourage the model to emit the same multiline CoT sequence.
        base = "\n".join(lines) + "\nQuestion: {ops}=?\nAnswer: Let's think step by step.\n"
    else:
        for s in samples:
            expr = "+".join(str(x) for x in s['operands'])
            lines.append(f"Question: {expr}=?\nAnswer: {s['answer']}")
        base = "\n".join(lines) + "\nQuestion: {ops}=?\nAnswer: "

    return base


def build_chat_messages(sample: Dict, shots: List[Dict], mode: str = "direct") -> List[Dict]:
    # messages: list of {role:..., content:...}
    msgs = []
    # Use few-shot as user messages followed by assistant replies
    for s in shots:
        user = {"role": "user", "content": f"Compute the sum of these single-digit operands: {s['operands']}"}
        assistant = {"role": "assistant", "content": str(s['answer'])}
        msgs.extend([user, assistant])

    # current query
    if mode == "cot":
        user_q = {"role": "user", "content": f"Compute the sum of these operands step by step: {sample['operands']}"}
    else:
        user_q = {"role": "user", "content": f"Compute the sum of these operands: {sample['operands']}"}
    msgs.append(user_q)
    return msgs


def extract_answer_from_text(text: str) -> Optional[int]:
    # For pretrained few-shot prompts (direct or CoT) we expect either a bare
    # integer (direct) or a chain like '1+2+3=3+3=6' (CoT). Models may continue
    # generation and append more Question/Answer pairs after answering the
    # requested question. To avoid picking up numbers from later examples,
    # first truncate the text at the first occurrence of a new 'Question:' and
    # then extract the final integer from the remaining prefix.
    if not text:
        return None

    # Truncate at first subsequent Question: (case-sensitive as prompt uses 'Question:')
    prefix = re.split(r"\n\s*Question\s*:", text, maxsplit=1)[0]

    # Sometimes model may echo 'Answer:' and other words; find all integers in prefix
    nums = re.findall(r"-?\d+", prefix)
    if not nums:
        return None
    try:
        return int(nums[-1])
    except Exception:
        return None


def predict_with_model_text(model, tokenizer, prompt: str, max_new_tokens: int = 32, temperature: float = 0.0) -> str:
    # Basic text prompt flow (for pretrained models)
    inputs = tokenizer(prompt, return_tensors="pt")
    # move to model device if possible
    try:
        inputs = inputs.to(model.device)
    except Exception:
        pass
    # deterministic/stochastic control via torch.Generator when seed provided
    gen = None
    # if model placed tensors on device, use that device for generator
    try:
        device = inputs['input_ids'].device
        if hasattr(predict_with_model_text, "_seed") and predict_with_model_text._seed is not None:
            import torch
            gen = torch.Generator(device=device).manual_seed(predict_with_model_text._seed)
    except Exception:
        gen = None

    gen_kwargs = dict(max_new_tokens=max_new_tokens, temperature=temperature)
    if gen is not None:
        gen_kwargs['generator'] = gen
    outputs = model.generate(**inputs, **gen_kwargs)
    # decode only newly generated tokens
    out = tokenizer.decode(outputs[0][inputs['input_ids'].shape[-1]:], skip_special_tokens=True)
    return out.strip()


def predict_with_model_text_batch(model, tokenizer, prompts: List[str], max_new_tokens: int = 32, temperature: float = 0.0, use_vllm: bool = False, seed: Optional[int] = None) -> List[str]:
    """Batched version of text prompt generation.

    Returns a list of generated strings (one per prompt) containing only newly generated text.
    """
    if use_vllm:
        # pass seed into vllm SamplingParams for reproducibility when provided
        sampling_params = SamplingParams(temperature=temperature, max_tokens=max_new_tokens, seed=seed)
        outputs = model.generate(prompts, sampling_params)
        return [o.outputs[0].text.strip() if o.outputs and len(o.outputs) > 0 else "" for o in outputs]

    # transformers fallback
    if tokenizer.pad_token_id is None:
        try:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        except Exception:
            tokenizer.pad_token_id = 0
    inputs = tokenizer(prompts, return_tensors="pt", padding=True)
    try:
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
    except Exception:
        pass
    attention_mask = inputs.get('attention_mask', None)
    if attention_mask is not None:
        input_lens = attention_mask.sum(dim=1)
    else:
        input_lens = (inputs['input_ids'] != tokenizer.pad_token_id).sum(dim=1)
    gen_kwargs = dict(max_new_tokens=max_new_tokens, temperature=temperature)
    if temperature > 0.0:
        gen_kwargs['do_sample'] = True
    else:
        gen_kwargs['do_sample'] = False
    # pass torch generator for reproducible sampling when seed specified
    if seed is not None:
        try:
            import torch
            device = inputs['input_ids'].device
            gen = torch.Generator(device=device).manual_seed(seed)
            gen_kwargs['generator'] = gen
        except Exception:
            pass
    if getattr(model.config, 'pad_token_id', None) is None:
        model.config.pad_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.pad_token_id
    outputs = model.generate(**inputs, **gen_kwargs)
    results: List[str] = []
    for i in range(outputs.shape[0]):
        l = int(input_lens[i].item())
        gen_ids = outputs[i, l:]
        text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        results.append(text)
    return results


def predict_with_chat(model, tokenizer, messages: List[Dict], max_new_tokens: int = 32, temperature: float = 0.0) -> str:
    # Prefer tokenizer.apply_chat_template if available (some custom tokenizers provide it)
    if hasattr(tokenizer, "apply_chat_template"):
        inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
        try:
            inputs = inputs.to(model.device)
        except Exception:
            pass
        gen_kwargs = dict(max_new_tokens=max_new_tokens, temperature=temperature)
        # use seed if provided via attribute on function
        if hasattr(predict_with_chat, "_seed") and predict_with_chat._seed is not None:
            try:
                import torch
                device = inputs['input_ids'].device
                gen = torch.Generator(device=device).manual_seed(predict_with_chat._seed)
                gen_kwargs['generator'] = gen
            except Exception:
                pass
        outputs = model.generate(**inputs, **gen_kwargs)
        out = tokenizer.decode(outputs[0][inputs['input_ids'].shape[-1]:], skip_special_tokens=True)
        return out.strip()

    # Otherwise fall back to plain text concatenation
    concat = []
    for m in messages:
        role = m.get('role', 'user')
        concat.append(f"{role}: {m.get('content','')}")
    prompt = "\n".join(concat) + "\nassistant:"
    return predict_with_model_text(model, tokenizer, prompt, max_new_tokens=max_new_tokens, temperature=temperature)


def predict_with_chat_batch(model, tokenizer, batch_messages: List[List[Dict]], max_new_tokens: int = 32, temperature: float = 0.0, use_vllm: bool = False, seed: Optional[int] = None) -> List[str]:
    # Convert each messages list to the same concatenated fallback string and call batch text generator
    prompts: List[str] = []
    for messages in batch_messages:
        concat = []
        for m in messages:
            role = m.get('role', 'user')
            concat.append(f"{role}: {m.get('content','')}")
        prompts.append("\n".join(concat) + "\nassistant:")

    return predict_with_model_text_batch(model, tokenizer, prompts, max_new_tokens=max_new_tokens, temperature=temperature, use_vllm=use_vllm, seed=seed)


def evaluate(args) -> None:
    # read dataset
    data_iter = read_dataset(args.dataset, fmt=args.format)
    data = []
    for i, d in enumerate(data_iter):
        data.append(d)
        if args.max_examples and len(data) >= args.max_examples:
            break

    if len(data) == 0:
        print("No data loaded from dataset", file=sys.stderr)
        return

    # seed: set PYTHONHASHSEED, random, numpy, torch, transformers for reproducibility
    if args.seed is not None:
        # OS-level hash seed
        try:
            os.environ['PYTHONHASHSEED'] = str(args.seed)
        except Exception:
            pass

        # python random
        random.seed(args.seed)

        # numpy
        try:
            np.random.seed(args.seed)
        except Exception:
            pass

        # torch (if available)
        try:
            import torch
            torch.manual_seed(args.seed)
            try:
                torch.cuda.manual_seed_all(args.seed)
            except Exception:
                pass
            # best-effort deterministic settings
            try:
                torch.use_deterministic_algorithms(True)
            except Exception:
                pass
            try:
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
            except Exception:
                pass
        except Exception:
            pass

        # transformers global seed helper
        try:
            from transformers import set_seed as transformers_set_seed
            transformers_set_seed(args.seed)
        except Exception:
            pass

        # Attach seed to prediction helper functions so single-call helpers can access it
        predict_with_model_text._seed = args.seed
        predict_with_chat._seed = args.seed
    else:
        # ensure attributes exist
        predict_with_model_text._seed = None
        predict_with_chat._seed = None

    # prepare shots for few-shot (sample from data)
    shots = []
    if args.num_shots > 0:
        shots = random.sample(data, min(args.num_shots, len(data)))

    # no-model mode: use ground truth as predictions (sanity/dry-run)
    if args.no_model:
        print("--no-model specified: using ground truth as predictions (sanity mode)")
        correct = 0
        for s in data:
            pred = s['answer']
            if pred == s['answer']:
                correct += 1
        acc = correct / len(data)
        print(f"Accuracy: {acc:.4f} ({correct}/{len(data)})")
        return

    if AutoTokenizer is None or AutoModelForCausalLM is None:
        print("transformers not available in this environment", file=sys.stderr)
        return

    use_vllm = getattr(args, 'use_vllm', False)
    if use_vllm:
        if not VLLM_AVAILABLE:
            print("vllm is not installed or import failed!", file=sys.stderr)
            return
        vllm_max_model_len = getattr(args, 'vllm_max_model_len', 8192)
        # Auto-detect GPU count if not explicitly set
        vllm_tensor_parallel = getattr(args, 'vllm_tensor_parallel', None)
        if vllm_tensor_parallel is None:
            import os
            cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", None)
            if cuda_visible:
                # e.g. "0,1,2,3"
                vllm_tensor_parallel = len([x for x in cuda_visible.split(",") if x.strip()])
            else:
                # Try torch.cuda.device_count()
                try:
                    import torch
                    vllm_tensor_parallel = torch.cuda.device_count()
                except Exception:
                    vllm_tensor_parallel = 1
        print(f"Loading vllm LLM from {args.model_path} with max_model_len={vllm_max_model_len}, tensor_parallel_size={vllm_tensor_parallel} ...")
        model = LLM(model=args.model_path, dtype="auto", tensor_parallel_size=vllm_tensor_parallel, max_model_len=vllm_max_model_len)
        tokenizer = None  # not used in vllm path
    else:
        print(f"Loading tokenizer and model from {args.model_path} ...")
        tokenizer = AutoTokenizer.from_pretrained(args.model_path)
        model = AutoModelForCausalLM.from_pretrained(args.model_path, trust_remote_code=True, device_map=args.device_map)

    correct = 0
    total = 0
    start_time = time.time()

    # Process data in batches
    batch_size = max(1, args.batch_size)
    for i in range(0, len(data), batch_size):
        batch = data[i:i+batch_size]
        total += len(batch)

        if args.model_type == 'pretrained':
            prompts = []
            for sample in batch:
                ops_str = "+".join(str(x) for x in sample['operands'])
                prompt = build_few_shot_prompt(shots, mode=args.mode).format(ops=ops_str)
                prompts.append(prompt)
            outs = predict_with_model_text_batch(model, tokenizer, prompts, max_new_tokens=args.max_new_tokens, temperature=args.temperature, use_vllm=use_vllm, seed=args.seed)
        else:
            batch_messages: List[List[Dict]] = []
            for sample in batch:
                msgs = build_chat_messages(sample, shots, mode=args.mode)
                batch_messages.append(msgs)
            outs = predict_with_chat_batch(model, tokenizer, batch_messages, max_new_tokens=args.max_new_tokens, temperature=args.temperature, use_vllm=use_vllm, seed=args.seed)

        # parse outputs
        for sample, out in zip(batch, outs):
            gt = int(sample['answer'])
            pred = extract_answer_from_text(out)
            is_correct = (pred == gt)
            if is_correct:
                correct += 1

            if args.verbose:
                print(json.dumps({
                    'operands': sample['operands'],
                    'ground_truth': gt,
                    'prediction_raw': out,
                    'prediction_parsed': pred,
                    'correct': is_correct
                }, ensure_ascii=False))

    elapsed = time.time() - start_time
    acc = correct / total if total > 0 else 0.0
    print(f"Done. Accuracy: {acc:.4f} ({correct}/{total}), elapsed: {elapsed:.1f}s")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Evaluate LLM on single-digit addition dataset")
    p.add_argument("--model-path", type=str, required=False, help="模型路径（HuggingFace 本地或远程）")
    p.add_argument("--model-type", choices=["pretrained", "instr_tuned"], default="pretrained", help="pretrained: few-shot 文本提示；instr_tuned: 使用 chat template")
    p.add_argument("--dataset", type=str, required=True, help="数据集文件路径 (jsonl or csv)")
    p.add_argument("--format", choices=["jsonl", "csv"], default="jsonl", help="数据集格式")
    p.add_argument("--max-examples", type=int, default=0, dest='max_examples', help="最多评估样本数量 (0 表示全部)")
    p.add_argument("--num-shots", type=int, default=5, help="few-shot 示例数量")
    p.add_argument("--mode", choices=["direct", "cot"], default="direct", help="direct: 直接回答；cot: chain-of-thought")
    p.add_argument("--no-model", action="store_true", help="不加载模型，直接使用 ground truth 作为预测（用于 pipeline 验证）")
    
    p.add_argument("--max-new-tokens", type=int, default=32, help="generate 的最大新 token 数")
    p.add_argument("--temperature", type=float, default=0.0, help="生成温度")
    p.add_argument("--batch-size", type=int, default=8, help="批大小")
    p.add_argument("--seed", type=int, default=None, help="随机种子")
    p.add_argument("--verbose", action="store_true", help="打印每个样例的原始输出和解析结果")
    
    p.add_argument("--use-vllm", action="store_true", help="使用 vllm 进行高效推理（需安装 vllm）")
    p.add_argument("--vllm-max-model-len", type=int, default=8192, help="vllm LLM 初始化时的 max_model_len，防止KV cache溢出，建议4096~32768")
    p.add_argument("--vllm-tensor-parallel", type=int, default=None, help="vllm tensor_parallel_size，多卡推理时设为GPU数（如4），默认自动检测全部可见GPU")
    p.add_argument("--device-map", type=str, default='auto', dest='device_map', help="device_map 传递给 from_pretrained（例如 'auto'）")
    
    return p.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    evaluate(args)
