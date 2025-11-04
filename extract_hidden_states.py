#!/usr/bin/env python3
"""
extract_hidden_states.py

从多操作数加法数据集中对每个样例运行模型的前向传播，抽取若干层（或每隔几层）在指定 token 位置上的 hidden states，保存为 .npz 文件并生成 metadata jsonl 以便后续 probe 训练。

说明：
- 目前仅支持 transformers 的 AutoModelForCausalLM 路径（vllm 不支持直接返回 hidden states），
- 每个样例将输出一个压缩的 numpy 文件（.npz），键为 layer_{i}，值为 (seq_len, hidden_size) 的数组（该层对所有 tokens 的 hidden states），metadata.jsonl 中记录样例信息与对应 npz 文件名。

示例：
  python extract_hidden_states.py --model-path /data/jiaty/models/Qwen2.5-7B/ --dataset 10digits.jsonl --out-dir hs_out --max-examples 100 --layer-interval 5 --token-positions last

"""

from __future__ import annotations
import argparse
import json
import os
import random
import sys
import time
from typing import List, Dict, Iterator, Optional

import csv
import numpy as np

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
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                ops = json.loads(r.get("operands", "[]"))
                ans = int(r.get("answer")) if r.get("answer") is not None else None
                yield {"operands": ops, "answer": ans}


def build_few_shot_prompt(samples: List[Dict], mode: str = "direct") -> str:
    # reuse simple few-shot prompt as in eval script
    lines: List[str] = []
    if mode == "cot":
        for s in samples:
            expr = "+".join(str(x) for x in s['operands'])
            # simple CoT: emit the final answer only in demo
            lines.append(f"Question: {expr}=?\nAnswer: Let's think step by step.\n{'+'.join(str(x) for x in s['operands'])}={s['answer']}")
        base = "\n".join(lines) + "\nQuestion: {ops}=?\nAnswer: Let's think step by step.\n"
    else:
        for s in samples:
            expr = "+".join(str(x) for x in s['operands'])
            lines.append(f"Question: {expr}=?\nAnswer: {s['answer']}")
        base = "\n".join(lines) + "\nQuestion: {ops}=?\nAnswer: "
    return base


def parse_token_positions(spec: str, seq_len: int) -> List[int]:
    spec = spec.strip()
    if spec == "last":
        return [seq_len - 1]
    if spec == "all":
        return list(range(seq_len))
    # comma separated ints/ranges like 0,2,4 or 1:4
    toks: List[int] = []
    for part in spec.split(','):
        part = part.strip()
        if not part:
            continue
        if ':' in part:
            a, b = part.split(':', 1)
            a_i = int(a)
            b_i = int(b)
            toks.extend(list(range(a_i, b_i)))
        else:
            toks.append(int(part))
    # clip into [0, seq_len)
    toks = [min(max(0, t), seq_len - 1) for t in toks]
    # unique preserve order
    seen = set()
    out = []
    for t in toks:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def parse_layers(spec: Optional[str], total_layers: int, interval: Optional[int]) -> List[int]:
    # hidden_states returned by transformers typically include embedding outputs as hidden_states[0]
    # and then each Transformer layer as subsequent entries. We'll index layers by the index in hidden_states (0..L)
    if spec:
        spec = spec.strip()
        parts = [p.strip() for p in spec.split(',') if p.strip()]
        layers = []
        for p in parts:
            if ':' in p:
                a, b = p.split(':', 1)
                a_i = int(a)
                b_i = int(b)
                layers.extend(list(range(a_i, b_i)))
            else:
                layers.append(int(p))
        layers = [l for l in layers if 0 <= l < total_layers]
        return sorted(set(layers))
    if interval and interval > 0:
        return list(range(0, total_layers, interval))
    # default: take all
    return list(range(total_layers))


def save_hidden_states_npz(out_dir: str, idx: int, hidden_states: List[np.ndarray], layers: List[int]) -> str:
    # hidden_states: sequence of (seq_len, hidden_size) numpy arrays for one example's layers
    data = {}
    for l in layers:
        arr = hidden_states[l]
        data[f"layer_{l}"] = arr
    fname = f"{idx:06d}.npz"
    path = os.path.join(out_dir, fname)
    np.savez_compressed(path, **data)
    return fname


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Extract hidden states for datapoints to build probe dataset")
    p.add_argument("--model-path", type=str, required=True)
    p.add_argument("--dataset", type=str, required=True)
    p.add_argument("--format", choices=["jsonl", "csv"], default="jsonl")
    p.add_argument("--max-examples", type=int, default=0)
    p.add_argument("--num-shots", type=int, default=0, help="few-shot demo count to prepend to prompt")
    p.add_argument("--mode", choices=["direct", "cot"], default="direct")
    p.add_argument("--out-dir", type=str, default="hidden_states_out")
    p.add_argument("--layer-interval", type=int, default=0, help="extract every k layers (if >0)")
    p.add_argument("--layers", type=str, default=None, help="explicit layer list/ranges e.g. 0,2,4 or 0:5")
    p.add_argument("--token-positions", type=str, default="last", help="which token positions to consider: last|all|0,2 or 1:4")
    p.add_argument("--device-map", type=str, default='auto')
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--trust-remote-code", action="store_true")
    return p.parse_args(argv)


def main():
    args = parse_args()

    # seed
    if args.seed is not None:
        os.environ['PYTHONHASHSEED'] = str(args.seed)
        random.seed(args.seed)
        np.random.seed(args.seed)
        try:
            import torch
            torch.manual_seed(args.seed)
            try:
                torch.cuda.manual_seed_all(args.seed)
            except Exception:
                pass
        except Exception:
            pass

    if AutoTokenizer is None or AutoModelForCausalLM is None:
        print("transformers not available in this environment", file=sys.stderr)
        return

    # prepare dataset
    data_iter = read_dataset(args.dataset, fmt=args.format)
    data = []
    for i, d in enumerate(data_iter):
        data.append(d)
        if args.max_examples and len(data) >= args.max_examples:
            break
    if len(data) == 0:
        print("No data loaded", file=sys.stderr)
        return

    # few-shot samples
    shots = []
    if args.num_shots > 0:
        shots = random.sample(data, min(args.num_shots, len(data)))

    # prepare outputs
    os.makedirs(args.out_dir, exist_ok=True)
    meta_path = os.path.join(args.out_dir, "metadata.jsonl")
    meta_f = open(meta_path, "w", encoding="utf-8")

    print(f"Loading tokenizer and model from {args.model_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, trust_remote_code=args.trust_remote_code, device_map=args.device_map)
    model.eval()

    # helper to build prompts/messages
    def build_prompt_for_sample(sample: Dict) -> Dict:
        if args.num_shots > 0:
            prompt = build_few_shot_prompt(shots, mode=args.mode).format(ops="+".join(str(x) for x in sample['operands']))
            return {"input_text": prompt}
        else:
            expr = "+".join(str(x) for x in sample['operands'])
            text = f"Question: {expr}=?\nAnswer:" if args.mode == 'direct' else f"Question: {expr}=?\nAnswer: Let's think step by step."
            return {"input_text": text}

    total_start = time.time()
    processed = 0
    for idx, sample in enumerate(data):
        info = build_prompt_for_sample(sample)
        # tokenize
        if hasattr(tokenizer, "apply_chat_template") and args.num_shots >= 0:
            # prefer chat template if available
            try:
                tok_out = tokenizer.apply_chat_template([{"role":"user","content": info['input_text']}], add_generation_prompt=False, tokenize=True, return_tensors='pt')
            except Exception:
                tok_out = tokenizer(info['input_text'], return_tensors='pt')
        else:
            tok_out = tokenizer(info['input_text'], return_tensors='pt')

        # move tensors to model device
        try:
            device = next(model.parameters()).device
            tok_out = {k: v.to(device) for k, v in tok_out.items()}
        except Exception:
            pass

        # forward
        with __import__('torch').no_grad():
            out = model(**tok_out, output_hidden_states=True, return_dict=True)

        hidden_states = out.hidden_states  # tuple length = num_layers (+1 for embeddings)
        # convert each layer to numpy for this example (batch dim assumed 1)
        hs_np = []
        for layer in hidden_states:
            # layer: (batch, seq_len, hidden_size)
            arr = layer.detach().cpu().numpy()
            # take first batch element
            hs_np.append(arr[0])

        total_layers = len(hs_np)
        layers_to_extract = parse_layers(args.layers, total_layers, args.layer_interval)

        seq_len = hs_np[0].shape[0]
        token_pos_list = parse_token_positions(args.token_positions, seq_len)

        # we save full layer arrays but metadata will note token positions
        npz_name = save_hidden_states_npz(args.out_dir, idx, hs_np, layers_to_extract)

        meta = {
            'index': idx,
            'operands': sample.get('operands'),
            'answer': sample.get('answer'),
            'npz': npz_name,
            'layers': layers_to_extract,
            'token_positions': token_pos_list,
            'seq_len': seq_len,
        }
        meta_f.write(json.dumps(meta, ensure_ascii=False) + "\n")

        processed += 1
        if args.verbose:
            print(f"Saved sample {idx} -> {npz_name}; layers={layers_to_extract}; token_pos={token_pos_list}")

    meta_f.close()
    elapsed = time.time() - total_start
    print(f"Done. Processed {processed} samples, elapsed {elapsed:.1f}s. Metadata at {meta_path}")


if __name__ == '__main__':
    main()
