#!/usr/bin/env python3
"""
generate_single_digit_addition.py

生成指定数量的“个位数加法”问题数据集。

用法示例：
  python generate_single_digit_addition.py --n 3 --num 1000 --output dataset.jsonl
  python generate_single_digit_addition.py --n 5 --num 500 --format csv --output dataset.csv --seed 42

输出格式（JSONL）每行如下：
    {"operands": [1,2,3], "answer": 6}

CSV 输出列为：operands,answer

参数:
  --n        操作数个数 (>=1)
  --num      生成样本数量 (>=1)
  --output   输出文件路径 (默认 stdout)
  --format   输出格式：jsonl 或 csv (默认 jsonl)
  --seed     随机种子 (可选)
  --min-digit 最小位数（包含），默认 0
  --max-digit 最大位数（包含），默认 9
  --example  打印 5 个示例到 stdout 并退出
  --test     运行内置小测试并退出

"""

from __future__ import annotations
import argparse
import csv
import json
import random
import sys
from typing import List, Dict, IO


def generate_operands(n: int, min_digit: int, max_digit: int) -> List[int]:
    return [random.randint(min_digit, max_digit) for _ in range(n)]


def make_record(operands: List[int]) -> Dict:
    return {
        "operands": operands,
        "answer": sum(operands),
    }


def write_jsonl(out: IO[str], records):
    for r in records:
        out.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_csv(out: IO[str], records):
    writer = csv.writer(out)
    writer.writerow(["operands", "answer"])
    for r in records:
        # operands as JSON array string for stable representation
        writer.writerow([json.dumps(r["operands"], ensure_ascii=False), r["answer"]])


def generate_dataset(n: int, num: int, min_digit: int = 0, max_digit: int = 9):
    if n < 1:
        raise ValueError("n must be >= 1")
    if num < 1:
        raise ValueError("num must be >= 1")
    if min_digit > max_digit:
        raise ValueError("min_digit must be <= max_digit")
    for _ in range(num):
        ops = generate_operands(n, min_digit, max_digit)
        yield make_record(ops)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="生成个位数加法数据集 (JSONL 或 CSV)")
    p.add_argument("--n", type=int, required=True, help="操作数个数 (>=1)")
    p.add_argument("--num", type=int, default=1000, help="生成样本数量 (默认 1000)")
    p.add_argument("--output", type=str, default=None, help="输出文件路径 (默认 stdout)")
    p.add_argument("--format", choices=["jsonl", "csv"], default="jsonl", help="输出格式 (jsonl 或 csv)")
    p.add_argument("--seed", type=int, default=None, help="随机种子 (可选)")
    p.add_argument("--min-digit", type=int, default=0, help="最小位数 (包含), 默认 0")
    p.add_argument("--max-digit", type=int, default=9, help="最大位数 (包含), 默认 9")
    p.add_argument("--example", action="store_true", help="打印 5 个示例到 stdout 并退出")
    p.add_argument("--test", action="store_true", help="运行内置测试并退出")
    return p.parse_args(argv)


def run_example(n: int, min_digit: int, max_digit: int, seed: int | None = None, count: int = 5):
    if seed is not None:
        random.seed(seed)
    for rec in generate_dataset(n=n, num=count, min_digit=min_digit, max_digit=max_digit):
        print(json.dumps(rec, ensure_ascii=False))


def run_test():
    # 简单的内置测试：生成少量数据并验证范围与计数
    random.seed(123)
    n, num, min_d, max_d = 4, 10, 0, 9
    data = list(generate_dataset(n=n, num=num, min_digit=min_d, max_digit=max_d))
    assert len(data) == num, f"expected {num} rows, got {len(data)}"
    for r in data:
        assert isinstance(r["answer"], int)
        for d in r["operands"]:
            assert min_d <= d <= max_d
    print("[test] PASS: basic generation checks passed")


def main(argv=None):
    args = parse_args(argv)
    if args.seed is not None:
        random.seed(args.seed)

    if args.test:
        run_test()
        return

    if args.example:
        run_example(n=args.n, min_digit=args.min_digit, max_digit=args.max_digit, seed=args.seed)
        return

    records = generate_dataset(n=args.n, num=args.num, min_digit=args.min_digit, max_digit=args.max_digit)

    # choose output stream
    if args.output is None:
        out = sys.stdout
        close_after = False
    else:
        out = open(args.output, "w", encoding="utf-8")
        close_after = True

    try:
        if args.format == "jsonl":
            write_jsonl(out, records)
        else:
            write_csv(out, records)
    finally:
        if close_after:
            out.close()

    print(f"Wrote {args.num} examples (n={args.n}) to {args.output or 'stdout'} in {args.format} format")


if __name__ == "__main__":
    main()
