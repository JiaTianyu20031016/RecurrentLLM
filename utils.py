from typing import List, Dict, Iterator, Optional
import json
import csv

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
    msgs: List[Dict] = []

    # Use few-shot as user messages followed by assistant replies
    for s in shots:
        if mode == "cot":
            user = {
                "role": "user",
                "content": f"Compute the sum of these single-digit operands step by step: {s['operands']}\n Answer: Let's think step by step."
            }
            assistant = {"role": "assistant", "content": make_cot_demo_line(s['operands'], s['answer'])}
        else:
            user = {
                "role": "user",
                "content": f"Compute the sum of these single-digit operands and give the answer directly: {s['operands']}\n Answer:"
            }
            assistant = {"role": "assistant", "content": str(s['answer'])}

        msgs.extend([user, assistant])

    # current query (only the user message; the model should produce the assistant reply)
    if mode == "cot":
        user_q = {
            "role": "user",
            "content": f"Compute the sum of these single-digit operands step by step: {sample['operands']}\n Answer: Let's think step by step."
        }
    else:
        user_q = {
            "role": "user",
            "content": f"Compute the sum of these single-digit operands and give the answer directly: {sample['operands']}\n Answer:"
        }

    msgs.append(user_q)
    return msgs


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

