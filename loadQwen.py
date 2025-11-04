# Load model directly
from transformers import AutoTokenizer, AutoModelForCausalLM

# path = '/data/jiaty/models/qwen2.5-3b-instruct/qwen/Qwen2.5-3B-Instruct'
path = '/data/jiaty/models/qwen2.5-3b/qwen/Qwen2.5-3B'
tokenizer = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, device_map='auto')
messages = [
    {"role": "user", "content": "Question:1+2+3=?\nAnswer:6\nQuestion:4+5+6=?\nAnswer:15\nQuestion:7+8+9=?\nAnswer:24\nQuestion:4+3+8=?\nAnswer:15\nQuestion:9+6+2=?\nAnswer:"},
]
inputs = tokenizer.apply_chat_template(
	messages,
	add_generation_prompt=True,
	tokenize=True,
	return_dict=True,
	return_tensors="pt",
).to(model.device)

outputs = model.generate(**inputs, max_new_tokens=400)
print(tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:]))