import time
from dataclasses import dataclass
from typing import List, Optional
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

@dataclass
class InferenceResult:
    prompt: str
    response: str
    input_tokens: int
    output_tokens: int
    duration_sec: float
    tokens_per_sec: float

class InferenceRunner:
    def __init__(self, model_name: str = "mistralai/Mistral-7B-Instruct-v0.2", load_in_4bit: bool = True):
        self.model_name = model_name
        self.load_in_4bit = load_in_4bit
        self.model = None
        self.tokenizer = None

    def load(self):
        print(f"Loading {self.model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            load_in_4bit=self.load_in_4bit
        )
        print("Model loaded.")

    def generate(self, prompt: str, max_new_tokens: int = 100, temperature: float = 0.7) -> InferenceResult:
        if self.model is None:
            self.load()

        inputs = self.tokenizer(prompt, return_tensors="pt").to("cuda")
        input_tokens = inputs["input_ids"].shape[1]

        torch.cuda.synchronize()
        start = time.perf_counter()

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            pad_token_id=self.tokenizer.eos_token_id
        )

        torch.cuda.synchronize()
        duration = time.perf_counter() - start

        output_tokens = outputs.shape[1] - input_tokens
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        return InferenceResult(
            prompt=prompt,
            response=response,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            duration_sec=round(duration, 3),
            tokens_per_sec=round(output_tokens / duration, 1)
        )

    def generate_batch(self, prompts: List[str], max_new_tokens: int = 100) -> List[InferenceResult]:
        results = []
        for prompt in prompts:
            results.append(self.generate(prompt, max_new_tokens))
        return results
