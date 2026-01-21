# LLM Quantization Notebooks

A progressive tutorial series for learning model quantization, from basics to advanced techniques.

## Prerequisites

- Google Colab account (free tier works)
- T4 GPU runtime (free on Colab)

## Notebooks

### [01 - Quantization Basics](01_quantization_basics.ipynb)

Learn the fundamentals of quantization:

- **What is quantization?** Converting FP32/FP16 → INT8/INT4
- **The math**: Scale factors, dequantization, error analysis
- **Why PyTorch native quantization fails** for transformers
- **bitsandbytes INT8**: The method that actually works
- **Perplexity measurement**: Comparing FP16 vs INT8 quality

**Key results:**
- INT8 gives ~50% memory reduction
- <1% perplexity increase (negligible quality loss)

### [02 - 4-Bit Quantization](02_4bit_quantization.ipynb)

Advanced quantization for running large models on consumer GPUs:

- **NF4 vs FP4**: Why Normal Float 4 is better for neural networks
- **Double quantization**: Quantize the scale factors too
- **Memory comparison**: FP16 vs INT8 vs 4-bit configurations
- **Load a 7B model on T4**: Impossible in FP16, easy in 4-bit
- **QLoRA preview**: Fine-tuning quantized models

**Key results:**
- 4-bit gives ~75% memory reduction
- 7B models run on 16GB GPU (T4)
- Only ~5% perplexity increase

## Quick Start

1. Open notebook in Google Colab
2. Runtime → Change runtime type → T4 GPU
3. Runtime → Run all

## What's Next

- **Phase 3**: GPTQ, AWQ, GGUF quantization methods
- **Phase 4**: Quantizing your own models
- **Phase 5**: Production deployment

## Cheat Sheet

```python
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

# INT8 quantization
config_8bit = BitsAndBytesConfig(load_in_8bit=True)

# 4-bit NF4 + double quantization (recommended)
config_4bit = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

# Load model
model = AutoModelForCausalLM.from_pretrained(
    "model-name",
    quantization_config=config_4bit,  # or config_8bit
    device_map="auto"
)
```

## Memory Requirements (approximate)

| Model Size | FP16 | INT8 | 4-bit |
|------------|------|------|-------|
| 1B | 2 GB | 1 GB | 0.5 GB |
| 7B | 14 GB | 7 GB | 4 GB |
| 13B | 26 GB | 13 GB | 7 GB |
| 70B | 140 GB | 70 GB | 35 GB |
