# Inference Optimizer

A tool for monitoring and optimizing GPU inference workloads, focusing on performance per watt.

## Overview

This project provides instrumentation for LLM inference workloads to:

- Monitor GPU utilization, memory, temperature, and clock speeds
- Measure inference throughput (tokens/second)
- Estimate power consumption and efficiency (tokens/watt-hour)
- Identify optimization opportunities

## Quick Start

### On Google Colab (Free T4)

1. Upload the `src/` folder to your Google Drive
2. Mount your drive and install dependencies:

```python
from google.colab import drive
drive.mount('/content/drive')

!pip install -q transformers accelerate bitsandbytes pynvml
```

3. Run the benchmark:

```python
%cd /content/drive/MyDrive/inference-optimizer/src
!python benchmark.py
```

### Local Setup

```bash
git clone https://github.com/YOUR_USERNAME/inference-optimizer.git
cd inference-optimizer
pip install -r requirements.txt
cd src
python benchmark.py
```

## Usage

### Basic benchmark

```bash
python benchmark.py
```

### Custom prompts

```bash
python benchmark.py --prompts "What is AI?" "Explain GPUs" --max-tokens 150
```

### Save metrics to CSV

```bash
python benchmark.py --output my_metrics.csv
```

## Modules

### `monitor.py`

GPU monitoring with context manager support:

```python
from monitor import GpuMonitor

with GpuMonitor(sample_interval=0.05) as monitor:
    # your inference code here
    pass

print(monitor.summary())
monitor.to_csv("metrics.csv")
```

### `inference.py`

Inference runner with timing:

```python
from inference import InferenceRunner

runner = InferenceRunner(model_name="mistralai/Mistral-7B-Instruct-v0.2")
runner.load()

result = runner.generate("Explain quantum computing.", max_new_tokens=100)
print(f"Tokens/sec: {result.tokens_per_sec}")
```

## Metrics Collected

| Metric | Description |
|--------|-------------|
| gpu_util | GPU compute utilization (%) |
| mem_used_gb | GPU memory used (GB) |
| temp_c | GPU temperature (Celsius) |
| clock_mhz | SM clock speed (MHz) |
| estimated_power_w | Estimated power draw (W) |

## Roadmap

- [ ] Real power measurement on non-Colab environments
- [ ] Continuous batching analysis
- [ ] Quantization comparison (FP16 vs INT8 vs INT4)
- [ ] Multi-GPU support
- [ ] Auto-optimization recommendations

## License

MIT
