
# EdgeAgent AI — Research Figures

This directory contains experimental visualizations for
EdgeAgent AI, an independent research project investigating
accuracy, computational efficiency, and robustness in
resource-constrained LLM coding agents.

## Figure Index

| Figure | Description | PNG | PDF |
|---|---|---|---|
| 01 | Development and reserved-test accuracy | [PNG](01_accuracy.png) | [PDF](01_accuracy.pdf) |
| 02 | Accuracy with 95% Wilson confidence intervals | [PNG](02_confidence.png) | [PDF](02_confidence.pdf) |
| 03 | Architecture latency | [PNG](03_latency.png) | [PDF](03_latency.pdf) |
| 04 | Generated token consumption | [PNG](04_tokens.png) | [PDF](04_tokens.pdf) |
| 05 | Accuracy-latency trade-off | [PNG](05_tradeoff.png) | [PDF](05_tradeoff.pdf) |
| 06 | LoRA functional evaluation | [PNG](06_lora.png) | [PDF](06_lora.pdf) |
| 07 | GRPO feasibility diagnostics | [PNG](07_grpo.png) | [PDF](07_grpo.pdf) |
| 08 | Quantized model storage | [PNG](08_quantization.png) | [PDF](08_quantization.pdf) |
| 09 | Quantized model memory consumption | [PNG](09_quantization.png) | [PDF](09_quantization.pdf) |
| 10 | Quantized model generation latency | [PNG](10_quantization.png) | [PDF](10_quantization.pdf) |
| 11 | Model robustness and policy compliance | [PNG](11_robustness.png) | [PDF](11_robustness.pdf) |
| 12 | LLM judge confusion matrix | [PNG](12_judge.png) | [PDF](12_judge.pdf) |

## Architecture Accuracy

![Architecture accuracy](01_accuracy.png)

## Accuracy-Efficiency Trade-off

![Accuracy and latency](05_tradeoff.png)

## Model Robustness

![Model robustness](11_robustness.png)

## Experimental Context

- Base model: Qwen2.5-Coder-0.5B-Instruct
- Seven agent architecture configurations
- Five development coding tasks
- Fifteen reserved benchmark tasks
- 105 reserved architecture-task evaluations
- CPU-based inference
- Execution-based correctness evaluation
- F16, Q8_0, and Q4_K_M quantization experiments
- LoRA parameter-efficient fine-tuning pilot
- GRPO rollout and reward feasibility diagnostics

## Figure Formats

- PNG: High-resolution figures for documentation.
- PDF: Vector figures for research reports.

## Research Limitations

- Experiments use small custom benchmark datasets.
- Architecture comparisons use a single model and seed.
- Observed improvements are exploratory.
- GRPO diagnostics did not update model weights.
- Quantization experiments were conducted on CPU runners,
  not physical embedded devices.
- The LLM judge is not independent of the generator.
- Robustness results do not establish security certification.
- Prior benchmark exposure and semantic overlap remain unaudited.

## Research Status

Independent experimental research and technical documentation.
This project is not a peer-reviewed publication and is not
affiliated with any hardware manufacturer or research institution.
