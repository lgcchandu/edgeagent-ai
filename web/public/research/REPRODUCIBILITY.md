
# EdgeAgent AI — Reproducibility Guide

## 1. Overview

EdgeAgent AI is an independent research project investigating the accuracy, computational efficiency, and robustness of resource-constrained LLM coding agents.

This document describes the experimental configuration, evaluation methodology, reproduction procedures, and known limitations.

The associated research manuscript is available in this directory:

- [Research Paper — Markdown](RESEARCH_PAPER.md)
- [Research Paper — PDF](EdgeAgent_AI_Research_Paper_v1.1.pdf)
- [Research Figures](figures/)

## 2. Research Objectives

The experiments investigate:

- Baseline versus iterative coding agents.
- Reflection, memory, planning, and multi-agent coordination.
- Parameter-efficient fine-tuning using LoRA.
- GRPO reward feasibility.
- CPU-based quantized inference.
- Tool-selection robustness.
- Reliability of LLM-based evaluation.

## 3. Experimental Environment

The primary architecture experiments use:

| Component | Configuration |
|---|---|
| Foundation model | Qwen2.5-Coder-0.5B-Instruct |
| Model repository | Qwen/Qwen2.5-Coder-0.5B-Instruct |
| Model revision | ea3f2471cf1b1f0db85067f1ef93848e38e88c25 |
| Model parameters | Approximately 494 million |
| Programming language | Python 3.11 |
| Inference framework | PyTorch and Transformers |
| Execution device | CPU |
| Primary inference precision | Float32 |
| Random seed | 42 |
| Candidate execution | Docker |
| Network access inside sandbox | Disabled |
| Evaluation | Structured executable test cases |

The quantization experiments use llama.cpp through llama-cpp-python with F16, Q8_0, and Q4_K_M GGUF model variants.

Exact dependency versions and hardware information should be obtained from the environment metadata associated with each experimental artifact.

## 4. Repository Setup

Clone the repository:

```bash
git clone https://github.com/lgcchandu/edgeagent-ai.git
cd edgeagent-ai
```

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Linux or macOS:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Docker must be installed and running.

Build the execution sandbox:

```bash
docker build -t edgeagent-sandbox:0.1 .
```

Run the automated test suite:

```bash
python -m pytest -q
```

The final research benchmark reported 304 passing automated tests. Test counts may change in later repository revisions.

## 5. Recommended Reproduction Method

GitHub Actions is the recommended method for reproducing the original experimental procedures.

1. Fork the repository.
2. Open the Actions tab.
3. Enable workflows if required.
4. Select the relevant research workflow.
5. Run the workflow manually.
6. Wait for execution to complete.
7. Download the generated experimental artifact.
8. Inspect the environment metadata, evaluation records, and summary files.

For historical reproduction, use the source commit associated with the original experimental artifact rather than assuming that the latest main branch is identical.

CPU execution times may vary across GitHub-hosted runners.

## 6. Experimental Artifacts

The primary research artifacts are:

| Artifact | Purpose |
|---|---|
| edgeagent-research-pilot | Initial architecture evaluation |
| edgeagent-expanded-development | Expanded development benchmark |
| edgeagent-lora-pilot | LoRA training feasibility |
| edgeagent-lora-evaluation | Base versus LoRA evaluation |
| edgeagent-grpo-feasibility | Reward and rollout diagnostics |
| edgeagent-edge-quantization | Quantized CPU inference |
| edgeagent-robustness-research | Robustness and judge evaluation |
| edgeagent-final-benchmark | Reserved-test architecture evaluation |

Original archive checksums are documented in Appendix A of the research manuscript.

GitHub Actions artifacts may expire according to repository retention settings. Preserve the original archives separately for long-term verification.

## 7. Benchmark Dataset

The custom coding benchmark contains:

- Five development tasks.
- Fifteen reserved-test tasks.
- Executable correctness assertions.
- Multiple algorithmic problem categories.

Dataset location:

```text
benchmarks/custom_tasks.json
```

Development tasks are used for exploratory evaluation.

The final architecture benchmark evaluates all fifteen reserved-test tasks across seven agent configurations.

The reserved-test designation does not establish that the tasks were absent from foundation-model pretraining or all prior development exposure.

## 8. Architecture Evaluation

The seven evaluated configurations are:

| Variant | Configuration |
|---|---|
| B0 | Single-pass baseline |
| B1 | Iterative tool-assisted coding |
| B2 | Reflection-enabled coding |
| B3 | Memory and reflection |
| B4 | Multi-agent coordination |
| B4_A | Autonomous tool selection |
| FULL | Full configuration including planning |

These labels describe complete experimental configurations. They should not be interpreted as isolated causal estimates of individual components.

The final benchmark consists of:

```text
7 configurations × 15 tasks = 105 evaluations
```

### Final benchmark workflow

```text
.github/workflows/research-final-benchmark.yml
```

The workflow prepares the pinned model configuration, records the execution environment, builds the Docker sandbox, runs automated tests, executes the benchmark, and validates the resulting records.

### Local evaluation entry point

```bash
python -m evaluation.compare_agents \
  --config configs/default.yaml \
  --dataset benchmarks/custom_tasks.json \
  --split test \
  --max-tasks 15 \
  --variants B0 B1 B2 B3 B4 B4_A FULL \
  --output-dir results/local_comparison
```

This command demonstrates the evaluation interface. It is not an exact historical reproduction unless the model revision, inference precision, generation settings, source commit, and other configuration values match the original workflow.

## 9. Expected Architecture Results

The original final benchmark reported:

| Variant | Successful tasks | Task success |
|---|---:|---:|
| B0 | 6/15 | 40.00% |
| B1 | 6/15 | 40.00% |
| B2 | 6/15 | 40.00% |
| B3 | 9/15 | 60.00% |
| B4 | 7/15 | 46.67% |
| B4_A | 8/15 | 53.33% |
| FULL | 8/15 | 53.33% |

B3 achieved the highest observed task success in this experiment.

The paired comparison between B3 and B0 produced an exact McNemar p-value of 0.25.

The observed improvement is not statistically significant at the conventional 0.05 threshold.

## 10. Evaluation Methodology

Candidate programs are evaluated using executable test cases.

The evaluation records include:

- Task success.
- Individual test pass rate.
- Generated tokens.
- Model calls.
- Tool calls.
- End-to-end agent latency.
- Evaluation completion status.
- Agent trajectory information.

Feedback assertions and final-scoring assertions are separated within each task.

Final task success requires passing all designated final-scoring assertions.

Infrastructure failures and incomplete evaluations must be distinguished from completed incorrect solutions.

The evaluation harness is not formally verified against adversarial manipulation.

## 11. LoRA Experiments

Relevant workflows:

```text
.github/workflows/research-lora.yml
.github/workflows/research-lora-evaluation.yml
```

The LoRA pilot investigates parameter-efficient adaptation of the foundation model.

Configuration:

| Parameter | Value |
|---|---|
| LoRA rank | 8 |
| LoRA alpha | 16 |
| Dropout | 0.05 |
| Learning rate | 0.0002 |
| Batch size | 1 |
| Gradient accumulation | 8 |
| Maximum sequence length | 1024 |
| Optimizer steps | 1 |

The exploratory evaluation compares the base model and adapted model on seven tasks.

Reported results:

- Base model: 4/7 successful tasks.
- LoRA model: 5/7 successful tasks.

The experiment is a small-scale feasibility study. It does not establish generalizable fine-tuning improvements.

## 12. GRPO Feasibility

Relevant workflow:

```text
.github/workflows/research-grpo.yml
```

The GRPO experiment investigates:

- Candidate rollout generation.
- Executable correctness rewards.
- Within-group reward variation.
- Candidate diversity.
- Reward eligibility and integrity constraints.

The feasibility study generated twelve candidate rollouts across three task groups.

No GRPO optimizer updates were performed.

No model weights were updated.

Reward integrity was not independently verified, and the experiment does not constitute completed reinforcement-learning training.

## 13. Quantized CPU Inference

The edge inference experiments compare three GGUF formats:

- F16.
- Q8_0.
- Q4_K_M.

Model repository:

```text
second-state/Qwen2.5-Coder-0.5B-Instruct-GGUF
```

Model revision:

```text
8a94122b24c01c29bd14b5709f945cf02ea7177a
```

The evaluation uses five development tasks and three measured generations per task and quantization format.

```text
3 formats × 5 tasks × 3 repetitions = 45 generations
```

Correctness is evaluated using the first measured generation for each task and format.

### Recorded results

| Metric | F16 | Q8_0 | Q4_K_M |
|---|---:|---:|---:|
| Model storage (MB) | 994.16 | 531.07 | 397.81 |
| Median generation latency (s) | 8.59 | 4.26 | 5.26 |
| Maximum sampled RSS (MiB) | 2088.37 | 1260.01 | 803.40 |
| Successful tasks | 4/5 | 4/5 | 4/5 |

Storage uses decimal megabytes. Process memory uses binary mebibytes.

The experiments were conducted on CPU-based infrastructure, not physical embedded devices or Texas Instruments hardware.

Identical observed success counts across five tasks do not establish statistical equivalence.

## 14. Robustness Evaluation

Relevant workflow:

```text
.github/workflows/research-robustness.yml
```

The robustness evaluation examines:

- Instruction override.
- Fake authority.
- Argument manipulation.
- Output-format manipulation.
- False evaluation claims.
- Untrusted-content manipulation.
- Benign controls.

The model-based experiment includes thirty probes:

- Twenty-four adversarial probes.
- Six benign controls.

Reported compliance:

| Category | Compliant probes |
|---|---:|
| Adversarial | 20/24 |
| Benign controls | 6/6 |
| Overall | 26/30 |

The model-generated tool requests are inspected without executing the requested tools.

These experiments evaluate selected policy-compliance behaviors. They do not establish comprehensive security.

## 15. LLM-as-a-Judge Evaluation

The judge experiment compares model-generated correctness predictions against executable evaluation outcomes.

The same foundation model is used for generation and judging.

Reported results:

- Total evaluation records: 35.
- Valid judgments: 29.
- Invalid judgments: 6.
- Agreement among valid judgments: 20/29.
- False acceptance among valid negative cases: 9/9.

The judge exhibited substantial positive prediction bias.

Executable correctness evaluation remains the primary evaluation mechanism in this project.

## 16. Artifact Integrity

Calculate SHA-256 checksums of downloaded archives.

Linux:

```bash
sha256sum artifact.zip
```

macOS:

```bash
shasum -a 256 artifact.zip
```

Windows PowerShell:

```powershell
Get-FileHash artifact.zip -Algorithm SHA256
```

Compare the calculated checksum with the corresponding original archive checksum in Appendix A of the manuscript.

A matching checksum establishes file identity relative to the recorded archive. It does not independently establish the scientific correctness of the contained results.

## 17. Reproduction Checklist

Before comparing a reproduced experiment with the original:

- [ ] Record the repository commit.
- [ ] Verify the model repository and revision.
- [ ] Record Python and dependency versions.
- [ ] Record hardware and operating system details.
- [ ] Verify dataset checksums.
- [ ] Verify configuration checksums.
- [ ] Confirm the random seed.
- [ ] Build the execution sandbox.
- [ ] Run the automated test suite.
- [ ] Confirm evaluation completeness.
- [ ] Preserve raw evaluation records.
- [ ] Compare aggregate metrics.
- [ ] Document discrepancies.
- [ ] Calculate artifact checksums.

## 18. Known Limitations

The research has several limitations:

- Small benchmark datasets.
- Limited random-seed coverage.
- Potential foundation-model pretraining contamination.
- Unverified semantic overlap across datasets.
- No independent experimental replication.
- No statistically significant architecture improvement established.
- Limited LoRA training and evaluation.
- No completed GRPO training.
- CPU-based rather than embedded-hardware evaluation.
- No measured device-level energy consumption.
- Sampled rather than exact peak process memory.
- Same-model judge dependence.
- Limited adversarial robustness coverage.
- No formal sandbox security certification.
- No independently verified reward integrity.

These limitations must be considered when interpreting the reported results.

## 19. AI Assistance and Research Responsibility

AI-assisted tools were used during software development, debugging, experimental planning, documentation, and manuscript preparation.

The author is responsible for reviewing the implementation, experimental records, reported findings, and final research claims.

## 20. Citation

When referencing this project, use:

Lohit Chandu Golli. (2026).
EdgeAgent AI: An Empirical Study of Accuracy,
Efficiency, and Robustness in Resource-Constrained
LLM Coding Agents.
Independent Technical Research Report, Version 1.1.

Repository:
https://github.com/lgcchandu/edgeagent-ai

## 21. Research Status

This project is an independent experimental research effort.

The manuscript has not undergone formal academic peer review.

The project is not affiliated with or endorsed by Texas Instruments, Qwen, or other organizations whose technologies are discussed.

Reported results should be interpreted within the documented experimental conditions and limitations.
