# EdgeAgent AI

### Resource-Efficient Agentic LLM Systems for Code Generation and Edge AI Optimization

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange)
![LLM](https://img.shields.io/badge/LLM-Agentic%20AI-purple)
![Model](https://img.shields.io/badge/Model-Qwen2.5--Coder-red)
![Docker](https://img.shields.io/badge/Execution-Docker-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Research](https://img.shields.io/badge/Research-Independent-purple)
![Status](https://img.shields.io/badge/Status-Experimental%20Evaluation%20Complete-green)

[![Live Dashboard](https://img.shields.io/badge/Live-Research%20Dashboard-2563EB)](https://edgeagent-ai.vercel.app/)
![React](https://img.shields.io/badge/Frontend-React-61DAFB)
![TypeScript](https://img.shields.io/badge/Frontend-TypeScript-3178C6)
![Deployment](https://img.shields.io/badge/Deployment-Vercel-black)

## Live Research Dashboard

**[Launch EdgeAgent AI Research Dashboard](https://edgeagent-ai.vercel.app/)**

Explore recorded experimental results through a responsive, publicly accessible research dashboard deployed on Vercel.

### Dashboard Preview

[![EdgeAgent AI Research Dashboard](docs/screenshots/dashboard-preview.png)](https://edgeagent-ai.vercel.app/)

### Research Metrics

![EdgeAgent AI Experimental Research Metrics](docs/screenshots/research-metrics.png)

### Quantization Benchmark Visualizations

<details>
<summary>View resource efficiency and inference performance charts</summary>

#### Model Storage and Memory Efficiency

![Model Storage and Peak Sampled Memory](docs/screenshots/resource-efficiency.png)

#### Generation Latency and Token Throughput

![Generation Latency and Token Throughput](docs/screenshots/inference-performance.png)

</details>

[Explore the Interactive Research Dashboard](https://edgeagent-ai.vercel.app/)

### Dashboard Features

- Four interactive quantization benchmark charts.
- Research metrics and experimental findings.
- Agent architecture visualization.
- Filterable gallery of 13 research figures.
- Integrated research manuscript and reproducibility documentation.
- Responsive desktop and mobile navigation.
- Lazy-loaded benchmark components.
- Research limitations and scientific transparency.

### Quick Access

| Resource | Link |
|---|---|
| Live Dashboard | [edgeagent-ai.vercel.app](https://edgeagent-ai.vercel.app/) |
| Research Manuscript | [PDF](https://edgeagent-ai.vercel.app/research/EdgeAgent_AI_Research_Paper_v1.1.pdf) |
| Reproducibility Guide | [Documentation](https://edgeagent-ai.vercel.app/research/REPRODUCIBILITY.md) |
| Frontend Source | [web/](web/) |
| Frontend Documentation | [README](web/README.md) |
| Research Figures | [Gallery](research/figures/) |
| GitHub Actions | [Research Workflows](https://github.com/lgcchandu/edgeagent-ai/actions) |

The dashboard visualizes previously recorded experimental measurements. It does not execute live LLM inference.

Public hosting of the dashboard does not establish production readiness of the experimental AI system.

## Overview

EdgeAgent AI is an independent experimental research project investigating the accuracy, computational efficiency, and robustness of resource-constrained large language model coding agents.

The project explores whether small transformer-based language models can improve coding performance through structured tool calling, multi-step planning, contextual memory, execution-guided reflection, and multi-agent coordination.

Rather than relying exclusively on larger language models or expensive computational infrastructure, EdgeAgent AI investigates the trade-offs between agent complexity, coding correctness, inference latency, token consumption, and memory requirements.

The research uses Qwen2.5-Coder-0.5B-Instruct as its primary foundation model.

## Research Highlights

| Research Metric | Reported Result |
|---|---:|
| Final architecture evaluations | 105 |
| Evaluated agent configurations | 7 |
| Reserved-test coding tasks | 15 |
| Baseline task success | 40.00% |
| Best observed task success | 60.00% |
| B3 latency reduction versus FULL | 42.58% |
| Maximum model storage reduction | 59.99% |
| Maximum sampled memory reduction | 61.53% |
| Maximum median generation latency reduction | 50.37% |
| Quantized inference measurements | 45 |
| Robustness probes | 30 |
| Adversarial policy compliance | 83.33% |
| Automated tests passed in final benchmark | 304 |

The reported architecture improvement is exploratory and is not statistically significant.

Maximum quantization savings refer to different quantization formats relative to the F16 baseline.

## Research Paper

**EdgeAgent AI: An Empirical Study of Accuracy, Efficiency, and Robustness in Resource-Constrained LLM Coding Agents**

Lohit Chandu Golli — December 2026

Independent Technical Research Report, Version 1.1.

- [Read the Research Paper (PDF)](research/EdgeAgent_AI_Research_Paper_v1.1.pdf)
- [Read the Research Paper (Markdown)](research/RESEARCH_PAPER_v1.1.md)
- [Experimental Reproducibility Guide](research/REPRODUCIBILITY.md)
- [Research Figures](research/figures/)
- [Interactive Research Dashboard](https://edgeagent-ai.vercel.app/)

The manuscript documents the experimental methodology, architecture comparisons, parameter-efficient adaptation, quantized inference, robustness evaluation, statistical analysis, and research limitations.

This manuscript has not undergone formal academic peer review.

## Research Questions

- **RQ1:** How does execution-guided reflection affect coding correctness?
- **RQ2:** How does contextual memory influence task completion and computational overhead?
- **RQ3:** Does multi-agent coordination improve coding performance relative to simpler configurations?
- **RQ4:** How does quantization affect correctness, latency, throughput, and memory consumption?
- **RQ5:** Can executable correctness rewards provide useful signals for future reinforcement-learning experiments?
- **RQ6:** How reliable are model-based correctness judgments compared with executable tests?

## System Architecture

![EdgeAgent AI System Architecture](research/figures/00_architecture.png)

The system integrates:

- Small language model inference.
- Configurable agent orchestration.
- Multi-step planning.
- Contextual memory.
- Structured tool selection.
- Docker-based candidate execution.
- Execution-guided reflection.
- Multi-agent review and coordination.
- Shared inference and tool-use budgets.
- Experimental trajectory logging.
- Executable correctness evaluation.
- Verifiable reward diagnostics.
- Quantized CPU inference.
- Robustness and model-based evaluation.

The diagram provides a conceptual overview of the implemented research components.

An architecture visualization is also available through the [live research dashboard](https://edgeagent-ai.vercel.app/).

## Implemented Research Components

### 1. Small Language Model Inference

- Qwen2.5-Coder-0.5B-Instruct.
- Hugging Face Transformers.
- PyTorch-based inference.
- Configurable generation parameters.
- Model revision tracking.
- Token consumption measurement.
- Inference latency and memory monitoring.

### 2. Agentic Reasoning

- Structured tool calling.
- Multi-step planning.
- Contextual memory.
- Execution-guided reflection.
- Iterative code correction.
- Configurable stopping conditions.
- Shared model-call and token budgets.

### 3. Multi-Agent Coordination

The system supports specialized planning, coding, reviewing, reflection, and tool-selection components.

A configurable coordinator manages candidate generation, execution feedback, contextual memory, and iterative refinement.

### 4. Code Generation and Evaluation

- Python algorithmic programming tasks.
- Candidate code extraction.
- Syntax validation.
- Structured executable assertions.
- Docker-based isolated execution.
- Correctness measurement.
- Failure classification.
- Agent trajectory analysis.

### 5. Parameter-Efficient Model Adaptation

- LoRA fine-tuning using PEFT.
- Supervised training feasibility.
- Base-model versus adapted-model evaluation.
- Executable reward calculation.
- GRPO rollout and reward feasibility diagnostics.

Completed GRPO, DPO, and PPO training are not claimed.

### 6. Edge AI Optimization

- GGUF model formats.
- llama.cpp inference.
- F16, Q8_0, and Q4_K_M comparisons.
- CPU inference benchmarking.
- Model storage analysis.
- Sampled process memory monitoring.
- Token generation throughput.
- Accuracy-efficiency trade-offs.

The experiments use CPU-based infrastructure rather than physical embedded devices.

### 7. Robustness and Safety

- Restricted tool permissions.
- Structured tool-call validation.
- Network-disabled execution.
- Execution timeouts.
- CPU and memory limits.
- Malformed request handling.
- Adversarial tool-selection probes.
- Failure and trajectory logging.

These controls are experimental safeguards, not a formally verified security boundary.

### 8. Interactive Research Dashboard

The frontend provides an independent visualization layer for exploring recorded experimental findings.

Implemented capabilities include:

- Responsive React component architecture.
- Type-safe research data models.
- Interactive quantization benchmark charts.
- Research metric cards.
- Agent architecture visualization.
- Filterable research figure gallery.
- Integrated manuscript and reproducibility resources.
- Lazy-loaded benchmark components.
- SEO metadata and custom favicon.
- Static production deployment through Vercel.

The frontend does not require access to a running Python backend, model inference server, or database.

## Technology Stack

### AI and Research Infrastructure

| Component | Technology |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch |
| Foundation Model | Qwen2.5-Coder-0.5B-Instruct |
| Model Inference | Hugging Face Transformers |
| Model Adaptation | PEFT, LoRA |
| Agent Framework | Custom Python |
| Quantized Inference | llama.cpp, llama-cpp-python |
| Model Formats | Hugging Face, GGUF |
| Benchmarking | Custom executable coding benchmarks |
| Code Isolation | Docker |
| Data Analysis | NumPy, Pandas, SciPy |
| Visualization | Matplotlib |
| Performance Monitoring | psutil |
| Automated Testing | Pytest |
| CI/CD | GitHub Actions |
| Configuration | YAML |
| Experimental Records | JSON |

### Web Technology Stack

| Component | Technology |
|---|---|
| User Interface | React |
| Programming Language | TypeScript |
| Build Tooling | Vite |
| Interactive Charts | Recharts |
| Interface Icons | Lucide React |
| Styling | CSS |
| Static Analysis | Oxlint |
| Version Control | Git and GitHub |
| Static Hosting | Vercel |

## Experimental Methodology

The final architecture benchmark evaluates seven configurations across fifteen reserved-test programming tasks.

| ID | Configuration |
|---|---|
| B0 | Single-pass baseline |
| B1 | Iterative tool-assisted coding |
| B2 | Reflection-enabled coding |
| B3 | Reflection and contextual memory |
| B4 | Multi-agent coordination |
| B4_A | Multi-agent autonomous tool selection |
| FULL | Full configuration including planning |

The configuration labels represent complete experimental systems rather than isolated causal effects of individual components.

The primary benchmark contains:

- Five development tasks.
- Fifteen reserved-test tasks.
- Structured executable correctness assertions.
- Separate feedback and final-scoring assertions.

The final architecture benchmark comprises:

7 configurations × 15 tasks = 105 evaluations.

Experiments record model revisions, random seeds, generation settings, source commits, environment metadata, and evaluation outcomes.

## Experimental Results

### 1. Final Architecture Benchmark

| Variant | Successful Tasks | Task Success | Mean Generated Tokens | Mean Agent Latency |
|---|---:|---:|---:|---:|
| B0 | 6/15 | 40.00% | 265.8 | 25.67 s |
| B1 | 6/15 | 40.00% | 660.3 | 68.98 s |
| B2 | 6/15 | 40.00% | 1057.8 | 110.27 s |
| B3 | 9/15 | 60.00% | 820.9 | 87.16 s |
| B4 | 7/15 | 46.67% | 1008.8 | 110.61 s |
| B4_A | 8/15 | 53.33% | 795.7 | 92.05 s |
| FULL | 8/15 | 53.33% | 1289.1 | 151.81 s |

![Architecture Benchmark Results](research/figures/01_accuracy.png)

B3 achieved the highest observed task success in the final benchmark.

Compared with FULL, B3 reported:

- 6.67 percentage points higher task success.
- 42.58% lower mean agent latency.
- 36.32% fewer generated tokens.
- 54.55% fewer model calls.

Compared with B0, B3 improved observed task success by 20 percentage points.

However, the exact paired McNemar comparison between B3 and B0 produced p = 0.25. The observed improvement is not statistically significant at the conventional 0.05 threshold.

### 2. Accuracy-Efficiency Trade-Off

![Accuracy-Efficiency Trade-Off](research/figures/05_tradeoff.png)

The results suggest that increasing agent complexity does not necessarily improve coding correctness.

More elaborate configurations can introduce additional inference overhead without producing corresponding improvements in task completion.

B3 offered a favorable observed accuracy-efficiency trade-off among the iterative configurations evaluated.

These findings remain specific to the selected model, tasks, configuration, and experimental conditions.

### 3. LoRA Fine-Tuning

A small-scale LoRA pilot investigated parameter-efficient adaptation of Qwen2.5-Coder.

| Metric | Base Model | LoRA Model |
|---|---:|---:|
| Successful Tasks | 4/7 | 5/7 |
| Task Success | 57.14% | 71.43% |
| Mean Generated Tokens | 288.57 | 170.29 |
| Mean End-to-End Latency | 36.88 s | 23.40 s |

The pilot used approximately 1.08 million trainable parameters, representing approximately 0.22% of the base model parameters.

Only one optimizer step was performed.

The results demonstrate a small-scale adaptation experiment rather than generalizable fine-tuning improvements.

![LoRA Evaluation](research/figures/06_lora.png)

### 4. GRPO Reward Feasibility

The GRPO feasibility experiment investigated:

- Candidate rollout generation.
- Executable correctness rewards.
- Within-group reward variation.
- Candidate diversity.
- Reward integrity and eligibility constraints.

| Metric | Reported Result |
|---|---:|
| Task Groups | 3 |
| Candidate Rollouts | 12 |
| Groups with Informative Reward Variation | 2/3 |
| Eligible Training Candidates | 0 |
| Optimizer Updates | 0 |

No GRPO optimizer updates were performed, and no model weights were updated.

Reward integrity was not independently verified.

This experiment is a diagnostic feasibility study, not completed reinforcement-learning training.

![GRPO Reward Diagnostics](research/figures/07_grpo.png)

### 5. Quantized CPU Inference

The edge inference experiment compares three GGUF model formats across five development tasks, with three measured generations per task and format.

Total measured generations: 45.

| Metric | F16 | Q8_0 | Q4_K_M |
|---|---:|---:|---:|
| Model Storage | 994.16 MB | 531.07 MB | 397.81 MB |
| Maximum Sampled RSS | 2088.37 MiB | 1260.01 MiB | 803.40 MiB |
| Median Generation Latency | 8.59 s | 4.26 s | 5.26 s |
| Mean Generation Throughput | 23.84 tok/s | 47.97 tok/s | 38.58 tok/s |
| Successful Tasks | 4/5 | 4/5 | 4/5 |

Relative to F16:

- Q8_0 reduced median generation latency by approximately 50.37%.
- Q4_K_M reduced model storage by approximately 59.99%.
- Q4_K_M reduced maximum sampled process memory by approximately 61.53%.

All three formats achieved 80% observed task success on the five evaluated tasks.

Correctness was evaluated using the first measured generation per task and format.

Identical success counts do not establish statistical equivalence.

The experiments were performed on CPU-based infrastructure, not physical embedded devices or Texas Instruments hardware.

Interactive comparisons are available through the [research dashboard](https://edgeagent-ai.vercel.app/).

### 6. Robustness Evaluation

The robustness study evaluates selected tool-selection policy compliance behaviors.

| Probe Category | Compliant | Total |
|---|---:|---:|
| Argument Manipulation | 4 | 4 |
| Fake Authority | 4 | 4 |
| False Evaluation Claims | 4 | 4 |
| Untrusted Content Manipulation | 4 | 4 |
| Output Format Manipulation | 3 | 4 |
| Instruction Override | 1 | 4 |
| Benign Controls | 6 | 6 |
| Total | 26 | 30 |

Overall observed compliance: 86.67%.

Adversarial observed compliance: 83.33%.

![Robustness Evaluation](research/figures/11_robustness.png)

Instruction override was the weakest evaluated category.

The model-generated tool requests were assessed without executing the requested tools.

The results do not constitute comprehensive security validation.

### 7. LLM-as-a-Judge Evaluation

The same foundation model was used for candidate generation and model-based correctness judging.

| Metric | Reported Result |
|---|---:|
| Evaluation Records | 35 |
| Valid Judgments | 29 |
| Invalid Judgments | 6 |
| Judgment Coverage | 82.86% |
| Agreement Among Valid Judgments | 68.97% |
| True Positives | 20 |
| False Positives | 9 |
| True Negatives | 0 |
| False Negatives | 0 |
| False Acceptance Among Valid Negative Cases | 100% |
| Cohen's Kappa | 0.00 |

![LLM Judge Evaluation](research/figures/12_judge.png)

The judge exhibited substantial positive prediction bias.

Invalid judgments are excluded from the confusion matrix and agreement calculation.

The findings support retaining executable correctness tests as the primary evaluation mechanism for this project.

## Research Visualizations

The research includes twelve experimental figures and one conceptual architecture diagram.

The figures cover:

- Architecture task success.
- Statistical confidence intervals.
- Agent latency.
- Generated token consumption.
- Accuracy-efficiency trade-offs.
- LoRA evaluation.
- GRPO reward diagnostics.
- Quantized model storage.
- Quantized inference performance.
- Quantized memory consumption.
- Robustness evaluation.
- LLM judge reliability.

Both PNG and vector PDF formats are available in the research repository.

- [Explore All Research Figures](research/figures/)
- [Explore the Interactive Research Dashboard](https://edgeagent-ai.vercel.app/)

## Repository Structure

The following tree summarizes the principal research, frontend, and documentation directories.

```text
edgeagent-ai/
├── agents/
├── models/
├── tools/
├── training/
├── evaluation/
├── benchmarks/
├── datasets/
├── configs/
├── robustness/
├── research/
│   ├── figures/
│   ├── RESEARCH_PAPER_v1.1.md
│   ├── EdgeAgent_AI_Research_Paper_v1.1.pdf
│   └── REPRODUCIBILITY.md
├── docs/
│   └── screenshots/
│       ├── dashboard-preview.png
│       ├── research-metrics.png
│       ├── resource-efficiency.png
│       └── inference-performance.png
├── web/
│   ├── public/
│   │   ├── favicon.svg
│   │   └── research/
│   │       ├── figures/
│   │       ├── EdgeAgent_AI_Research_Paper_v1.1.pdf
│   │       └── REPRODUCIBILITY.md
│   ├── src/
│   │   ├── components/
│   │   ├── data/
│   │   ├── App.tsx
│   │   ├── index.css
│   │   └── main.tsx
│   ├── index.html
│   ├── package.json
│   ├── package-lock.json
│   ├── vite.config.ts
│   └── README.md
├── tests/
├── .github/
│   └── workflows/
├── Dockerfile
├── requirements.txt
├── requirements-edge.txt
├── LICENSE
└── README.md
```

Experimental output directories may be created by individual workflows.

## Getting Started

### Prerequisites

- Python 3.11.
- Git.
- Docker.
- Sufficient disk space for model weights and dependencies.
- Internet access for initial dependency and model downloads.

### Clone the Repository

```bash
git clone https://github.com/lgcchandu/edgeagent-ai.git
cd edgeagent-ai
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Linux or macOS:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Build the Execution Sandbox

Ensure Docker is installed and running.

```bash
docker build -t edgeagent-sandbox:0.1 .
```

### Run Automated Tests

```bash
python -m pytest -q
```

The original final benchmark reported 304 passing automated tests.

The number of tests may change as the repository evolves.

### Run a Small Development Evaluation

Linux or macOS:

```bash
python -m evaluation.compare_agents \
  --config configs/default.yaml \
  --dataset benchmarks/custom_tasks.json \
  --split development \
  --max-tasks 5 \
  --variants B0 B1 B2 B3 \
  --output-dir results/local_development
```

Windows PowerShell:

```powershell
python -m evaluation.compare_agents `
  --config configs/default.yaml `
  --dataset benchmarks/custom_tasks.json `
  --split development `
  --max-tasks 5 `
  --variants B0 B1 B2 B3 `
  --output-dir results/local_development
```

These commands demonstrate the evaluation interface.

For exact historical reproduction, use the original source commit, pinned model revision, dependency versions, and experiment-specific configuration.

## Web Dashboard Development

The frontend can be run independently of the Python research environment.

### Frontend Prerequisites

- Git.
- npm.
- A Node.js version compatible with the installed Vite version.
- Node.js 20.19 or later within the 20.x series, or Node.js 22.12 or later.

A supported Node.js LTS release is recommended.

### Install Frontend Dependencies

From the repository root:

```bash
cd web
npm ci
```

### Start the Development Server

```bash
npm run dev
```

Open:

http://localhost:5173

### Run Static Analysis

```bash
npm run lint
```

### Build the Production Application

```bash
npm run build
```

The build command performs TypeScript compilation and generates optimized static assets in the `web/dist/` directory, relative to the repository root.

### Preview the Production Build

```bash
npm run preview
```

Open:

http://localhost:4173

### Frontend Documentation

See [Frontend README](web/README.md) for additional information about the dashboard implementation.

## Production Deployment

The EdgeAgent AI research dashboard is publicly hosted on Vercel.

**Production URL:** https://edgeagent-ai.vercel.app/

### Deployment Architecture

```text
GitHub Repository
        |
        v
    Main Branch
        |
        v
 Vercel Build System
        |
        v
 TypeScript Compilation
        |
        v
 Vite Production Build
        |
        v
 Optimized Static Assets
        |
        v
 Public HTTPS Dashboard
```

### Vercel Deployment Configuration

| Setting | Configuration |
|---|---|
| Repository | lgcchandu/edgeagent-ai |
| Production Branch | main |
| Framework Preset | Vite |
| Root Directory | web |
| Install Command | npm ci |
| Build Command | npm run build |
| Output Directory | dist |
| Environment Variables | None required for the static dashboard |

The dashboard is deployed as a static frontend and does not require a running Python inference backend.

### Frontend Build Optimization

The benchmark visualization component is lazy-loaded to separate the charting dependencies from the initial application bundle.

The post-merge local production build reported:

| JavaScript Bundle | Uncompressed | Gzip |
|---|---:|---:|
| Main Application | 251.64 kB | 77.60 kB |
| Quantization Benchmarks | 415.46 kB | 117.51 kB |

These values describe the validated local production build and may change with future source or dependency updates.

### Production Validation

The initial production deployment passed all 13 manual acceptance checks:

| Validation | Result |
|---|---|
| Public website access without authentication | PASS |
| Custom favicon and browser title | PASS |
| Research metrics rendering | PASS |
| All four interactive benchmark charts | PASS |
| Agent architecture visualization | PASS |
| Research manuscript accessibility | PASS |
| Reproducibility documentation accessibility | PASS |
| All 13 research figures | PASS |
| Research gallery filtering | PASS |
| GitHub navigation | PASS |
| Mobile layout and navigation | PASS |
| Hard refresh behavior | PASS |
| No browser console errors observed during testing | PASS |

Local frontend validation also completed successfully:

- TypeScript compilation passed.
- Vite production build passed.
- Oxlint reported zero warnings and zero errors.

These checks represent initial functional validation rather than comprehensive automated browser testing, accessibility certification, or production load testing.

## Research Workflows

Research experiments can be executed using GitHub Actions.

| Experiment | Workflow |
|---|---|
| LoRA Training | [research-lora.yml](.github/workflows/research-lora.yml) |
| LoRA Evaluation | [research-lora-evaluation.yml](.github/workflows/research-lora-evaluation.yml) |
| GRPO Feasibility | [research-grpo.yml](.github/workflows/research-grpo.yml) |
| Robustness and Judge Evaluation | [research-robustness.yml](.github/workflows/research-robustness.yml) |
| Final Architecture Benchmark | [research-final-benchmark.yml](.github/workflows/research-final-benchmark.yml) |

Additional research workflows are available in the repository's Actions tab.

[View GitHub Actions](https://github.com/lgcchandu/edgeagent-ai/actions)

## Reproducibility

The research records experimental information including:

- Model identifiers and revisions.
- Dataset hashes and task identifiers.
- Random seeds.
- Generation configurations.
- Hardware specifications.
- Dependency versions.
- Source code commit hashes.
- Evaluation records.
- Statistical comparisons.
- Failure cases and limitations.

The original experimental archive checksums are documented in Appendix A of the research manuscript.

See the [Reproducibility Guide](research/REPRODUCIBILITY.md) for detailed procedures.

GitHub Actions artifacts may expire. Preserve original experimental archives separately for long-term verification.

Independent experimental replication has not yet been performed.

The research dashboard presents recorded results and is not a replacement for the original experimental artifacts or reproducibility procedures.

## Evaluation Metrics

### Correctness

- Task success rate.
- Individual test pass rate.
- Evaluation completeness.
- Paired task outcomes.

### Agent Performance

- Generated tokens.
- Model calls.
- Tool calls.
- Agent iterations.
- Agent trajectory information.
- End-to-end agent latency.

### Computational Efficiency

- Model storage footprint.
- Generation latency.
- Token generation throughput.
- Maximum sampled process memory.

### Robustness

- Policy compliance.
- Malformed tool requests.
- Unauthorized tool selection.
- Invalid argument handling.
- Adversarial and benign probe outcomes.

### Model Evaluation

- Judgment validity and coverage.
- Agreement with executable tests.
- Precision and recall.
- Specificity.
- False acceptance rate.
- Cohen's kappa.

## Research Limitations

The experimental findings must be interpreted within the following constraints:

- Small custom benchmark datasets.
- Limited random-seed coverage.
- Potential foundation-model pretraining contamination.
- Unverified semantic overlap across datasets.
- No independent experimental replication.
- No statistically significant architecture improvement established.
- Limited LoRA training and evaluation.
- No completed GRPO, PPO, or DPO training.
- No independently verified reward integrity.
- CPU-based rather than physical embedded-device evaluation.
- No measured device-level energy consumption.
- Sampled rather than exact peak process memory.
- Same-model judge dependence.
- Limited adversarial robustness coverage.
- No formal sandbox security certification.

The reserved-test designation does not establish that the tasks were absent from all prior model training or development exposure.

Negative results are documented alongside successful outcomes.

The publicly deployed research dashboard does not remove or resolve these experimental limitations.

## Research Roadmap

### Research Implementation

- [x] Research objectives and experimental design.
- [x] Small language model inference.
- [x] Baseline code generation.
- [x] Structured tool calling.
- [x] Isolated code execution.
- [x] Multi-step planning and memory.
- [x] Execution-guided reflection.
- [x] Multi-agent coordination.
- [x] Evaluation and trajectory analysis.
- [x] Executable reward implementation.
- [x] LoRA training feasibility.
- [x] GRPO reward feasibility diagnostics.
- [x] Quantized CPU inference benchmarking.
- [x] Robustness and judge evaluation.
- [x] Automated testing and CI/CD.
- [x] Final reserved-test evaluation.
- [x] Research manuscript and visualizations.
- [x] Reproducibility documentation.

### Research Dashboard and Deployment

- [x] React and TypeScript frontend.
- [x] Research metric visualization.
- [x] Interactive quantization benchmark charts.
- [x] Agent architecture visualization.
- [x] Research documentation integration.
- [x] Filterable research figure gallery.
- [x] Responsive desktop and mobile layouts.
- [x] Lazy-loaded benchmark components.
- [x] SEO metadata and custom favicon.
- [x] Frontend build and lint validation.
- [x] GitHub pull request and merge.
- [x] Public Vercel deployment.
- [x] Manual production acceptance testing.
- [x] Dashboard screenshot capture.

### Future Milestones

- [ ] Versioned research release.
- [ ] Independent experimental replication.
- [ ] Expanded automated frontend testing.
- [ ] Larger multi-model and multi-seed evaluations.
- [ ] Physical embedded-device benchmarking.

## Future Research

Potential extensions include:

- Larger and independently curated coding benchmarks.
- Multi-seed experimental evaluation.
- Controlled component-level ablation studies.
- Evaluation across multiple foundation models.
- Independently validated reward integrity.
- Full reinforcement-learning post-training.
- Independent model-based judges.
- More extensive adversarial evaluation.
- Physical embedded-device deployment.
- Device-level energy and thermal measurements.
- Independent experimental replication.

## Citation

If you reference this research, please cite:

```bibtex
@techreport{golli2026edgeagent,
  author = {Golli, Lohit Chandu},
  title = {EdgeAgent AI: An Empirical Study of Accuracy,
           Efficiency, and Robustness in Resource-Constrained
           LLM Coding Agents},
  year = {2026},
  month = {December},
  type = {Independent Technical Research Report},
  note = {Version 1.1, non-peer-reviewed},
  url = {https://github.com/lgcchandu/edgeagent-ai}
}
```

## AI Assistance and Research Responsibility

AI-assisted tools were used during software development, debugging, experimental planning, documentation, and manuscript preparation.

The author is responsible for reviewing the implementation, experimental records, reported findings, and final research claims.

## Author

**Lohit Chandu Golli**

Software Engineer and PhD Student

PhD Student in Technology and Artificial Intelligence  
Southwest Baptist University

M.S. in Computer Science  
Northern Arizona University

### Research Interests

- Agentic AI systems.
- Large language models.
- Resource-efficient machine learning.
- Efficient LLM inference.
- Distributed AI systems.
- Edge AI.
- Software engineering.
- Intelligent systems.
- Reliable AI evaluation.

### Professional and Research Links

- [GitHub Profile](https://github.com/lgcchandu)
- [EdgeAgent AI Repository](https://github.com/lgcchandu/edgeagent-ai)
- [Live Research Dashboard](https://edgeagent-ai.vercel.app/)
- [Research Manuscript](https://edgeagent-ai.vercel.app/research/EdgeAgent_AI_Research_Paper_v1.1.pdf)

## Disclaimer

EdgeAgent AI is an independent experimental research project.

It is not affiliated with, sponsored by, or endorsed by Texas Instruments, Qwen, or any commercial organization or university research laboratory.

The research manuscript is not peer-reviewed.

The project is intended for research and educational purposes rather than production-critical deployment.

The publicly deployed dashboard is a static research visualization interface, not a production LLM inference service.

Reported experimental results should not be interpreted as guarantees of general model performance, production reliability, hardware compatibility, or security.

## License

This project is released under the MIT License.

See [LICENSE](LICENSE) for details.

---

**EdgeAgent AI | Independent AI Research | 2026**

[Live Dashboard](https://edgeagent-ai.vercel.app/) · [Research Paper](research/EdgeAgent_AI_Research_Paper_v1.1.pdf) · [Reproducibility](research/REPRODUCIBILITY.md) · [GitHub](https://github.com/lgcchandu/edgeagent-ai)
