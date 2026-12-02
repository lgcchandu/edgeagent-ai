# EdgeAgent AI

### Resource-Efficient Agentic LLM Systems for Code Generation and Edge AI Optimization

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange)
![LLM](https://img.shields.io/badge/LLM-Agentic%20AI-purple)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Research%20in%20Progress-yellow)

## Overview

EdgeAgent AI is an independent research project investigating
resource-efficient large language model agents for code generation,
software optimization, and resource-constrained inference.

The project explores how small transformer-based language models
can solve programming tasks through structured tool calling,
multi-step planning, contextual memory, execution feedback,
multi-agent collaboration, and iterative self-correction.

The primary objective is to evaluate whether agentic reasoning
and execution-guided feedback can improve coding performance
without relying exclusively on larger language models or
expensive computational infrastructure.

## Research Motivation

Large language models demonstrate significant capabilities in
software engineering and code generation. However, deploying
these models in resource-constrained environments introduces
challenges involving:

- Computational efficiency
- Memory consumption
- Inference latency
- Code correctness
- Reasoning reliability
- Tool-use safety
- Deployment constraints

This research investigates the trade-offs between agent
complexity, coding performance, and computational cost.

## Research Questions

RQ1: Does execution-guided self-reflection improve code
generation correctness compared with single-pass generation?

RQ2: Does contextual memory improve multi-step task completion
without introducing excessive computational overhead?

RQ3: Does multi-agent collaboration improve coding performance
relative to a single-agent architecture under comparable
inference budgets?

RQ4: How does model quantization affect coding accuracy,
inference latency, throughput, and memory consumption?

RQ5: Can reinforcement learning with verifiable execution
rewards improve coding performance on held-out tasks?

RQ6: How reliable are model-based judgments compared with
deterministic unit-test-based evaluation?

## Research Hypotheses

- H1: Execution-guided correction improves task completion
  relative to single-pass code generation.
- H2: Structured memory improves selected multi-step tasks,
  but may increase latency and token consumption.
- H3: Multi-agent collaboration improves selected complex
  coding tasks when evaluated under comparable token budgets.
- H4: Quantized inference reduces memory requirements,
  potentially introducing a correctness trade-off.
- H5: Verifiable execution rewards provide a useful training
  signal for coding tasks.
- H6: LLM-based judgments may disagree with deterministic
  correctness measurements.

These hypotheses have not yet been experimentally validated.

## Proposed System Architecture

```mermaid
flowchart TD
    A[Programming Task] --> B[Small Language Model]
    B --> C[Agent Orchestrator]

    C --> D[Planner]
    C --> E[Coder]
    C --> F[Reviewer]
    C --> G[Evaluator]

    C <--> H[Contextual Memory]

    D --> E
    E --> I[Structured Tool Interface]
    I --> J[Isolated Code Execution]

    J --> K[Unit Test Results]
    J --> L[Performance Metrics]

    K --> F
    F --> M[Self-Reflection]
    M --> C

    K --> N[Verifiable Reward Engine]
    L --> N

    G --> O[Evaluation Pipeline]
    N --> O

    O --> P[Correctness Analysis]
    O --> Q[Trajectory Analysis]
    O --> R[Edge Inference Benchmarks]
    O --> S[Robustness and Safety]
```

## Planned Research Components

### 1. Small Language Model Inference

- Transformer-based coding models
- Local inference using Hugging Face Transformers
- CPU and GPU execution where available
- Configurable generation parameters
- Token consumption and inference latency tracking

### 2. Agentic Reasoning

- Structured tool calling
- Multi-step task planning
- Contextual memory
- Execution-guided self-reflection
- Iterative code correction
- Configurable stopping conditions

### 3. Multi-Agent Orchestration

The proposed architecture includes four specialized roles:

- Planner: decomposes programming tasks.
- Coder: generates candidate implementations.
- Reviewer: identifies potential defects and improvements.
- Evaluator: assesses correctness and efficiency.

### 4. Code Generation and Optimization

- Python programming tasks
- C++ programming tasks
- Algorithmic problem-solving
- Automated code testing
- Runtime analysis
- Memory profiling
- Correctness-preserving optimization

### 5. Reinforcement Learning and Model Adaptation

Planned investigations include:

- Execution-based verifiable rewards
- Supervised fine-tuning
- Parameter-efficient fine-tuning using LoRA
- Preference-based learning
- Direct Preference Optimization (DPO)
- Group Relative Policy Optimization (GRPO)
- Proximal Policy Optimization (PPO) feasibility

Post-training experiments will depend on available
computational resources.

### 6. Edge AI Optimization

- Quantized model inference
- CPU-based performance benchmarking
- Model memory footprint analysis
- Token generation throughput
- Accuracy-efficiency trade-offs
- Resource-constrained deployment feasibility

CPU benchmarking will be distinguished from actual
embedded-device deployment.

### 7. Robustness and Safety

- Restricted tool permissions
- Network-disabled execution environments
- Execution timeouts
- CPU and memory limits
- Input validation
- Malformed tool-call handling
- Prompt injection resistance evaluation
- Failure recovery and trajectory logging

## Proposed Technology Stack

| Component | Technology |
|---|---|
| Programming | Python, C++ |
| Deep Learning | PyTorch |
| Language Models | Qwen2.5-Coder |
| Model Inference | Hugging Face Transformers |
| Model Adaptation | PEFT, LoRA |
| LLM Post-Training | TRL |
| Agent Framework | Custom Python |
| Quantized Inference | llama.cpp, GGUF |
| Benchmarks | HumanEval, MBPP |
| Code Isolation | Docker |
| Data Analysis | NumPy, Pandas |
| Visualization | Matplotlib |
| Performance Monitoring | psutil |
| Automated Testing | Pytest |
| CI/CD | GitHub Actions |

## Experimental Methodology

The project will compare the following agent configurations.

| ID | Configuration |
|---|---|
| B0 | Single-pass LLM code generation |
| B1 | LLM with execution feedback |
| B2 | LLM with self-reflection |
| B3 | LLM with self-reflection and memory |
| B4 | Multi-agent collaboration |
| B5 | Quantized inference |
| B6 | Fine-tuned model, if feasible |
| B7 | Reinforcement-learning post-trained model, if feasible |

Experiments will use consistent task sets, documented model
versions, reproducible configurations, and controlled
generation budgets wherever applicable.

Development tasks and final evaluation tasks will be separated.

Comparisons will account for differences in token consumption,
model calls, computational resources, and execution budgets.

## Evaluation Metrics

### Correctness

- Pass@1
- Unit test pass rate
- Task completion rate
- Compilation success rate
- Code execution success rate

### Agent Performance

- Number of reasoning iterations
- Number of tool calls
- Tool execution success rate
- Self-correction success rate
- Agent trajectory length
- Token consumption per task

### Computational Efficiency

- End-to-end latency
- Time to first token
- Tokens generated per second
- Peak process memory
- Model storage footprint
- Code execution runtime

### Robustness

- Invalid tool-call rate
- Execution timeout rate
- Recovery from failed execution
- Performance under malformed inputs
- Safety-policy violations

### Model Evaluation

- Deterministic unit-test evaluation
- LLM-as-judge evaluation
- Agreement between evaluation methods
- Error analysis
- Ablation studies

## Planned Repository Structure

```text
edgeagent-ai/
├── agents/
├── models/
├── tools/
├── training/
├── evaluation/
├── benchmarks/
├── datasets/
├── experiments/
├── configs/
├── results/
│   └── figures/
├── research/
├── tests/
├── .github/
│   └── workflows/
├── Dockerfile
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## Research Roadmap

- [x] Repository initialization
- [x] Research objectives and experimental design
- [ ] Project configuration and dependencies
- [ ] Small language model inference
- [ ] Baseline code generation
- [ ] Structured tool calling
- [ ] Isolated code execution
- [ ] Multi-step planning and memory
- [ ] Execution-guided self-reflection
- [ ] Multi-agent orchestration
- [ ] Evaluation and trajectory analysis
- [ ] Verifiable reward implementation
- [ ] Parameter-efficient fine-tuning
- [ ] Reinforcement learning feasibility experiments
- [ ] Quantized inference benchmarking
- [ ] Robustness and safety evaluation
- [ ] Automated testing and CI/CD
- [ ] Full experimental evaluation
- [ ] Research report and visualizations
- [ ] Versioned research release

## Experimental Results

Experimental results will be published after implementation
and reproducible evaluation.

No performance claims are made at this stage.

## Reproducibility

Research experiments will document:

- Model identifiers and revisions
- Dataset versions and task identifiers
- Random seeds
- Generation configurations
- Hardware specifications
- Dependency versions
- Source code commit hashes
- Evaluation methodology
- Raw experimental results
- Failure cases and limitations

## Research Ethics and Limitations

This project is intended for educational and independent
research purposes.

Generated code will be treated as untrusted and evaluated
using restricted execution environments.

Public coding benchmarks may overlap with language model
pretraining data. Benchmark contamination will therefore be
considered when interpreting results.

Small-scale experiments may not generalize to larger models,
production workloads, or physical embedded devices.

Negative results and unsuccessful experiments will be
documented alongside successful outcomes.

## Author

Lohit Chandu Golli

PhD Student in Technology and Artificial Intelligence
Southwest Baptist University

M.S. in Computer Science
Northern Arizona University

GitHub: https://github.com/lgcchandu

## Disclaimer

EdgeAgent AI is an independent research project and is not
affiliated with, sponsored by, or endorsed by any commercial
organization or university research laboratory.

## License

This project is released under the MIT License.
