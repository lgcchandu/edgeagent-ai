# EdgeAgent AI — Research Dashboard

A responsive research dashboard presenting the experimental
findings, system architecture, and reproducibility artifacts
of EdgeAgent AI.

EdgeAgent AI investigates resource-efficient LLM coding agents
through bounded orchestration, model quantization, and
execution-based evaluation.

## Features

- Research metrics and experimental findings
- Interactive quantization benchmark charts
- Agent architecture visualizations
- Filterable gallery of 13 research figures
- Research manuscript and reproducibility resources
- Responsive desktop and mobile layouts
- Lazy-loaded benchmark components
- Research limitations and scientific transparency

## Technology Stack

- React
- TypeScript
- Vite
- Recharts
- Lucide React
- CSS
- Oxlint

## Getting Started

From the repository root:

```bash
cd web
npm ci
npm run dev
```

Open http://localhost:5173 in your browser.

Use a Node.js version compatible with the installed Vite version.

## Production Build

```bash
npm run build
npm run preview
```

The production build is generated in the `dist/` directory.

## Code Quality

```bash
npm run lint
```

The build command also performs TypeScript compilation.

## Project Structure

```text
web/
├── public/
│   ├── favicon.svg
│   └── research/
│       ├── figures/
│       ├── EdgeAgent_AI_Research_Paper_v1.1.pdf
│       └── REPRODUCIBILITY.md
├── src/
│   ├── components/
│   ├── data/
│   ├── types/
│   ├── utils/
│   ├── App.tsx
│   ├── App.css
│   ├── index.css
│   └── main.tsx
├── index.html
├── package.json
├── package-lock.json
└── vite.config.ts
```

## Research Highlights

The dashboard presents recorded experimental results using
Qwen2.5-Coder-0.5B-Instruct and CPU-based inference.

| Metric | Reported Result |
|---|---:|
| Peak sampled memory reduction | 61.53% |
| Model storage reduction | 59.99% |
| Median generation latency reduction | 50.37% |
| Reserved architecture-task evaluations | 105 |
| Measured quantized generations | 45 |

Memory and storage reductions compare Q4_K_M against F16.
Generation latency reduction compares Q8_0 against F16.

## Research Transparency

This dashboard presents previously recorded experimental
measurements. It does not perform live LLM inference.

Results are specific to the evaluated model, workloads,
hardware configurations, and experimental methodology.

The project represents independent experimental research,
not a peer-reviewed publication or a guarantee of
production-scale performance.

## Research Resources

- [Main Repository](https://github.com/lgcchandu/edgeagent-ai)
- [Research Manuscript](./public/research/EdgeAgent_AI_Research_Paper_v1.1.pdf)
- [Reproducibility Guide](./public/research/REPRODUCIBILITY.md)
- [Research Figures](./public/research/figures/)

## Author

**Lohit Chandu Golli**

Software Engineer & PhD Researcher

Research interests: Artificial Intelligence, Agentic Systems,
Efficient LLM Inference, and Distributed AI Systems.

[GitHub Profile](https://github.com/lgcchandu)

---

EdgeAgent AI | Independent Research | 2026
