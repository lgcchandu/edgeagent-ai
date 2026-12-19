import type {
  QuantizationResult,
  ResearchMetric,
  ResearchMetadata,
} from "../types/research";

export const researchMetadata: ResearchMetadata = {
  title: "EdgeAgent AI",
  version: "1.1",
  model: "Qwen2.5-Coder-0.5B-Instruct",
  executionDevice: "CPU",
  repositoryUrl: "https://github.com/lgcchandu/edgeagent-ai",
  methodology:
    "Controlled evaluation of resource-efficient LLM coding agents using architecture ablations, quantization, and executable coding benchmarks.",
  limitations: [
    "Results represent recorded experiments, not live inference.",
    "Evaluation is limited to the tested model and workloads.",
    "Performance may vary across hardware configurations.",
    "Observed task success does not establish general equivalence.",
  ],
};

export const quantizationResults: QuantizationResult[] = [
  {
    format: "F16",
    storageMB: 994.16,
    peakSampledMemoryMiB: 2088.37,
    medianLatencySeconds: 8.59,
    tokensPerSecond: 23.84,
  },
  {
    format: "Q8_0",
    storageMB: 531.07,
    peakSampledMemoryMiB: 1260.01,
    medianLatencySeconds: 4.26,
    tokensPerSecond: 47.97,
  },
  {
    format: "Q4_K_M",
    storageMB: 397.81,
    peakSampledMemoryMiB: 803.4,
    medianLatencySeconds: 5.26,
    tokensPerSecond: 38.58,
  },
];

export const researchMetrics: ResearchMetric[] = [
  {
    id: "memory-reduction",
    label: "Memory Reduction",
    value: 61.53,
    unit: "%",
    description: "Q4_K_M compared with F16 sampled memory.",
    source: "Research manuscript v1.1, Section VII",
  },
  {
    id: "storage-reduction",
    label: "Model Storage Reduction",
    value: 59.99,
    unit: "%",
    description: "Q4_K_M compared with F16 model storage.",
    source: "Research manuscript v1.1, Section VII",
  },
  {
    id: "latency-reduction",
    label: "Generation Latency Reduction",
    value: 50.37,
    unit: "%",
    description: "Q8_0 compared with F16 median generation latency.",
    source: "Research manuscript v1.1, Section VII",
  },
  {
    id: "automated-tests",
    label: "Passing Automated Tests",
    value: 304,
    unit: "",
    description: "Reported final research artifact test count.",
    source: "Research manuscript v1.1, Section X",
  },
  {
    id: "architecture-evaluations",
    label: "Architecture Evaluations",
    value: 105,
    unit: "",
    description: "Seven configurations evaluated across 15 tasks.",
    source: "Research manuscript v1.1",
  },
  {
    id: "measured-generations",
    label: "Measured Generations",
    value: 45,
    unit: "",
    description: "Recorded quantized CPU inference generations.",
    source: "Research manuscript v1.1, Section VII",
  },
];
