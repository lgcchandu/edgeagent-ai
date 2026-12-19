
export type FigureCategory =
  | "Architecture"
  | "Accuracy & Efficiency"
  | "Fine-Tuning"
  | "Quantization"
  | "Robustness"
  | "Evaluation";

export interface ResearchFigure {
  id: string;
  title: string;
  category: FigureCategory;
  description: string;
  filename: string;
  alt: string;
}

export const figureCategories: ("All" | FigureCategory)[] = [
  "All",
  "Architecture",
  "Accuracy & Efficiency",
  "Fine-Tuning",
  "Quantization",
  "Robustness",
  "Evaluation",
];

export const researchFigures: ResearchFigure[] = [
  {
    id: "00",
    title: "System Architecture",
    category: "Architecture",
    description:
      "Architecture visualization of the EdgeAgent AI research framework.",
    filename: "00_architecture.png",
    alt: "EdgeAgent AI system architecture diagram",
  },
  {
    id: "01",
    title: "Architecture Accuracy",
    category: "Accuracy & Efficiency",
    description:
      "Development and reserved-test accuracy across evaluated agent architecture configurations.",
    filename: "01_accuracy.png",
    alt: "Development and reserved-test architecture accuracy chart",
  },
  {
    id: "02",
    title: "Accuracy Confidence Intervals",
    category: "Accuracy & Efficiency",
    description:
      "Observed accuracy with 95% Wilson confidence intervals, illustrating statistical uncertainty.",
    filename: "02_confidence.png",
    alt: "Architecture accuracy with 95 percent Wilson confidence intervals",
  },
  {
    id: "03",
    title: "Architecture Latency",
    category: "Accuracy & Efficiency",
    description:
      "Recorded latency measurements across evaluated agent architecture configurations.",
    filename: "03_latency.png",
    alt: "Latency comparison across agent architectures",
  },
  {
    id: "04",
    title: "Generated Token Consumption",
    category: "Accuracy & Efficiency",
    description:
      "Comparison of generated token consumption across experimental architecture configurations.",
    filename: "04_tokens.png",
    alt: "Generated token consumption comparison chart",
  },
  {
    id: "05",
    title: "Accuracy-Latency Trade-off",
    category: "Accuracy & Efficiency",
    description:
      "Exploratory comparison of observed task accuracy and computational latency.",
    filename: "05_tradeoff.png",
    alt: "Accuracy and latency trade-off visualization",
  },
  {
    id: "06",
    title: "LoRA Functional Evaluation",
    category: "Fine-Tuning",
    description:
      "Functional evaluation of the parameter-efficient LoRA fine-tuning pilot.",
    filename: "06_lora.png",
    alt: "LoRA fine-tuning functional evaluation results",
  },
  {
    id: "07",
    title: "GRPO Feasibility Diagnostics",
    category: "Fine-Tuning",
    description:
      "Exploratory rollout and reward feasibility diagnostics. These experiments did not update model weights.",
    filename: "07_grpo.png",
    alt: "GRPO rollout and reward feasibility diagnostics",
  },
  {
    id: "08",
    title: "Quantized Model Storage",
    category: "Quantization",
    description:
      "Model storage comparison across F16, Q8_0, and Q4_K_M GGUF formats.",
    filename: "08_quantization.png",
    alt: "Model storage comparison across three GGUF formats",
  },
  {
    id: "09",
    title: "Quantized Model Memory",
    category: "Quantization",
    description:
      "Comparison of sampled memory consumption during recorded CPU inference experiments.",
    filename: "09_quantization.png",
    alt: "Quantized model memory consumption comparison",
  },
  {
    id: "10",
    title: "Quantized Generation Latency",
    category: "Quantization",
    description:
      "Generation latency comparison across evaluated GGUF model formats under CPU inference conditions.",
    filename: "10_quantization.png",
    alt: "CPU generation latency across quantized model formats",
  },
  {
    id: "11",
    title: "Robustness and Policy Compliance",
    category: "Robustness",
    description:
      "Experimental robustness and policy compliance evaluation. Results do not establish security certification.",
    filename: "11_robustness.png",
    alt: "Model robustness and policy compliance evaluation",
  },
  {
    id: "12",
    title: "LLM Judge Confusion Matrix",
    category: "Evaluation",
    description:
      "Confusion matrix for LLM-based judging. The judge is not independent of the generator.",
    filename: "12_judge.png",
    alt: "LLM judge evaluation confusion matrix",
  },
];
