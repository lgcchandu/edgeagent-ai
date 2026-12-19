export type QuantizationFormat = "F16" | "Q8_0" | "Q4_K_M";

export interface QuantizationResult {
  format: QuantizationFormat;
  storageMB: number;
  peakSampledMemoryMiB: number;
  medianLatencySeconds: number;
  tokensPerSecond: number;
}

export interface ResearchMetric {
  id: string;
  label: string;
  value: number;
  unit: string;
  description: string;
  source: string;
}

export interface ResearchMetadata {
  title: string;
  version: string;
  model: string;
  executionDevice: string;
  repositoryUrl: string;
  methodology: string;
  limitations: string[];
}
