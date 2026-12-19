import BenchmarkChart from "./BenchmarkChart";
import "./QuantizationBenchmarks.css";

export default function QuantizationBenchmarks() {
  return (
    <section
      id="benchmarks"
      className="quantization-benchmarks"
    >
      <div className="quantization-heading">
        <span className="quantization-eyebrow">
          PERFORMANCE ANALYSIS
        </span>

        <h2>Quantization Benchmarks</h2>

        <p>
          Comparative evaluation of F16, Q8_0, and
          Q4_K_M model formats across storage, memory,
          generation latency, and token throughput.
        </p>
      </div>

      <div className="quantization-grid">
        <BenchmarkChart
          title="Model Storage"
          description="Model file size across quantization formats."
          dataKey="storageMB"
          unit="MB"
        />

        <BenchmarkChart
          title="Peak Sampled Memory"
          description="Peak sampled memory during CPU inference."
          dataKey="peakSampledMemoryMiB"
          unit="MiB"
        />

        <BenchmarkChart
          title="Generation Latency"
          description="Median generation latency across recorded experiments."
          dataKey="medianLatencySeconds"
          unit="seconds"
        />

        <BenchmarkChart
          title="Token Throughput"
          description="Generation throughput across model formats."
          dataKey="tokensPerSecond"
          unit="tokens/s"
          higherIsBetter
        />
      </div>

      <div className="quantization-note">
        <strong>Research context:</strong> Results are
        based on 45 recorded CPU inference generations
        using Qwen2.5-Coder-0.5B-Instruct. These are
        controlled experimental measurements, not
        live inference or production guarantees.
      </div>
    </section>
  );
}