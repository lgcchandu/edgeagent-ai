import MetricCard from "./MetricCard";
import { researchMetrics } from "../data/research";
import "./ResearchMetrics.css";

export default function ResearchMetrics() {
  return (
    <section
      className="research-metrics"
      aria-labelledby="research-metrics-title"
    >
      <div className="research-metrics-heading">
        <span className="research-metrics-eyebrow">
          EXPERIMENTAL RESULTS
        </span>

        <h2 id="research-metrics-title">
          Research at a Glance
        </h2>

        <p>
          Measured results from resource-constrained
          LLM coding agent experiments and framework
          validation.
        </p>
      </div>

      <div className="research-metrics-grid">
        {researchMetrics.map((metric) => (
          <MetricCard
            key={metric.id}
            metric={metric}
          />
        ))}
      </div>

      <p className="research-metrics-note">
        Results reflect controlled research experiments
        and framework validation, not production
        performance guarantees.
      </p>
    </section>
  );
}
