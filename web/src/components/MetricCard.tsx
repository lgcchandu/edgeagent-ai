import type { ResearchMetric } from "../types/research";
import "./MetricCard.css";

interface MetricCardProps {
  metric: ResearchMetric;
}

export default function MetricCard({ metric }: MetricCardProps) {
  return (
    <article className="metric-card">
      <span className="metric-card-label">
        {metric.label}
      </span>

      <div className="metric-card-value">
        {metric.value.toLocaleString("en-US", {
          maximumFractionDigits: 2,
        })}
        <span>{metric.unit}</span>
      </div>

      <p className="metric-card-description">
        {metric.description}
      </p>

      <div className="metric-card-source">
        {metric.source}
      </div>
    </article>
  );
}
