import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Cell,
} from "recharts";

import { quantizationResults } from "../data/research";
import type { QuantizationResult } from "../types/research";
import "./BenchmarkChart.css";

type BenchmarkMetric = Exclude<
  keyof QuantizationResult,
  "format"
>;

interface BenchmarkChartProps {
  title: string;
  description: string;
  dataKey: BenchmarkMetric;
  unit: string;
  higherIsBetter?: boolean;
}

const COLORS = ["#64748b", "#60a5fa", "#818cf8"];

export default function BenchmarkChart({
  title,
  description,
  dataKey,
  unit,
  higherIsBetter = false,
}: BenchmarkChartProps) {
  return (
    <article className="benchmark-chart-card">
      <div className="benchmark-chart-header">
        <h3>{title}</h3>
        <p>{description}</p>

        <span className="benchmark-direction">
          {higherIsBetter
            ? "Higher is better"
            : "Lower is better"}
        </span>
      </div>

      <div
        className="benchmark-chart-container"
        role="img"
        aria-label={`${title}: comparison of F16, Q8_0 and Q4_K_M`}
      >
        <ResponsiveContainer width="100%" height={260}>
          <BarChart
            data={quantizationResults}
            margin={{
              top: 15,
              right: 10,
              left: 0,
              bottom: 5,
            }}
          >
            <CartesianGrid
              strokeDasharray="3 3"
              stroke="#263244"
              vertical={false}
            />

            <XAxis
              dataKey="format"
              stroke="#94a3b8"
              tickLine={false}
              axisLine={false}
            />

            <YAxis
              stroke="#94a3b8"
              tickLine={false}
              axisLine={false}
              domain={[0, "auto"]}
              width={60}
            />

            <Tooltip
              cursor={{
                fill: "rgba(148, 163, 184, 0.08)",
              }}
              contentStyle={{
                backgroundColor: "#111827",
                border: "1px solid #334155",
                borderRadius: "10px",
              }}
              labelStyle={{ color: "#f8fafc" }}
              itemStyle={{ color: "#93c5fd" }}
            />

            <Bar
              dataKey={dataKey}
              name={`${title} (${unit})`}
              radius={[6, 6, 0, 0]}
              maxBarSize={64}
            >
              {quantizationResults.map((entry, index) => (
                <Cell
                  key={entry.format}
                  fill={COLORS[index % COLORS.length]}
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      <div className="benchmark-chart-footer">
        <span>Unit: {unit}</span>
        <span>Recorded CPU experiments</span>
      </div>
    </article>
  );
}