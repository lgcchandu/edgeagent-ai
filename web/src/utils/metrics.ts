export function calculateReduction(
  baseline: number,
  measured: number,
): number {
  if (
    !Number.isFinite(baseline) ||
    !Number.isFinite(measured) ||
    baseline <= 0 ||
    measured < 0
  ) {
    throw new Error("Invalid benchmark values.");
  }

  return ((baseline - measured) / baseline) * 100;
}

export function formatPercentage(value: number): string {
  return `${value.toFixed(2)}%`;
}

export function formatNumber(
  value: number,
  decimals = 2,
): string {
  return value.toLocaleString("en-US", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
}
