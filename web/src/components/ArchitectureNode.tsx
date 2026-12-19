
import "./ArchitectureNode.css";

export type ArchitectureNodeVariant =
  | "input"
  | "agent"
  | "control"
  | "execution"
  | "output";

interface ArchitectureNodeProps {
  title: string;
  description: string;
  variant?: ArchitectureNodeVariant;
  label?: string;
  optional?: boolean;
}

export default function ArchitectureNode({
  title,
  description,
  variant = "agent",
  label,
  optional = false,
}: ArchitectureNodeProps) {
  return (
    <div
      className={`architecture-node architecture-node--${variant}`}
    >
      <div className="architecture-node-header">
        {label && (
          <span className="architecture-node-label">
            {label}
          </span>
        )}

        {optional && (
          <span className="architecture-node-optional">
            Optional
          </span>
        )}
      </div>

      <h4 className="architecture-node-title">
        {title}
      </h4>

      <p className="architecture-node-description">
        {description}
      </p>
    </div>
  );
}
