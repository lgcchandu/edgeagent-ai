
import ArchitectureNode from "./ArchitectureNode";
import "./AgentArchitecture.css";

function FlowArrow() {
  return (
    <div className="architecture-arrow" aria-hidden="true">
      ↓
    </div>
  );
}

export default function AgentArchitecture() {
  return (
    <section
      id="architecture"
      className="agent-architecture"
      aria-labelledby="architecture-heading"
    >
      <div className="architecture-section-header">
        <span className="architecture-eyebrow">
          SYSTEM DESIGN
        </span>

        <h2 id="architecture-heading">
          Agent Architecture
        </h2>

        <p>
          Bounded agent orchestration, execution-based
          evaluation, and resource-aware CPU inference.
        </p>
      </div>

      <div className="architecture-grid">
        <article className="architecture-workflow">
          <div className="architecture-workflow-header">
            <span className="architecture-workflow-index">
              01
            </span>
            <h3>Iterative Orchestration</h3>
            <p>
              Controlled code generation and feedback-driven
              refinement.
            </p>
          </div>

          <div className="architecture-flow">
            <ArchitectureNode
              title="Coding Task"
              description="Problem specification and task requirements."
              variant="input"
              label="Input"
            />

            <FlowArrow />

            <ArchitectureNode
              title="Agent Orchestrator"
              description="Coordinates generation, execution, memory, iteration budgets, and termination conditions."
              variant="control"
              label="Control"
            />

            <FlowArrow />

            <ArchitectureNode
              title="Code Generation"
              description="Produces candidate code using the configured language model and available context."
              variant="agent"
              label="Generation"
            />

            <FlowArrow />

            <ArchitectureNode
              title="Execution and Feedback"
              description="Evaluates candidate execution and collects structured feedback for refinement."
              variant="execution"
              label="Evaluation"
            />

            <div className="architecture-feedback">
              <strong>↺ Feedback loop</strong>
              <p>
                Revise the candidate when further iterations
                are permitted by the execution budget.
              </p>
            </div>

            <FlowArrow />

            <ArchitectureNode
              title="Candidate and Trajectory"
              description="Returns candidate code, execution feedback, iteration count, stop reason, and latency."
              variant="output"
              label="Output"
            />
          </div>

          <div className="architecture-source">
            Source: agents/orchestrator.py
          </div>
        </article>

        <article className="architecture-workflow">
          <div className="architecture-workflow-header">
            <span className="architecture-workflow-index">
              02
            </span>
            <h3>Multi-Agent Orchestration</h3>
            <p>
              Specialized agent roles with coordinated
              communication and bounded refinement.
            </p>
          </div>

          <div className="architecture-flow">
            <ArchitectureNode
              title="Coding Task"
              description="Task specification supplied to the multi-agent workflow."
              variant="input"
              label="Input"
            />

            <FlowArrow />

            <ArchitectureNode
              title="Multi-Agent Controller"
              description="Coordinates agent interactions, communication, memory, and resource budgets."
              variant="control"
              label="Control"
            />

            <FlowArrow />

            <div className="architecture-agent-group">
              <ArchitectureNode
                title="Planner"
                description="Supports structured task planning."
                variant="agent"
                label="Agent"
              />

              <ArchitectureNode
                title="Coder"
                description="Generates or revises candidate code."
                variant="agent"
                label="Agent"
              />

              <ArchitectureNode
                title="Reviewer"
                description="Supports candidate review and feedback."
                variant="agent"
                label="Agent"
              />
            </div>

            <FlowArrow />

            <ArchitectureNode
              title="Execution and Evaluation"
              description="Collects execution results and feedback to support candidate assessment."
              variant="execution"
              label="Evaluation"
            />

            <div className="architecture-feedback">
              <strong>↺ Bounded refinement</strong>
              <p>
                Continue refinement subject to configured
                budgets and stopping conditions.
              </p>
            </div>

            <FlowArrow />

            <ArchitectureNode
              title="Best Candidate and Metrics"
              description="Returns the selected candidate, communication records, execution trajectory, and latency."
              variant="output"
              label="Output"
            />
          </div>

          <div className="architecture-source">
            Source: agents/multi_agent.py
          </div>
        </article>
      </div>

      <article className="architecture-workflow architecture-benchmark">
        <div className="architecture-workflow-header">
          <span className="architecture-workflow-index">
            03
          </span>
          <h3>Quantization Benchmark Pipeline</h3>
          <p>
            Independent empirical evaluation of model formats
            under CPU inference conditions.
          </p>
        </div>

        <div className="architecture-benchmark-flow">
          <ArchitectureNode
            title="Model Formats"
            description="Qwen2.5-Coder 0.5B in F16, Q8_0, and Q4_K_M GGUF formats."
            variant="input"
            label="Input"
          />

          <FlowArrow />

          <ArchitectureNode
            title="GGUF Inference Engine"
            description="Runs model generation using the configured CPU inference environment."
            variant="agent"
            label="Inference"
          />

          <FlowArrow />

          <ArchitectureNode
            title="Resource Monitoring"
            description="Records sampled memory and generation performance."
            variant="control"
            label="Measurement"
          />

          <FlowArrow />

          <ArchitectureNode
            title="Benchmark Results"
            description="Model storage, peak sampled memory, median generation latency, and token throughput."
            variant="output"
            label="Results"
          />
        </div>

        <div className="architecture-source">
          Sources: evaluation/benchmark_edge.py,
          edge/gguf_engine.py, edge/resource_monitor.py
        </div>
      </article>

      <div className="architecture-constraints">
        <h3>Execution and Research Boundaries</h3>

        <div className="architecture-constraints-grid">
          <ArchitectureNode
            title="Bounded Execution"
            description="Configured iteration budgets and stopping conditions constrain refinement."
            variant="control"
          />

          <ArchitectureNode
            title="Docker-Based Evaluation"
            description="Container-based execution supports controlled evaluation with configured execution limits."
            variant="execution"
          />

          <ArchitectureNode
            title="Independent Final Scoring"
            description="Orchestration results are distinguished from subsequent final research scoring."
            variant="agent"
          />

          <ArchitectureNode
            title="Experimental Scope"
            description="Reported CPU benchmark results describe the recorded experimental configuration, not production-scale guarantees."
            variant="output"
          />
        </div>
      </div>

      <p className="architecture-disclaimer">
        Conceptual representation of the research framework.
        Agent participation and execution paths depend on the
        selected configuration. This diagram does not represent
        a live inference service or a security certification.
      </p>
    </section>
  );
}
