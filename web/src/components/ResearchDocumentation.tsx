
import { researchMetadata } from "../data/research";
import "./ResearchDocumentation.css";

const researchBase = `${import.meta.env.BASE_URL}research/`;

const researchHighlights = [
  {
    label: "Research Focus",
    title: "Resource-Efficient Coding Agents",
    description:
      "Investigating the accuracy, computational efficiency, and robustness of LLM-based coding agents under resource-constrained conditions.",
  },
  {
    label: "Experimental Methodology",
    title: "Controlled Evaluation",
    description:
      "Architecture ablations, executable coding benchmarks, model quantization, and recorded CPU inference measurements.",
  },
  {
    label: "Model Environment",
    title: "CPU-Based Inference",
    description:
      "Qwen2.5-Coder-0.5B-Instruct evaluated using F16, Q8_0, and Q4_K_M GGUF model formats.",
  },
  {
    label: "Research Engineering",
    title: "Reproducible Experiments",
    description:
      "Documented experimental configurations, automated tests, evaluation procedures, and research artifacts.",
  },
];

export default function ResearchDocumentation() {
  return (
    <section
      id="research"
      className="research-documentation"
      aria-labelledby="research-title"
    >
      <div className="research-section-header">
        <span className="research-eyebrow">
          INDEPENDENT AI RESEARCH
        </span>

        <h2 id="research-title">
          Research Documentation
        </h2>

        <p>
          Experimental methodology, technical findings,
          reproducibility resources, and research limitations.
        </p>
      </div>

      <div className="research-highlight-grid">
        {researchHighlights.map((item) => (
          <article
            key={item.label}
            className="research-highlight-card"
          >
            <span className="research-card-label">
              {item.label}
            </span>

            <h3>{item.title}</h3>

            <p>{item.description}</p>
          </article>
        ))}
      </div>

      <div className="research-resource-grid">
        <article className="research-resource-card">
          <span className="research-resource-badge">
            RESEARCH MANUSCRIPT
          </span>

          <h3>EdgeAgent AI — Research Paper</h3>

          <p>
            Technical manuscript documenting the research
            framework, experimental methodology, evaluation
            results, and limitations.
          </p>

          <span className="research-resource-meta">
            PDF · Version {researchMetadata.version}
          </span>

          <a
            className="research-primary-link"
            href={`${researchBase}EdgeAgent_AI_Research_Paper_v1.1.pdf`}
            target="_blank"
            rel="noopener noreferrer"
          >
            Read Research Paper ↗
          </a>
        </article>

        <article className="research-resource-card">
          <span className="research-resource-badge">
            REPRODUCIBILITY
          </span>

          <h3>Experimental Reproducibility Guide</h3>

          <p>
            Documentation covering experimental procedures,
            configurations, evaluation workflows, and
            research artifact verification.
          </p>

          <span className="research-resource-meta">
            Markdown · Research documentation
          </span>

          <a
            className="research-secondary-link"
            href={`${researchBase}REPRODUCIBILITY.md`}
            download
          >
            Download Reproducibility Guide ↓
          </a>
        </article>

        <article className="research-resource-card">
          <span className="research-resource-badge">
            SOURCE CODE
          </span>

          <h3>GitHub Repository</h3>

          <p>
            Explore the implementation, agent orchestration,
            inference components, evaluation pipelines,
            automated tests, and research artifacts.
          </p>

          <span className="research-resource-meta">
            Python · Research framework
          </span>

          <a
            className="research-secondary-link"
            href={researchMetadata.repositoryUrl}
            target="_blank"
            rel="noopener noreferrer"
          >
            Explore Repository ↗
          </a>
        </article>
      </div>

      <div className="research-limitations">
        <span className="research-card-label">
          SCIENTIFIC TRANSPARENCY
        </span>

        <h3>Research Scope and Limitations</h3>

        <ul>
          {researchMetadata.limitations.map((limitation) => (
            <li key={limitation}>{limitation}</li>
          ))}
        </ul>

        <p className="research-disclaimer">
          This dashboard presents independent research
          artifacts and recorded experimental results.
          It is not a live inference service or a
          production-scale performance guarantee.
        </p>
      </div>
    </section>
  );
}
