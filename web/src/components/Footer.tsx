
import "./Footer.css";

const COPYRIGHT_YEAR = new Date().getFullYear();

export default function Footer() {
  const baseUrl = import.meta.env.BASE_URL;
  const repositoryUrl =
    "https://github.com/lgcchandu/edgeagent-ai";

  return (
    <footer className="site-footer">
      <div className="container footer-container">
        <div className="footer-grid">
          <div className="footer-brand">
            <span className="footer-eyebrow">
              INDEPENDENT AI RESEARCH
            </span>

            <h2>EdgeAgent AI</h2>

            <p>
              Exploring resource-efficient LLM coding
              agents, bounded agent orchestration,
              model quantization, and reproducible
              AI evaluation.
            </p>

            <span className="footer-version">
              Research Artifact · Version 1.1
            </span>
          </div>

          <div className="footer-column">
            <h3>Explore</h3>

            <a href="#overview">Overview</a>
            <a href="#benchmarks">Benchmarks</a>
            <a href="#architecture">Architecture</a>
            <a href="#research">Research Documentation</a>
            <a href="#research-gallery">Research Figures</a>
          </div>

          <div className="footer-column">
            <h3>Research Resources</h3>

            <a
              href={repositoryUrl}
              target="_blank"
              rel="noopener noreferrer"
            >
              GitHub Repository ↗
            </a>

            <a
              href={`${baseUrl}research/EdgeAgent_AI_Research_Paper_v1.1.pdf`}
              target="_blank"
              rel="noopener noreferrer"
            >
              Research Manuscript ↗
            </a>

            <a
              href={`${baseUrl}research/REPRODUCIBILITY.md`}
              download
            >
              Reproducibility Guide ↓
            </a>
          </div>

          <div className="footer-column">
            <h3>Research Author</h3>

            <strong>Lohit Chandu Golli</strong>

            <p>
              Software Engineer &amp; PhD Researcher
            </p>

            <p>
              Artificial Intelligence, Agentic Systems,
              and Efficient LLM Inference.
            </p>

            <a
              href="https://github.com/lgcchandu"
              target="_blank"
              rel="noopener noreferrer"
            >
              Author GitHub ↗
            </a>
          </div>
        </div>

        <div className="footer-disclaimer">
          <h3>Research Transparency</h3>

          <p>
            EdgeAgent AI is an independent experimental
            research project. The reported results
            describe recorded experiments under specific
            model, workload, and hardware configurations.
            This dashboard is not a live inference service,
            a peer-reviewed publication, or a guarantee
            of production-scale performance.
          </p>
        </div>

        <div className="footer-bottom">
          <span>
            © {COPYRIGHT_YEAR} Lohit Chandu Golli.
            EdgeAgent AI.
          </span>

          <span>
            Independent Research · Reproducible Evaluation
          </span>
        </div>
      </div>
    </footer>
  );
}
