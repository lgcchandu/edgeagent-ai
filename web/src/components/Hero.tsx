import { ArrowRight, FileText, Cpu } from "lucide-react";
import "./Hero.css";

export default function Hero() {
  return (
    <section id="overview" className="hero">
      <div className="hero-glow" aria-hidden="true" />

      <div className="hero-content">
        <div className="hero-eyebrow">
          <Cpu size={16} aria-hidden="true" />
          <span>Independent AI Research</span>
          <span className="hero-dot" />
          <span>December 2026</span>
        </div>

        <h1 className="hero-title">
          Resource-Efficient
          <br />
          <span>LLM Coding Agents</span>
        </h1>

        <p className="hero-tagline">
          Smaller models. Smarter orchestration.
        </p>

        <p className="hero-description">
          An empirical investigation of accuracy,
          computational efficiency, and robustness in
          resource-constrained LLM coding agents through
          bounded orchestration, quantization, and
          execution-based evaluation.
        </p>

        <div className="hero-actions">
          <a href="#benchmarks" className="hero-primary">
            Explore Benchmarks
            <ArrowRight size={18} aria-hidden="true" />
          </a>

          <a
            href="/research/EdgeAgent_AI_Research_Paper_v1.1.pdf"
            target="_blank"
            rel="noopener noreferrer"
            className="hero-secondary"
          >
            <FileText size={18} aria-hidden="true" />
            Read Research Paper
          </a>
        </div>

        <div className="hero-technologies">
          <span>Qwen2.5-Coder 0.5B</span>
          <span>CPU Inference</span>
          <span>GGUF Quantization</span>
          <span>Docker Evaluation</span>
        </div>

        <p className="hero-author">
          Lohit Chandu Golli | Independent Research |
          Manuscript v1.1
        </p>
      </div>
    </section>
  );
}
