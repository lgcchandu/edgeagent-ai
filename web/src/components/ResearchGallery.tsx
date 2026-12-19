
import { useState } from "react";
import {
  figureCategories,
  researchFigures,
} from "../data/researchFigures";
import type { FigureCategory } from "../data/researchFigures";
import "./ResearchGallery.css";

export default function ResearchGallery() {
  const [activeCategory, setActiveCategory] = useState<
    "All" | FigureCategory
  >("All");

  const filteredFigures =
    activeCategory === "All"
      ? researchFigures
      : researchFigures.filter(
          (figure) => figure.category === activeCategory,
        );

  const baseUrl = import.meta.env.BASE_URL;

  return (
    <section
      id="research-gallery"
      className="research-gallery-section"
      aria-labelledby="research-gallery-title"
    >
      <div className="gallery-section-header">
        <span className="gallery-eyebrow">
          EXPERIMENTAL VISUALIZATIONS
        </span>

        <h2 id="research-gallery-title">
          Research Figures
        </h2>

        <p>
          Explore the experimental results, architecture
          comparisons, quantization measurements, and
          evaluation diagnostics from EdgeAgent AI.
        </p>
      </div>

      <div
        className="gallery-filters"
        role="group"
        aria-label="Filter research figures"
      >
        {figureCategories.map((category) => (
          <button
            key={category}
            type="button"
            className={`gallery-filter ${
              activeCategory === category ? "active" : ""
            }`}
            aria-pressed={activeCategory === category}
            onClick={() => setActiveCategory(category)}
          >
            {category}
          </button>
        ))}
      </div>

      <div
        className="gallery-result-count"
        aria-live="polite"
      >
        Showing {filteredFigures.length} of{" "}
        {researchFigures.length} research figures
      </div>

      <div className="research-gallery-grid">
        {filteredFigures.map((figure) => {
          const imageUrl =
            `${baseUrl}research/figures/${figure.filename}`;

          return (
            <article
              key={figure.id}
              className="research-figure-card"
            >
              <a
                className="research-figure-preview"
                href={imageUrl}
                target="_blank"
                rel="noopener noreferrer"
                aria-label={`View full-resolution ${figure.title}`}
              >
                <img
                  src={imageUrl}
                  alt={figure.alt}
                  loading="lazy"
                  decoding="async"
                />
              </a>

              <div className="research-figure-content">
                <div className="research-figure-meta">
                  <span>FIGURE {figure.id}</span>

                  <span className="figure-category">
                    {figure.category}
                  </span>
                </div>

                <h3>{figure.title}</h3>

                <p>{figure.description}</p>

                <a
                  className="research-figure-link"
                  href={imageUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                >
                  View Full Resolution ↗
                </a>
              </div>
            </article>
          );
        })}
      </div>

      <div className="gallery-research-note">
        <h3>Experimental Context</h3>

        <p>
          These figures represent recorded research
          experiments and exploratory evaluations.
          Results are limited to the tested model,
          workloads, hardware configuration, and
          experimental methodology. They do not
          establish production-scale performance
          guarantees or general model equivalence.
        </p>
      </div>
    </section>
  );
}
