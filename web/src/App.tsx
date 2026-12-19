
import { lazy, Suspense } from "react";

import Header from "./components/Header";
import Hero from "./components/Hero";
import ResearchMetrics from "./components/ResearchMetrics";
import AgentArchitecture from "./components/AgentArchitecture";
import ResearchDocumentation from "./components/ResearchDocumentation";
import ResearchGallery from "./components/ResearchGallery";
import Footer from "./components/Footer";

import "./App.css";

const QuantizationBenchmarks = lazy(
  () => import("./components/QuantizationBenchmarks")
);

export default function App() {
  return (
    <>
      <Header />

      <main className="container dashboard-main">
        <Hero />
        <ResearchMetrics />

        <Suspense
          fallback={
            <section
              id="benchmarks"
              className="section-loading"
              role="status"
              aria-live="polite"
            >
              <h2>Quantization Benchmarks</h2>
              <p>Loading benchmark visualizations...</p>
            </section>
          }
        >
          <QuantizationBenchmarks />
        </Suspense>

        <AgentArchitecture />
        <ResearchDocumentation />
        <ResearchGallery />
      </main>

      <Footer />
    </>
  );
}
