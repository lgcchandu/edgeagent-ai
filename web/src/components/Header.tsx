import { useState } from "react";
import { Cpu, ExternalLink, Menu, X } from "lucide-react";
import "./Header.css";

const navigation = [
  { label: "Overview", href: "#overview" },
  { label: "Benchmarks", href: "#benchmarks" },
  { label: "Architecture", href: "#architecture" },
  { label: "Research", href: "#research" },
];

export default function Header() {
  const [menuOpen, setMenuOpen] = useState(false);

  return (
    <header className="site-header">
      <div className="container header-inner">
        <a
          href="#overview"
          className="brand"
          aria-label="EdgeAgent AI home"
          onClick={() => setMenuOpen(false)}
        >
          <div className="brand-icon">
            <Cpu size={25} aria-hidden="true" />
          </div>

          <div className="brand-text">
            <span className="brand-name">EdgeAgent AI</span>
            <span className="brand-subtitle">
              Independent AI Research
            </span>
          </div>
        </a>

        <nav
          id="main-navigation"
          className={`header-nav ${menuOpen ? "is-open" : ""}`}
          aria-label="Main navigation"
        >
          {navigation.map((item) => (
            <a
              key={item.href}
              href={item.href}
              onClick={() => setMenuOpen(false)}
            >
              {item.label}
            </a>
          ))}
        </nav>

        <div className="header-actions">
          <a
            className="github-link"
            href="https://github.com/lgcchandu/edgeagent-ai"
            target="_blank"
            rel="noopener noreferrer"
          >
            <ExternalLink size={18} aria-hidden="true" />
            <span>GitHub</span>
          </a>

          <button
            type="button"
            className="mobile-menu-button"
            aria-label={menuOpen ? "Close menu" : "Open menu"}
            aria-expanded={menuOpen}
            aria-controls="main-navigation"
            onClick={() => setMenuOpen(!menuOpen)}
          >
            {menuOpen ? <X size={24} /> : <Menu size={24} />}
          </button>
        </div>
      </div>
    </header>
  );
}
