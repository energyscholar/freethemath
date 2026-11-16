# freethemath.org — content manifest

Single-page site, deployed from `main` (GitHub Pages, custom domain in `CNAME`). Inventory 2026-11-16.

| File | Role | Notes |
|---|---|---|
| `index.html` | the page (22.5 KB) | title "Free The Math — The Same Mathematics Warns of Market Crashes, Blackouts, and Heart Failure"; sections: hero, "The same signal, six times" (six cards), "Six fields, one pattern, little contact" (timeline), "What this cost", "The open question", "The bottom line", "Go deeper", "The paper", "Common questions", "Contact", notes |
| `og.png` | social preview | |
| `img/f0-hero.svg` | hero: potential well flattening + time series with rising variance/AC1 | has a plain-language `alt` |
| `img/f1-physics.svg` … `img/f6-traffic.svg` | one figure per field card (physics 1944, heart rate 1994, finance 1994, machine learning 2001, power grids 2004, traffic 1935/2004) | all have `alt` text |
| `img/f7-timeline.svg` | the six parallel rows 1935–2025 | |
| `img/multicriticality-thumb.png` | critical Ising lattice thumbnail | links to the multicriticality tutorial |
| `figures-src/make_figures.py` | regenerates every SVG in `img/` | |

## Outbound links

- `energyscholar.github.io/web-annex/diamond-node/multi-critical/00-what-is-multicriticality.html` (the one tutorial link)
- arXiv 2601.22389 (the paper, two places)
- ORCID, LinkedIn, mailto

## State

- Static figures only; no interactive element, no quiz, no tooltips.
- Eight numbered references (Onsager 1944 … Sornette 2004), hand-maintained in `index.html`.
- Not yet hosting any tutorial. The planned move of the science tutorials from web-annex to this domain is not started.
