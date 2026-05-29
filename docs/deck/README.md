# ChargeMind — Pitch deck

Two equivalent renders of the same 20-slide story.

## Marp version (`slides.md`)

```bash
# install once
npm i -g @marp-team/marp-cli

# preview
marp --preview slides.md

# export
marp slides.md -o chargemind.pdf
marp slides.md -o chargemind.pptx --pptx
marp slides.md -o chargemind.html
```

Each slide carries Markdown HTML comments (`<!-- Speaker notes -->`) which
Marp exports to the speaker-notes pane of `.pptx` and `.html`.

## Reveal.js version (`reveal.html`)

Open `reveal.html` directly in a browser. It pulls Reveal.js from a CDN
and uses KaTeX for math.

```bash
python -m http.server -d docs/deck 8000
# open http://localhost:8000/reveal.html
```

## Slide map

| # | Title | Key message |
| - | ----- | ----------- |
| 1 | Title | Vision |
| 2 | Problem | Pain |
| 3 | Stakeholders | Context |
| 4 | Market | Urgency |
| 5 | Research gap | Whitespace |
| 6 | Data | Foundation |
| 7 | EDA | Hidden patterns |
| 8 | Architecture | The product |
| 9 | Agents | Modularity |
| 10 | Forecasting | SOTA |
| 11 | RL framework | Innovation |
| 12 | Optimisation math | Rigor |
| 13 | Results | Performance |
| 14 | Business | Money |
| 15 | Sustainability | ESG |
| 16 | Tech stack | Engineering |
| 17 | Deployment | Execution |
| 18 | Innovation & IP | Defensibility |
| 19 | Future scope | Vision++ |
| 20 | Thank you | Close |
