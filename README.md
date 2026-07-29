# 🧪 TrustTest — Rigorous Experimentation & Decision Intelligence Platform

> Behavioral rigor for A/B testing: catches the mistakes that make "winning" experiments fail to replicate.

[![Status](https://img.shields.io/badge/status-active-2E6F6E)](https://github.com)
[![Python](https://img.shields.io/badge/python-3.10+-blue)](https://python.org)
[![Next.js](https://img.shields.io/badge/next.js-14-black)](https://nextjs.org)

**[Live Demo](#)** · **[Video Walkthrough](#)** · Built by Sakshi Pareek

---

## The Problem

Companies run hundreds of A/B tests a year, but industry research shows **the majority of "winning" tests fail to replicate**. The usual causes are well known but rarely fixed:

- Teams **peek at results daily** and stop as soon as p < 0.05 appears — inflating false-positive rates from an assumed 5% to **25–30%+**
- **Sample Ratio Mismatch (SRM)** — a broken 50/50 traffic split — silently invalidates entire experiments, and most teams never check for it
- Multiple metrics get tested at once with no correction, guaranteeing something looks "significant" by chance
- Tests are stopped too early (underpowered) because no one calculates required sample size upfront
- A "winning" effect that looks strong in aggregate can be driven by a single subgroup (Simpson's Paradox), or can be a fading novelty effect rather than a real, lasting one

A single wrongly-shipped feature based on a false positive can cost real money — engineering time, a worse experience shipped at scale, and lost trust in the data team's calls.

**TrustTest is a statistical rigor layer that catches all of the above before a ship/no-ship decision is made** — not just flagging the problems, but solving them with the right statistical machinery.

---

## What It Does

TrustTest takes raw experiment data (control/treatment assignment + outcome events) and returns a trustworthy, explainable ship / don't-ship / inconclusive recommendation, backed by:

| Module | What it catches / solves |
|---|---|
| **SRM Health Check** | Broken randomization (chi-square goodness-of-fit test) |
| **Frequentist Summary** | Significance, confidence intervals, effect size — not p-values alone |
| **Sequential Peeking (always-valid p-values)** | Lets teams check results anytime without inflating false positives |
| **Bayesian Cross-Check** | Posterior probability of superiority + expected loss, cross-validating the frequentist call |
| **CUPED Variance Reduction** | Uses pre-experiment data to shrink noise, detecting real effects with less traffic |
| **Multiple Testing Correction (FDR)** | Prevents false "wins" when several guardrail metrics are checked at once |
| **Segment Analysis** | Flags when an effect is driven by one subgroup only (Simpson's Paradox) |
| **Novelty Effect Check** | Tracks whether an effect is stable, growing, or fading over the test duration |
| **Power Analysis / Sample Size Calculator** | Confirms a test was adequately powered before trusting its result |
| **Meta-Validation (Monte Carlo)** | Proves the engine's own false-positive rate and statistical power match theory, via thousands of simulated synthetic experiments |

The last one is the differentiator: TrustTest doesn't just apply statistics — it **proves its own statistical guarantees hold**, the way you'd test any other critical system.

---

## Screenshots

*(add screenshots here — Verdict card, Meta-Validation panel, CUPED tab)*

---

## Architecture

```
                     RAW EXPERIMENT DATA
              (control/treatment assignment,
               conversion events, revenue, timestamps)
                            │
                            ▼
        ┌───────────────────────────────────────┐
        │   SQL: EXTRACTION + HEALTH CHECKS      │
        │  SRM check · guardrail checks ·        │
        │  daily trend scan                       │
        └───────────────────────────────────────┘
                            │
                            ▼
        ┌───────────────────────────────────────┐
        │   PYTHON: STATISTICAL ENGINE            │
        │  Fixed-horizon test · sequential test ·│
        │  CUPED · FDR correction · Bayesian ·    │
        │  segment scan · novelty check ·         │
        │  Monte Carlo meta-validation             │
        └───────────────────────────────────────┘
                            │
             ┌──────────────┴──────────────┐
             ▼                             ▼
   ┌───────────────────┐        ┌────────────────────────┐
   │  Power BI dashboard │        │   Streamlit / web app    │
   │  (stakeholder view) │        │  (paste-your-own-data      │
   │                      │        │   interactive analyzer)  │
   └───────────────────┘        └────────────────────────┘
```

---

## Tech Stack

**Frontend:** Next.js 14 (App Router), TypeScript, Tailwind CSS, shadcn/ui, recharts
**Backend / Analytics engine:** Python 3.10+, `scipy.stats`, `statsmodels`, `numpy`, `pandas`
**Database:** SQLite / PostgreSQL
**Dashboard:** Power BI
**Deployment:** Vercel (frontend) + Render (backend/API)

---

## Dataset

- **Primary (real data):** [Cookie Cats Mobile Game A/B Test](https://www.kaggle.com/datasets/yufengsui/mobile-games-ab-testing) — a real experiment testing gate placement (level 30 vs. 40) and its effect on player retention.
- **Synthetic generator:** a configurable simulator (baseline rate, true effect size, sample size, duration) that produces experiment data with a *known ground truth* — used both to demonstrate the tool on arbitrary inputs and to power the Monte Carlo meta-validation, where the true answer must be known to check if the engine's error rates are correct.

---

## Key Statistical Result — Meta-Validation

To confirm the engine itself is sound (not just applied), it was tested against 1,000+ simulated experiments:

- **False-positive rate under no true effect (A/A test):** observed ≈ nominal 5% significance level
- **Statistical power under a known true effect (A/B test):** observed power closely matched theoretical power

This validates that a p-value of 0.05 in this system corresponds to an actual ~5% false-discovery risk — not an assumption, a measured guarantee.

---

## Running Locally

### Prerequisites
- Python 3.10+
- Node.js 18+

### Backend
```bash
cd backend
pip install -r requirements.txt
python -m uvicorn app.main:app --reload --port 8000
```

### Frontend
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:3000`.

---

## Project Structure
```
trusttest/
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── stats/            # significance tests, power analysis, CUPED, FDR
│   │   ├── bayesian/         # beta-binomial cross-check
│   │   ├── sequential/       # always-valid p-value implementation
│   │   └── simulation/       # synthetic data + Monte Carlo meta-validation
│   └── requirements.txt
├── frontend/
│   ├── app/
│   ├── components/
│   └── ...
├── sql/
│   └── experiment_extraction.sql
├── notebooks/
│   ├── core_stats.ipynb
│   ├── advanced_rigor.ipynb
│   └── meta_validation.ipynb
└── README.md
```

---

## How This Generalizes Beyond One Dataset

The same engine works for any experiment with a control/treatment split and an outcome metric — e.g., pricing tests, checkout-flow changes, marketing campaign tests, or feature rollouts in e-commerce and fintech products. Swapping in a different dataset (real or synthetic) exercises the full pipeline unchanged.

---

## Known Trade-offs

Being upfront about scope rather than overstating it:
- **Network effects / interference** (e.g., marketplace experiments where treatment users affect control users) aren't modeled — would need cluster-randomization or synthetic control methods.
- The synthetic generator assumes independent observations; real production data sometimes has correlated user behavior needing more advanced variance modeling.
- Currently accepts data via CSV/DB import rather than live production connectors — a natural next step for a production deployment.

---

## Roadmap
- [ ] Live production data connectors
- [ ] Cluster-randomization support for marketplace/network-effect experiments
- [ ] Automated Slack/email digest of experiment health checks

---

## License
MIT

## Author
[Your Name] — [LinkedIn](#) · [Portfolio](#)
