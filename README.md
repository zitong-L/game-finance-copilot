# Game Finance Copilot

**AI-powered Financial BP Copilot for Game Operations**

A Streamlit-based financial analytics dashboard that simulates a game company's Financial Business Partner (财务BP) workflow. Automates core operating KPI computation, anomaly detection, revenue driver decomposition, scenario modeling, and AI-assisted management reporting.

---

## Features

### Financial Analytics
- **Key Metrics Dashboard** — Revenue, DAU, ARPU, Marketing ROI, Gross Margin, Revenue MoM
- **Trend Charts** — Revenue, ARPU, ARPPU, ROI, Pay Rate trends by game / region
- **Cost Structure Analysis** — Pie/sunburst charts, monthly stacked bar breakdown
- **Anomaly Detection** — Auto-flags: revenue MoM drop >15%, ROI <2.0, pay rate <4%, margin <30%

### AI Copilot
- **Revenue Driver Tree** — Revenue = DAU × Pay Rate × ARPPU waterfall decomposition
- **What Changed?** — One-click latest month diagnosis with CFO commentary
- **Root Cause Analysis** — Per-segment decline attribution (traffic / conversion / monetization)
- **Scenario Analysis** — Adjust DAU, Pay Rate, ARPPU, Marketing Spend sliders; see projected revenue and ROI
- **AI Chat** — Ask questions in natural language; powered by DeepSeek LLM (with offline fallback)
- **Management Brief Generator** — One-click board-ready report: Core Findings, Key Risks, Actions, CFO Summary
- **LLM Prompt Template** — Structured prompt for manual use with ChatGPT / Claude

### Finance BP Report
- **Executive Summary** — period-over-period revenue, margin assessment, ROI efficiency
- **Revenue Performance** — concentration analysis, MoM acceleration/deceleration
- **User & Monetization** — ARPU/ARPPU trends, pay rate analysis by game
- **Cost & Margin** — cost-to-revenue ratio, cost composition, margin by game
- **Marketing ROI** — portfolio and per-game ROI trajectory
- **Risk & Anomaly Assessment** — categorized anomalies with remediation guidance
- **Strategic Recommendations** — 6 conditional recommendation types based on data thresholds

### Data Management
- Upload custom CSV / Excel files or use built-in sample data
- Dynamic filtering by game, region, and date range
- CSV download for filtered data

---

## Business Logic

### Core Formula
```
Revenue = DAU × Pay Rate × ARPPU
```

### Key Metrics
| Metric | Formula |
|---|---|
| ARPU | Revenue / DAU |
| ARPPU | Revenue / Paying Users |
| Pay Rate | Paying Users / DAU |
| Gross Margin | (Revenue - Total Cost) / Revenue |
| Marketing ROI | (Revenue - Marketing Cost) / Marketing Cost |
| Revenue MoM | (Current Month Revenue / Previous Month Revenue) - 1 |

### Revenue Driver Decomposition (Sequential Attribution)
```
DAU Effect     = ΔDAU × PayRate_prev × ARPPU_prev
Pay Rate Effect = DAU_curr × ΔPayRate × ARPPU_prev
ARPPU Effect    = DAU_curr × PayRate_curr × ΔARPPU
```
Effects sum exactly to ΔRevenue.

### Anomaly Thresholds
| Signal | Threshold | Rationale |
|---|---|---|
| Revenue MoM Drop | >15% | Campaign fatigue, competitive pressure |
| Marketing ROI | <2.0 | UA efficiency below break-even |
| Pay Rate | <4% | Conversion funnel bottleneck |
| Gross Margin | <30% | Cost structure stress |

---

## Tech Stack

| Layer | Technology |
|---|---|
| UI Framework | Streamlit |
| Data Processing | Pandas, NumPy |
| Visualization | Plotly (Express + Graph Objects) |
| LLM Integration | OpenAI SDK (DeepSeek API, OpenAI-compatible) |
| Environment | python-dotenv |

---

## Project Structure

```
Game Finance Copilot/
├── app.py                          # Main Streamlit application
├── modules/
│   └── llm_client.py               # DeepSeek LLM integration
├── data/
│   └── sample_game_finance.csv     # Sample dataset (108 rows)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the app
```bash
streamlit run app.py
```

The app opens at `http://localhost:8501` and loads sample data automatically.

### 3. (Optional) Enable AI features
```bash
# Windows
set DEEPSEEK_API_KEY=sk-your-key-here

# Mac / Linux
export DEEPSEEK_API_KEY=sk-your-key-here

# Or create a .env file in the project root:
# DEEPSEEK_API_KEY=sk-your-key-here
```

Then restart the app. Without the key, AI Chat falls back to a built-in rule engine — the app never crashes.

---

## API Key Setup

1. Sign up at [DeepSeek Platform](https://platform.deepseek.com/)
2. Create an API key
3. Set the environment variable `DEEPSEEK_API_KEY`
4. The sidebar shows "LLM Connected" when ready

The app uses the OpenAI-compatible endpoint:
- **Base URL**: `https://api.deepseek.com`
- **Model**: `deepseek-chat`

---

## Interview Talking Points

### For a Finance / FP&A Internship Interview

1. **Business Understanding**: "I built a tool that simulates a game company's Financial BP workflow. It demonstrates my understanding of gaming unit economics — Revenue = DAU × Pay Rate × ARPPU — the fundamental decomposition every game finance professional uses."

2. **Technical Skills**: "The app is built with Python (Streamlit + Pandas + Plotly) and integrates a real LLM API (DeepSeek). I handle data validation, KPI computation, anomaly detection, and automated report generation — all standard FP&A automation patterns."

3. **Analytical Thinking**: "Revenue driver decomposition uses sequential attribution — each driver's contribution sums exactly to the total delta. This is the same methodology finance teams use for variance analysis. I also built scenario modeling so leadership can adjust operating levers and see projected outcomes."

4. **Communication Skills**: "The financial analysis tab writes a board-ready report with executive summary, risk assessment, and strategic recommendations — not just charts. The AI Chat generates CFO-toned responses structured as Findings / Risks / Actions."

5. **Product Thinking**: "I designed the app to work offline without an API key and to gracefully handle missing data, upload validation errors, and edge cases. Nothing crashes — a product mindset essential for internal tools."

6. **Self-Direction**: "I built this independently, end-to-end: data modeling, business logic, UI/UX, LLM integration, documentation. It demonstrates full-stack analytical capability from raw data to executive presentation."

---

## License

This project is a personal portfolio demo. Sample data is synthetic.
