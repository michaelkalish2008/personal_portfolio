# ChangeSentry

**Catch risky order changes before they turn into write-offs.**

When a customer changes an order after it's been entered (a smaller quantity, a lower price, a different part) the order is much more likely to end up unpaid. ChangeSentry watches every order change, scores its write-off risk, and sends only the risky few to a person with the likely cause and a drafted next step already in hand. Everything else is approved instantly.

This repo is a working demo built on a fictional manufacturer, **Keel & Co.**, with 12 months of synthetic order data (41,250 order lines, $18.6M in orders, $373K written off).

![Value view](docs/screenshots/01-value.png)

## What it shows

| | |
|---|---|
| **Value** | What changed orders cost, where the write-offs sit, and what catching them is worth. |
| **Process flow** | The order process as-is vs. with ChangeSentry. Line weight is volume; edges carry counts, money and time. Double-click any step for detail. |
| **Live orders** | Click an incoming change and watch the agent handle it: risk score with drivers, likely cause, and a drafted alert a person approves. |
| **90-day pilot** | 2,000 Monte Carlo pilots: the chance of halving write-offs, hours saved, and the review-threshold trade-off. |
| **Trust & privacy** | The process step by step: what each model sees, what it never sees, how personal details are kept out, and how reliability is monitored. |
| **AI assets** | The three models, their prompts, feature influence, and eval results. |

## How it works

```
order change ─▶ enrich ─▶ risk score ─┬─ low (95%) ──────────────▶ auto-approve
                                      ├─ medium ─▶ Jev: why? ─▶ draft: confirm with customer
                                      └─ high ───▶ Jev: why? ─▶ draft: hold + escalate to Finance
                                                                  │
                                         a person approves / edits / holds ─▶ outcome ─▶ retrain
```

Three models, each with one job:

1. **Risk ML model.** Logistic regression on structured order fields: order size, the customer's history, what changed and how close to shipping. No credit data, no text. AUC 0.88 on held-out orders; it sends 6% of orders to a person, and those hold 62% of written-off value.
2. **Jev** ([TypeSafe](https://typesafe.ai) structured-decision model). Reads the customer's emails and answers two typed questions: what caused the change (one of four causes), and whether payment is at risk (yes/no). It never sees the risk score, so the two signals stay independent.
3. **Drafting model** (OpenAI or Claude). Writes a short Slack-style alert. The app decides who gets it, what they must do and by when; the model only words it.

**Privacy.** Names, email addresses and phone numbers are swapped for placeholders before any model or trace sees them, and filled back in locally just before a person reads the alert.

**Orchestration and evals.** The agent is a LangGraph state graph with conditional edges. Every run is traced in LangSmith, with the risk score and Jev's answer attached as feedback and the reviewer's Approve / Edit / Hold logged on the trace. Three eval suites cover cause accuracy, routing, and draft quality (graded by a second model).

![Live order](docs/screenshots/04-live-order.png)

## Run it

Needs Python 3.10+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/michaelkalish2008/personal_portfolio
cd personal_portfolio/personal_portfolio/changesentry
uv sync
cp .env.example .env        # optional: add API keys (see below)
uv run python app.py        # http://127.0.0.1:5000
```

It runs with no keys at all: Jev falls back to a keyword stand-in, drafts use a fixed template, and tracing is off. The sidebar shows which mode each part is in. Add keys to `.env` to go live:

| Key | Turns on |
|---|---|
| `JEV_API_KEY` | Live Jev (TypeSafe System One) |
| `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` | AI-drafted alerts and the draft grader |
| `LANGSMITH_API_KEY` | Traces, feedback and eval experiments in LangSmith |

Evals: `uv run python -m evals.run_evals --offline` (local summary) or without `--offline` to run the LangSmith experiments. The **Run evals now** button on the AI assets page does the same from the app.

## Project layout

```
app.py                  Flask app and API
changesentry/
  data.py               synthetic order data for Keel & Co.
  model.py              risk model, per-order drivers, feature influence
  graph.py              LangGraph agent
  jev.py                Jev adapter (live, with offline stand-in)
  drafter.py            alert drafting (OpenAI / Claude / template)
  pii.py                placeholder swap and fill-back
  pilot.py              90-day pilot Monte Carlo
  tracing.py            LangSmith links, feedback, CSV log
  presets.py            demo orders and customer emails
evals/                  datasets and LangSmith eval runner
templates/index.html    the UI (single page, no build step)
```

## Notes

- All data, companies, people and email addresses are invented. Email domains use the reserved `.example` TLD.
- The pilot numbers are simulations on synthetic data, meant to show the method, not to predict a real result.

## License

MIT
