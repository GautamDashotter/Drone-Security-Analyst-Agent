# Drone Security Analyst Agent

An agentic anomaly-analysis assistant for drone security event logs. The agent lets an operator ask natural-language questions about drone telemetry and event data, retrieves the most relevant events using a hybrid semantic + keyword search pipeline, and uses an LLM to generate grounded answers — with the option to auto-generate a PDF incident report.

## Overview

Security teams monitoring drone footage/telemetry generate large volumes of event logs (detections, anomalies, alerts). Manually sifting through these logs to answer questions like *"What happened today?"* or *"Were there any unauthorized access alerts this week?"* is slow. This project wraps that workflow in a conversational agent: it retrieves the most relevant logged events for a query and asks an LLM to summarize/answer using only that retrieved context (a lightweight RAG pipeline).

## Features

- **Natural-language querying** of drone event/telemetry logs through a simple Streamlit chat interface
- **Hybrid retrieval pipeline**
  - Dense semantic search using `sentence-transformers` (`all-MiniLM-L6-v2`)
  - Sparse TF-IDF + cosine similarity search via `scikit-learn`
  - Results from both are merged and de-duplicated for more robust context retrieval
- **LLM-backed reasoning** — queries Llama 3 (8B) via the Groq API, grounded strictly in the retrieved event context
- **Conversational memory** — recent chat turns are persisted to disk and included in the prompt so the agent can handle follow-up questions
- **Automated PDF report generation** — on request, summarizes flagged events and renders an alert-timeline histogram (via `matplotlib`), bundled into a downloadable PDF (`fpdf`)
- **Exploratory notebook** (`flytbase_assignment.ipynb`) documenting the underlying data pipeline and anomaly-detection approach

## Tech Stack

| Component | Tool |
|---|---|
| UI | Streamlit |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| Keyword search | scikit-learn (TF-IDF, cosine similarity) |
| LLM | Llama 3 8B via Groq API |
| Data handling | pandas, numpy |
| Reporting | matplotlib, fpdf |

## Repository Structure

```
├── chatbot_ui.py                  # Streamlit chatbot app (main entry point)
├── flytbase_assignment.ipynb      # Data pipeline / anomaly detection notebook
├── event_logs (2).csv             # Drone event log dataset
├── telemetry.csv                  # Drone telemetry dataset
├── Data_Pipeline.png              # Pipeline diagram
├── high_level_flowchart.png       # System architecture flowchart
└── Gautam Dashotter_AIAgent.pdf   # Write-up / assignment report
```

## How It Works

1. Event logs and their precomputed embeddings are loaded from `events/event_logs.csv` and `events/event_embeddings.json`.
2. A user query is embedded and compared against event embeddings (cosine similarity) **and** scored against a TF-IDF matrix built from event captions.
3. The top results from both methods are merged and de-duplicated into a single relevant-context set.
4. Recent chat history + retrieved context + the user's query are assembled into a prompt sent to Llama 3 via the Groq API.
5. The response is shown in the chat UI and saved to local chat memory.
6. If the query mentions "report," a PDF summarizing flagged events (with an alert timeline chart) is generated and offered as a download.

## Getting Started

### Prerequisites
- Python 3.9+
- A Groq API key ([console.groq.com](https://console.groq.com))

### Installation

```bash
git clone https://github.com/GautamDashotter/Drone-Security-Analyst-Agent.git
cd Drone-Security-Analyst-Agent
pip install streamlit sentence-transformers scikit-learn pandas numpy matplotlib fpdf requests
```

### Configuration

Set your Groq API key as an environment variable rather than hardcoding it:

```bash
export GROQ_API_KEY="your-key-here"
```

> ⚠️ **Security note:** Earlier versions of this repo hardcoded the Groq API key directly in `chatbot_ui.py`. If you're using this code, make sure the key is pulled from an environment variable (`os.environ["GROQ_API_KEY"]`) instead, and rotate any key that was ever committed to version control.

### Running the app

```bash
streamlit run chatbot_ui.py
```

Then open the local URL Streamlit prints (typically `http://localhost:8501`) and start querying your event logs.

## Data Format

- **`event_logs.csv`** — expected to include at minimum `event_id`, `start_time`, and `caption` columns.
- **`event_embeddings.json`** — a list of objects with an `embedding` field aligned to each row in `event_logs.csv`.
- **`telemetry.csv`** — raw drone telemetry data used in the exploratory notebook.

## Roadmap / Possible Improvements

- Move API key and file paths into a `.env` / config file
- Add automated embedding generation step (currently expects precomputed embeddings)
- Add authentication for the Streamlit app before any production/public deployment
- Expand reporting to support custom date ranges and severity filters

## Acknowledgments

Built as part of the FlytBase AI Agent assignment.

## License

Add a license (e.g., MIT) if you intend for others to reuse this code.
