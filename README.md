# LightRAG Multi-PDF Q&A + Knowledge Graph Explorer

A Streamlit application that lets you upload multiple PDFs, index them using
[LightRAG](https://github.com/HKUDS/LightRAG) (a graph-enhanced RAG framework),
and ask questions across all documents. Includes an interactive knowledge graph
explorer for visualizing extracted entities and relationships.

## Features

- **Multi-PDF upload** — upload and query across multiple PDFs simultaneously
- **LightRAG indexing** — builds a knowledge graph from your documents for
  enhanced retrieval (hybrid, local, global, mix, naive modes)
- **Source attribution** — shows which document and page each answer draws from
- **Interactive knowledge graph** — search, explore, and click through entities
  and relationships extracted from your documents
- **Flexible models** — use any OpenAI-compatible chat model; optionally use a
  different model for querying vs. indexing
- **Optional reranking** — plug in Cohere, Jina, or Aliyun rerankers

## Quick Start

### Run locally

1. Clone this repository:
   ```bash
   git clone https://github.com/YOUR_USERNAME/merlin-lightrag.git
   cd merlin-lightrag
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the app:
   ```bash
   streamlit run app.py
   ```
4. Enter your OpenAI API key in the sidebar

Alternatively, create a `.env` file from the template:
```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
```

### Deploy on Streamlit Community Cloud

1. Fork or push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo and select `app.py` as the entry point
4. Deploy — users enter their own OpenAI API key in the sidebar

No secrets configuration is needed on the Streamlit Cloud side since each user
provides their own API key.

> **Note:** On Streamlit Community Cloud the filesystem is ephemeral — indexes
> are lost when the app restarts after inactivity. This is fine for demos; for
> persistent storage, consider running self-hosted.

## How It Works

1. Upload one or more native-text PDFs
2. Click **Extract / Index ALL PDFs** to build the LightRAG index and knowledge graph
3. Switch to the **Chat** tab and ask questions across all your documents
4. Switch to the **Graph Explorer** tab to visually explore the knowledge graph

## Project Structure

```
app.py                          # Main Streamlit application
vis_click_component/            # Custom Streamlit component for interactive graph
  __init__.py                   # Component declaration
  frontend/
    index.html                  # Component HTML shell
    bundle.js                   # Built JS bundle
    bundle.css                  # Built CSS bundle
    src/index.js                # Component source (vis-network + Streamlit bridge)
    package.json                # Frontend build config
requirements.txt                # Python dependencies
.env.example                    # Environment variable template
.streamlit/config.toml          # Streamlit theme and server config
```

## Requirements

- Python 3.10+
- An OpenAI API key (or compatible endpoint)

## License

MIT
