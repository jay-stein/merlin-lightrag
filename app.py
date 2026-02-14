# app.py — Multi-PDF Q&A with LightRAG + Knowledge Graph Explorer
import os
import io
import re
import json
import time
import shutil
import hashlib
import asyncio
import threading
from collections import Counter, defaultdict
from typing import List, Dict, Any, Optional, Tuple

import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
import pdfplumber

import networkx as nx

from lightrag import LightRAG, QueryParam
from lightrag.llm.openai import openai_embed, openai_complete_if_cache

from vis_click_component import vis_click

# ============================================================
# Async runner (persistent event loop) — avoids Streamlit/asyncio issues
# ============================================================
class AsyncRunner:
    def __init__(self):
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def run(self, coro):
        fut = asyncio.run_coroutine_threadsafe(coro, self.loop)
        return fut.result()


@st.cache_resource
def get_async_runner() -> AsyncRunner:
    return AsyncRunner()


# ============================================================
# Hash + marker helpers
# ============================================================
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_collection_hash(file_items: List[Dict[str, Any]]) -> str:
    """
    Persisted "collection id" based on *content*, not filename.
    Reindex happens when content changes (add/remove/modify a PDF).
    """
    payload = [{"sha256": x["sha256"], "size": x["size"]} for x in file_items]
    payload.sort(key=lambda d: (d["sha256"], d["size"]))
    blob = json.dumps(payload, sort_keys=True).encode("utf-8")
    return sha256_bytes(blob)


def sanitize_doc_label(label: str) -> str:
    # Prevent marker-breaking sequences and keep it readable
    s = (label or "").replace("[[", "(").replace("]]", ")").strip()
    return s[:180] if len(s) > 180 else s


def make_unique_labels(file_items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    If two PDFs share the same filename, disambiguate labels with hash suffix.
    """
    name_counts = Counter([x["name"] for x in file_items])
    out = []
    for x in file_items:
        base = sanitize_doc_label(x["name"])
        if name_counts[x["name"]] > 1:
            base = f"{base} ({x['sha256'][:8]})"
        y = dict(x)
        y["label"] = base
        out.append(y)
    return out


# ============================================================
# PDF extraction + "doc/page" marker helpers
# ============================================================
# We will embed markers like:
#   [[DOC:Lease.pdf]] [[PAGE:12]]
MARKER_RE = re.compile(r"\[\[(?:DOC:([^\]]+)|PAGE:(\d+))\]\]")


def extract_pdf_text_by_page(pdf_bytes: bytes) -> List[Dict[str, Any]]:
    pages = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            # Extract tables separately for structured representation
            tables = page.extract_tables() or []
            table_text = ""
            for table in tables:
                for row in table:
                    cells = [str(c).strip() if c else "" for c in row]
                    table_text += " | ".join(cells) + "\n"
                table_text += "\n"

            # Extract full page text
            body = page.extract_text() or ""

            # Combine: body text + any table content not already captured
            text = body
            if table_text.strip():
                text += "\n\n[Table]\n" + table_text.strip()

            pages.append({"page": i, "text": text})
    return pages


def build_docs_per_page(pages: List[Dict[str, Any]], doc_label: str) -> List[str]:
    docs = []
    for p in pages:
        n = p["page"]
        t = (p["text"] or "").strip()
        if not t:
            continue
        docs.append(f"[[DOC:{doc_label}]]\n[[PAGE:{n}]]\n{t}")
    return docs


def build_single_doc_with_markers(pages: List[Dict[str, Any]], doc_label: str) -> str:
    parts = [f"[[DOC:{doc_label}]]"]
    for p in pages:
        n = p["page"]
        t = (p["text"] or "").strip()
        if not t:
            continue
        parts.append(f"[[PAGE:{n}]]\n{t}\n")
    return "\n".join(parts).strip()


def chunk_pages_with_markers(
    pages: List[Dict[str, Any]],
    doc_label: str,
    chunk_chars: int,
    overlap_chars: int,
) -> List[str]:
    """
    Pre-chunk per PDF. IMPORTANT:
    - We prefix *every chunk* with [[DOC:...]] so doc attribution is never lost.
    - Pages are marked with [[PAGE:n]] within the chunk.
    """
    raw = ""
    for p in pages:
        n = p["page"]
        t = (p["text"] or "").strip()
        if not t:
            continue
        raw += f"\n\n[[PAGE:{n}]]\n{t}\n"

    raw = raw.strip()
    if not raw:
        return []

    chunks: List[str] = []
    i = 0
    stride = max(1, chunk_chars - overlap_chars)

    while i < len(raw):
        piece = raw[i : i + chunk_chars].strip()
        if piece:
            chunks.append(f"[[DOC:{doc_label}]]\n{piece}")
        i += stride

    return chunks


# ============================================================
# Source extraction: count (doc, page) pairs from retrieved context
# ============================================================
def _ctx_to_text(ctx: Any) -> str:
    if ctx is None:
        return ""
    if isinstance(ctx, (list, tuple)):
        return "\n".join(str(x) for x in ctx)
    if isinstance(ctx, dict):
        return json.dumps(ctx, ensure_ascii=False)
    return str(ctx)


def extract_doc_page_mentions(ctx: Any) -> List[Tuple[str, int]]:
    """
    Walk through markers in order:
    - When we see [[DOC:...]], set current_doc.
    - When we see [[PAGE:n]], record (current_doc, n) if doc is known.
    Keep duplicates for frequency.
    """
    text = _ctx_to_text(ctx)
    out: List[Tuple[str, int]] = []
    current_doc: Optional[str] = None

    for m in MARKER_RE.finditer(text):
        doc = m.group(1)
        page = m.group(2)
        if doc is not None:
            current_doc = doc.strip()
        elif page is not None and current_doc:
            out.append((current_doc, int(page)))

    return out


def doc_page_counts_from_context(ctx: Any) -> Dict[Tuple[str, int], int]:
    return dict(Counter(extract_doc_page_mentions(ctx)))


def format_top_sources_inline(pair_counts: Dict[Tuple[str, int], int], top_n: int = 3) -> str:
    if not pair_counts:
        return "(no source markers found)"
    c = Counter(pair_counts)
    top = c.most_common(top_n)
    extra = len(c) - len(top)
    s = ", ".join([f"{doc} p{page} (x{n})" for (doc, page), n in top])
    if extra > 0:
        s += f" (+{extra} more)"
    return s


def group_sources_by_doc(pair_counts: Dict[Tuple[str, int], int]) -> List[Tuple[str, List[Tuple[int, int]]]]:
    """
    Returns:
      [
        ("Lease.pdf", [(12, 5), (13, 2)]),   # (page, count)
        ("Invoice.pdf", [(3, 2)])
      ]
    sorted by total count per doc, then page count desc.
    """
    doc_totals = Counter()
    per_doc_pages: Dict[str, Counter] = defaultdict(Counter)

    for (doc, page), n in pair_counts.items():
        doc_totals[doc] += n
        per_doc_pages[doc][page] += n

    docs_sorted = [d for d, _ in doc_totals.most_common()]
    grouped = []
    for d in docs_sorted:
        pages_sorted = per_doc_pages[d].most_common()  # list of (page, n)
        grouped.append((d, pages_sorted))
    return grouped


# ============================================================
# LLM function builder (OpenAI)
# ============================================================
def make_openai_llm_func(model_name: str):
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")  # optional
    model_name = (model_name or "").strip() or "gpt-4o-mini"

    def _fn(prompt, system_prompt=None, history_messages=[], **kwargs):
        return openai_complete_if_cache(
            model_name,
            prompt,
            system_prompt=system_prompt,
            history_messages=history_messages,
            api_key=api_key,
            base_url=base_url,
            **kwargs,
        )

    return _fn



# ============================================================
# LightRAG adapter
# ============================================================
class LightRAGAdapter:
    def __init__(self, working_dir: str, llm_model_name: str):
        self.working_dir = working_dir
        self.llm_model_name = (llm_model_name or "").strip() or "gpt-4o-mini"
        os.makedirs(self.working_dir, exist_ok=True)

    def _make_rag(self) -> LightRAG:
        return LightRAG(
            working_dir=self.working_dir,
            embedding_func=openai_embed,
            llm_model_func=make_openai_llm_func(self.llm_model_name),
        )

    async def index_one_async(self, doc: str) -> None:
        """Index a single document. Caller manages progress reporting."""
        rag = None
        try:
            rag = self._make_rag()
            await rag.initialize_storages()
            await rag.ainsert(doc)
        finally:
            if rag:
                await rag.finalize_storages()

    async def check_api_async(self) -> None:
        """Quick connectivity check — runs a minimal embedding call."""
        await openai_embed(["test"])

    async def query_async(
        self,
        question: str,
        mode: str,
        conversation_history: List[Dict[str, str]],
        response_type: str,
        top_k: int,
        chunk_top_k: int,
        query_model_override_name: Optional[str],
        fallback_modes: List[str],
        debug_show_context: bool = False,
    ) -> Dict[str, Any]:
        rag = None

        query_model_func = None
        if query_model_override_name and query_model_override_name.strip():
            query_model_func = make_openai_llm_func(query_model_override_name.strip())

        tried: List[str] = []
        ctx_for_sources = None
        mode_used = mode
        pair_counts: Dict[Tuple[str, int], int] = {}

        try:
            rag = self._make_rag()
            await rag.initialize_storages()

            for m in [mode] + [x for x in fallback_modes if x != mode]:
                tried.append(m)
                ctx = await rag.aquery(
                    question,
                    param=QueryParam(
                        mode=m,
                        only_need_context=True,
                        conversation_history=conversation_history,
                        response_type=response_type,
                        top_k=top_k,
                        chunk_top_k=chunk_top_k,
                        model_func=query_model_func,
                    ),
                )

                counts = doc_page_counts_from_context(ctx)
                if counts:
                    mode_used = m
                    ctx_for_sources = ctx
                    pair_counts = counts
                    break

                ctx_for_sources = ctx
                pair_counts = counts

            ans = await rag.aquery(
                question,
                param=QueryParam(
                    mode=mode_used,
                    conversation_history=conversation_history,
                    response_type=response_type,
                    top_k=top_k,
                    chunk_top_k=chunk_top_k,
                    model_func=query_model_func,
                ),
            )

            return {
                "answer": "" if ans is None else str(ans),
                "mode_used": mode_used,
                "modes_tried": tried,
                "pair_counts": pair_counts,
                "debug_context": (None if not debug_show_context else ctx_for_sources),
            }
        finally:
            if rag:
                await rag.finalize_storages()


# ============================================================
# Index detection helper (avoids "marker missing" false negatives)
# ============================================================
def index_seems_present(index_dir: str) -> bool:
    if not os.path.isdir(index_dir):
        return False
    try:
        files = [f for f in os.listdir(index_dir) if not f.startswith(".")]
        # If LightRAG persisted storage, there will usually be multiple files/folders
        return len(files) >= 3
    except Exception:
        return False


# ============================================================
# Graph Explorer helpers (GraphML -> NetworkX -> PyVis)
# ============================================================
@st.cache_resource
def load_kg_graph(graphml_path: str):
    # GraphML node/edge attributes often come in as strings
    return nx.read_graphml(graphml_path)


def _node_label(G: nx.Graph, n: str) -> str:
    data = G.nodes[n] if n in G.nodes else {}
    for k in ("label", "name", "text", "title", "entity", "id"):
        if k in data and str(data[k]).strip():
            return str(data[k])
    return str(n)


def _node_type(G: nx.Graph, n: str) -> str:
    data = G.nodes[n] if n in G.nodes else {}
    for k in ("type", "node_type", "kind", "category"):
        if k in data and str(data[k]).strip():
            return str(data[k]).lower()

    # Heuristic fallback
    lab = _node_label(G, n).lower()
    nid = str(n).lower()
    s = nid + " " + lab
    if "chunk" in s or nid.startswith("doc-"):
        return "chunk"
    if "relation" in s or "rel" in s:
        return "relation"
    return "entity"


def find_seed_nodes(G: nx.Graph, query: str, max_seeds: int = 20) -> List[str]:
    q = (query or "").strip().lower()
    if not q:
        return []
    hits = []
    for n in G.nodes:
        lab = _node_label(G, n).lower()
        if q in lab or q in str(n).lower():
            hits.append(n)
        if len(hits) >= max_seeds:
            break
    return hits


def subgraph_bfs(G: nx.Graph, seeds: List[str], depth: int, max_nodes: int) -> nx.Graph:
    if not seeds:
        return G.subgraph([]).copy()

    UG = G.to_undirected()
    keep = set()

    for s in seeds:
        if s not in UG:
            continue
        lengths = nx.single_source_shortest_path_length(UG, s, cutoff=depth)
        keep.update(lengths.keys())

    if len(keep) > max_nodes:
        H = UG.subgraph(keep)
        ranked = sorted(H.degree, key=lambda x: x[1], reverse=True)
        keep = set([n for n, _deg in ranked[:max_nodes]])

    return G.subgraph(keep).copy()

def nx_to_vis(Gsub: nx.Graph, dark: bool = True):
    colors = {
        "entity": "#60a5fa",
        "relation": "#f59e0b",
        "chunk": "#34d399",
        "other": "#a78bfa",
    }

    nodes = []
    for n in Gsub.nodes:
        t = _node_type(Gsub, n)
        lab = _node_label(Gsub, n)
        nodes.append(
            {
                "id": n,
                "label": lab if len(lab) <= 60 else lab[:57] + "...",
                "title": f"ID: {n}\nType: {t}\nLabel: {lab}",
                "color": colors.get(t, colors["other"]),
            }
        )

    edges = []
    i = 0
    for u, v, data in Gsub.edges(data=True):
        edge_lab = ""
        for k in ("label", "relation", "type", "predicate"):
            if k in data and str(data[k]).strip():
                edge_lab = str(data[k])
                break
        edges.append(
            {
                "id": f"e{i}",
                "from": u,
                "to": v,
                "label": edge_lab if len(edge_lab) <= 24 else "",
                "title": edge_lab,
                "arrows": "to",
            }
        )
        i += 1

    # Optional: you can tune vis options here
    options = {
        "physics": {"enabled": True},
    }
    return nodes, edges, options


# ============================================================
# Graph export helpers
# ============================================================
def graph_to_json(G: nx.Graph) -> str:
    data = nx.node_link_data(G)
    return json.dumps(data, indent=2, ensure_ascii=False)


def graph_to_standalone_html(G: nx.Graph, height_px: int = 650) -> str:
    """Generate a self-contained interactive HTML file using vis-network CDN."""
    nodes_js = []
    for n in G.nodes:
        t = _node_type(G, n)
        lab = _node_label(G, n)
        colors = {"entity": "#60a5fa", "relation": "#f59e0b", "chunk": "#34d399", "other": "#a78bfa"}
        nodes_js.append({
            "id": n,
            "label": lab if len(lab) <= 60 else lab[:57] + "...",
            "title": f"ID: {n}<br>Type: {t}<br>Label: {lab}",
            "color": colors.get(t, colors["other"]),
        })
    edges_js = []
    for i, (u, v, data) in enumerate(G.edges(data=True)):
        edge_lab = ""
        for k in ("label", "relation", "type", "predicate"):
            if k in data and str(data[k]).strip():
                edge_lab = str(data[k])
                break
        edges_js.append({
            "id": f"e{i}", "from": u, "to": v,
            "label": edge_lab if len(edge_lab) <= 24 else "",
            "title": edge_lab, "arrows": "to",
        })
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>Knowledge Graph Export</title>
<script src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
<style>html,body{{margin:0;padding:0;background:#0b1220;color:#e5e7eb;font-family:sans-serif}}
#graph{{width:100%;height:{height_px}px}}#info{{padding:8px 16px;font-size:13px}}</style>
</head><body>
<div id="info">Nodes: {len(nodes_js)} | Edges: {len(edges_js)} — pan/zoom/drag to explore</div>
<div id="graph"></div>
<script>
var nodes = new vis.DataSet({json.dumps(nodes_js)});
var edges = new vis.DataSet({json.dumps(edges_js)});
var container = document.getElementById("graph");
var data = {{nodes: nodes, edges: edges}};
var options = {{
  physics: {{enabled:true, stabilization:{{iterations:150}},
    barnesHut:{{gravitationalConstant:-8000, springLength:140, springConstant:0.05}}}},
  interaction: {{hover:true, multiselect:true, navigationButtons:true}},
  nodes: {{shape:"dot", size:12, font:{{color:"#e5e7eb"}}}},
  edges: {{arrows:{{to:{{enabled:true}}}}, smooth:{{type:"dynamic"}}, font:{{color:"#9ca3af",size:10}}}}
}};
new vis.Network(container, data, options);
</script></body></html>"""


# ============================================================
# Relations explorer helpers (kv_store_full_relations.json)
# ============================================================
@st.cache_data
def load_full_relations_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _norm_pair(a: str, b: str) -> Tuple[str, str]:
    a = (a or "").strip()
    b = (b or "").strip()
    return tuple(sorted((a, b), key=lambda x: x.lower()))


def build_relation_pair_index(full_rel: dict):
    """
    Returns:
      pair_counts: Counter({(A,B): n, ...})
      pair_docs: dict {(A,B): set(doc_ids)}
    """
    pair_counts = Counter()
    pair_docs = defaultdict(set)

    for doc_id, payload in full_rel.items():
        for a, b in payload.get("relation_pairs", []):
            p = _norm_pair(a, b)
            pair_counts[p] += 1
            pair_docs[p].add(doc_id)

    return pair_counts, pair_docs


def filter_relation_pairs(pair_counts: Counter, term: str, top_n: int = 120):
    t = (term or "").strip().lower()
    items = pair_counts.most_common()
    if t:
        items = [(p, c) for (p, c) in items if t in p[0].lower() or t in p[1].lower()]
    return items[:top_n]


# ============================================================
# Streamlit UI
# ============================================================
st.set_page_config(page_title="LightRAG Multi-PDF Q&A", layout="wide")
load_dotenv()

st.title("Multi-PDF Q&A (LightRAG + Knowledge Graph)")

with st.sidebar:
    st.header("OpenAI API Key")
    api_key_input = st.text_input(
        "OpenAI API key",
        type="password",
        placeholder="sk-...",
        help="Your key is NOT stored. It is only used for this session.",
    )
    base_url_input = st.text_input(
        "OpenAI Base URL (optional)",
        value="",
        help="Leave blank for default OpenAI. Set for Azure, local proxies, etc.",
    )
    st.divider()

# Resolve API key: sidebar input takes priority over .env
_api_key = api_key_input.strip() if api_key_input else os.getenv("OPENAI_API_KEY", "")
_base_url = base_url_input.strip() if base_url_input else os.getenv("OPENAI_BASE_URL", "")

if _api_key:
    os.environ["OPENAI_API_KEY"] = _api_key
if _base_url:
    os.environ["OPENAI_BASE_URL"] = _base_url

if not os.getenv("OPENAI_API_KEY"):
    st.info("Enter your OpenAI API key in the sidebar to get started.")
    st.stop()

with st.sidebar:
    st.header("Models")
    llm_model_name = st.text_input("OpenAI chat model (index + default query)", value="gpt-4o-mini")
    use_query_override = st.checkbox("Use a different model for querying only", value=False)
    query_model_name = st.text_input("Query model override", value="gpt-4o", disabled=not use_query_override)

    st.divider()
    st.header("Indexing")
    persist_root = st.text_input("Index folder (local disk)", value="./indexes")

    index_strategy = st.radio(
        "Index strategy",
        ["Per page (best pinpoint)", "Pre-chunk (size/overlap)", "Single doc per PDF (fastest index)"],
        index=0,
        help=(
            "Per page is usually the best balance for multi-PDF + pinpoint.\n"
            "Pre-chunk increases recall but can slow indexing if chunks are tiny.\n"
            "Single doc per PDF is fastest but can be less precise."
        ),
    )

    chunk_chars = st.slider(
        "Chunk size (chars)",
        500,
        6000,
        2400,
        100,
        disabled=(index_strategy != "Pre-chunk (size/overlap)"),
    )
    overlap_chars = st.slider(
        "Chunk overlap (chars)",
        0,
        1500,
        150,
        50,
        disabled=(index_strategy != "Pre-chunk (size/overlap)"),
    )

    st.divider()
    st.header("Query")
    mode = st.selectbox("Mode", ["hybrid", "mix", "naive", "local", "global"], index=0)
    enable_fallback = st.checkbox("Fallback to other modes if no sources found", value=True)

    top_k = st.slider("top_k (KG retrieve)", 10, 120, 30, 5)
    chunk_top_k = st.slider("chunk_top_k (vector chunks)", 3, 50, 6, 1)

    response_type = st.selectbox("Response type", ["Multiple Paragraphs", "Single Paragraph", "Bullet Points"], index=0)

    st.divider()
    st.header("Display")
    show_sources = st.checkbox("Show sources (doc + page) under answer", value=False)
    show_retrieval_info = st.checkbox("Show retrieval info (mode/fallback)", value=False)
    debug = st.checkbox("Debug: show raw retrieved context", value=False)

    st.divider()
    st.header("Graph Explorer")
    graph_dark = st.checkbox("Dark graph theme", value=True)
    graph_height = st.slider("Graph height (px)", 450, 1000, 650, 50)

    st.divider()
    st.header("Danger zone")
    keep_llm_cache = st.checkbox("Keep kv_store_llm_response_cache.json when clearing", value=True)

uploaded_files = st.file_uploader(
    "Upload one or more native-text PDFs (you can ask questions across all of them)",
    type=["pdf"],
    accept_multiple_files=True,
)

if not uploaded_files:
    st.info("Upload at least one PDF to begin.")
    st.stop()

# Build file items (content hashes)
file_items_raw: List[Dict[str, Any]] = []
for uf in uploaded_files:
    b = uf.getvalue()
    file_items_raw.append(
        {
            "name": uf.name,
            "size": len(b),
            "sha256": sha256_bytes(b),
            "bytes": b,
        }
    )

file_items = make_unique_labels(file_items_raw)
collection_hash = canonical_collection_hash(file_items)
index_dir = os.path.join(persist_root, collection_hash)
marker_file = os.path.join(index_dir, "INDEX_DONE.json")

# Reset chat if the collection changed
if "collection_hash" not in st.session_state:
    st.session_state.collection_hash = None
if st.session_state.collection_hash != collection_hash:
    st.session_state.collection_hash = collection_hash
    st.session_state.messages = []

if "messages" not in st.session_state:
    st.session_state.messages = []

already_indexed = os.path.exists(marker_file) or index_seems_present(index_dir)

index_meta = None
if os.path.exists(marker_file):
    try:
        with open(marker_file, "r", encoding="utf-8") as f:
            index_meta = json.load(f)
    except Exception:
        index_meta = None

left, right = st.columns([2, 3])

with left:
    st.subheader("Collection (all uploaded PDFs)")
    st.write(f"**Collection ID:** `{collection_hash[:12]}…`")
    st.write(f"**Working dir:** `{index_dir}`")
    st.write("**Files:**")
    for x in file_items:
        st.write(f"- `{x['label']}`  (sha `{x['sha256'][:10]}…`, {x['size']} bytes)")

    if already_indexed and not os.path.exists(marker_file):
        st.warning("Index files found, but INDEX_DONE.json is missing. Using existing index anyway.")

    if index_meta:
        st.caption(f"Indexed with model: `{index_meta.get('llm_model_name', '(unknown)')}`")
        st.caption(f"Index strategy: `{index_meta.get('index_strategy', '(unknown)')}`")
        if index_meta.get("file_count") is not None:
            st.caption(f"Files indexed: **{index_meta.get('file_count')}**")

        # Soft warnings (does not block)
        if index_meta.get("index_strategy") and index_meta.get("index_strategy") != index_strategy:
            st.warning("Index strategy changed since last index. Clear + re-index to apply changes.")
        if index_meta.get("llm_model_name") and index_meta.get("llm_model_name") != (
            llm_model_name.strip() or "gpt-4o-mini"
        ):
            st.warning("LLM model differs from the one used during indexing. Clear + re-index for consistency.")

    clear_disabled = not os.path.exists(index_dir)
    if st.button("Clear / remove index for this collection", disabled=clear_disabled):
        cache_file = os.path.join(index_dir, "kv_store_llm_response_cache.json")
        cache_bytes = None

        if keep_llm_cache and os.path.exists(cache_file):
            with open(cache_file, "rb") as f:
                cache_bytes = f.read()

        shutil.rmtree(index_dir, ignore_errors=True)

        if keep_llm_cache and cache_bytes is not None:
            os.makedirs(index_dir, exist_ok=True)
            with open(cache_file, "wb") as f:
                f.write(cache_bytes)

        st.session_state.messages = []
        st.success("Index cleared.")
        st.rerun()

    st.divider()

    if already_indexed:
        st.success("Index already exists for this exact set of PDFs (Index button disabled).")

    if st.button("Extract / Index ALL PDFs (reindex everything)", type="primary", disabled=already_indexed):
        docs_to_insert: List[str] = []
        total_pages = 0

        with st.spinner("Extracting text from PDFs…"):
            extracted: List[Dict[str, Any]] = []
            for x in file_items:
                pages = extract_pdf_text_by_page(x["bytes"])
                extracted.append({"label": x["label"], "pages": pages})
                total_pages += len(pages)

        with st.spinner("Building documents for indexing…"):
            for item in extracted:
                doc_label = item["label"]
                pages = item["pages"]

                if index_strategy == "Per page (best pinpoint)":
                    docs_to_insert.extend(build_docs_per_page(pages, doc_label))
                elif index_strategy == "Single doc per PDF (fastest index)":
                    one = build_single_doc_with_markers(pages, doc_label)
                    if one.strip():
                        docs_to_insert.append(one)
                else:
                    docs_to_insert.extend(
                        chunk_pages_with_markers(
                            pages,
                            doc_label=doc_label,
                            chunk_chars=chunk_chars,
                            overlap_chars=overlap_chars,
                        )
                    )

        if not docs_to_insert:
            st.error("No extractable text found across these PDFs.")
            st.stop()

        st.write(f"Extracted **{len(file_items)}** PDFs, **{total_pages}** pages.")
        st.write(f"Inserting **{len(docs_to_insert)}** document(s) into LightRAG.")

        adapter = LightRAGAdapter(
            index_dir,
            llm_model_name=(llm_model_name.strip() or "gpt-4o-mini"),
        )
        runner = get_async_runner()

        # --- API connectivity check ---
        status_area = st.empty()
        status_area.info("Checking OpenAI API connectivity…")
        try:
            runner.run(adapter.check_api_async())
            status_area.success("API connection OK.")
        except Exception as e:
            status_area.empty()
            st.error(
                "Failed to connect to OpenAI API. Check your API key and base URL.\n\n"
                f"**Error:** `{e}`"
            )
            st.stop()

        # --- Index with progress ---
        progress_bar = st.progress(0, text="Starting indexing…")
        log_area = st.empty()
        total = len(docs_to_insert)
        failed = []

        for idx, doc in enumerate(docs_to_insert):
            doc_preview = doc[:80].replace("\n", " ").strip()
            progress_bar.progress(
                (idx) / total,
                text=f"Indexing document {idx + 1} / {total}",
            )
            log_area.caption(f"Processing: `{doc_preview}…`")
            try:
                runner.run(adapter.index_one_async(doc))
            except Exception as e:
                failed.append((idx + 1, str(e)[:200]))
                log_area.warning(f"Document {idx + 1} failed: {e}")

        progress_bar.progress(1.0, text="Indexing complete.")
        log_area.empty()

        if failed:
            st.warning(
                f"{len(failed)} / {total} document(s) failed to index. "
                "The rest were indexed successfully."
            )
            with st.expander("Failed documents", expanded=False):
                for num, err in failed:
                    st.write(f"- Doc #{num}: `{err}`")

        os.makedirs(index_dir, exist_ok=True)
        try:
            with open(marker_file, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "collection_hash": collection_hash,
                        "ts": time.time(),
                        "llm_model_name": (llm_model_name.strip() or "gpt-4o-mini"),
                        "index_strategy": index_strategy,
                        "chunk_chars": chunk_chars if index_strategy == "Pre-chunk (size/overlap)" else None,
                        "overlap_chars": overlap_chars if index_strategy == "Pre-chunk (size/overlap)" else None,
                        "file_count": len(file_items),
                        "files": [
                            {"label": x["label"], "name": x["name"], "sha256": x["sha256"], "size": x["size"]}
                            for x in file_items
                        ],
                    },
                    f,
                    indent=2,
                )
        except Exception as e:
            st.warning(
                "Indexing completed, but failed to write INDEX_DONE.json. The app will still try to use the index."
            )
            st.exception(e)

        st.success("Index created. You can now ask questions across ALL uploaded PDFs.")
        st.rerun()

with right:
    tab_chat, tab_graph = st.tabs(["Chat", "Graph Explorer"])

    # ---------------------------
    # Chat tab
    # ---------------------------
    with tab_chat:
        st.subheader("Chat (questions across all uploaded PDFs)")

        if not already_indexed:
            st.info("Index the PDFs first.")
            st.stop()

        # Show chat so far
        for m in st.session_state.messages:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])

        q = st.chat_input("Ask a question across ALL PDFs…")
        if q:
            st.session_state.messages.append({"role": "user", "content": q})
            with st.chat_message("user"):
                st.markdown(q)

            adapter = LightRAGAdapter(
                index_dir,
                llm_model_name=(llm_model_name.strip() or "gpt-4o-mini"),
            )
            runner = get_async_runner()
            fallback_modes = ["hybrid", "mix", "naive", "local", "global"] if enable_fallback else []

            with st.chat_message("assistant"):
                with st.spinner("Querying…"):
                    try:
                        result = runner.run(
                            adapter.query_async(
                                q,
                                mode=mode,
                                conversation_history=st.session_state.messages,
                                response_type=response_type,
                                top_k=top_k,
                                chunk_top_k=chunk_top_k,
                                query_model_override_name=(query_model_name if use_query_override else None),
                                fallback_modes=fallback_modes,
                                debug_show_context=debug,
                            )
                        )
                    except Exception as e:
                        st.error("Query failed. See details below.")
                        st.exception(e)
                        st.stop()

                answer = (result.get("answer") or "").strip()
                pair_counts = result.get("pair_counts", {}) or {}
                mode_used = result.get("mode_used", mode)
                modes_tried = result.get("modes_tried", [])

                st.markdown(answer if answer else "I didn't get a usable answer back. Try a more specific question.")

                # Option B: Top 3 inline + expander grouped by PDF
                if show_sources:
                    st.caption(f"Top sources: {format_top_sources_inline(pair_counts, top_n=3)}")
                    with st.expander("More sources (grouped by PDF)", expanded=False):
                        grouped = group_sources_by_doc(pair_counts)
                        if not grouped:
                            st.write("(No doc/page markers found in retrieved context.)")
                        else:
                            # Keep it readable: show up to 20 PDFs, and up to 12 pages per PDF
                            max_docs = 20
                            max_pages_per_doc = 12
                            for doc, pages in grouped[:max_docs]:
                                st.markdown(f"**{doc}**")
                                if not pages:
                                    st.write("- (no pages)")
                                    continue
                                for page, n in pages[:max_pages_per_doc]:
                                    st.write(f"- p{page} (x{n})")

                if show_retrieval_info:
                    st.caption(f"Mode used: `{mode_used}` (tried: {', '.join(modes_tried)})")

                if debug:
                    with st.expander("Debug: raw retrieved context", expanded=False):
                        st.write(result.get("debug_context"))

            st.session_state.messages.append({"role": "assistant", "content": answer or "(no answer)"})

    # ---------------------------
    # Graph Explorer tab (PyVis)
    # ---------------------------
    with tab_graph:
        st.subheader("Knowledge Graph Explorer")

        # Persist selected node across reruns
        if "kg_selected" not in st.session_state:
            st.session_state.kg_selected = None

        def expand_around_selected():
            sel = st.session_state.get("kg_selected")
            if sel:
                # This is safe in an on_click callback (runs before widgets are created on the rerun)
                st.session_state.graph_search = str(sel)

        # --- Guards / load graph ---
        if not already_indexed:
            st.info("Index the PDFs first to generate the graph files.")
            st.stop()

        graphml_path = os.path.join(index_dir, "graph_chunk_entity_relation.graphml")
        if not os.path.exists(graphml_path):
            st.error(f"GraphML not found: `{graphml_path}`")
            st.stop()

        G = load_kg_graph(graphml_path)
        st.caption(f"Graph loaded: **{G.number_of_nodes()}** nodes, **{G.number_of_edges()}** edges")

        with st.expander("How this works (important)", expanded=False):
            st.markdown(
                "- PyVis is interactive **inside the embedded HTML** (pan/zoom/drag/hover).\n"
                "- The recommended workflow is **search-driven subgraphs** (rendering the entire KG can lag/crash).\n"
                "- For *click a node → update Streamlit panel*, we use a custom component that returns click events."
            )

        # --- Controls ---
        qg = st.text_input(
            "Search node label (entity/chunk/relation)",
            value="",
            key="graph_search",
        )
        depth = st.slider("Neighborhood depth", 1, 3, 2)
        max_nodes = st.slider("Max nodes to render", 30, 500, 140, 10)
        hide_chunks = st.checkbox("Hide chunk nodes (less clutter)", value=True)
        show_relations_table = st.checkbox(
            "Show relation-pairs table (from kv_store_full_relations.json)",
            value=True,
        )

        # --- Render subgraph + capture clicks ---
        seeds = find_seed_nodes(G, qg, max_seeds=15)

        if not qg.strip():
            st.info("Type a search term to render a subgraph (example: a person name, concept, or `doc-...`).")
        elif not seeds:
            st.warning("No matching nodes found.")
        else:
            # If many seeds match, let user choose which ones to expand
            if len(seeds) > 1:
                pick = st.multiselect(
                    "Matching nodes (choose seeds to expand)",
                    options=seeds,
                    default=seeds[: min(3, len(seeds))],
                    format_func=lambda n: _node_label(G, n),
                    key="seed_pick",
                )
                seeds_use = pick if pick else seeds[:1]
            else:
                seeds_use = seeds

            Gsub = subgraph_bfs(G, seeds=seeds_use, depth=depth, max_nodes=max_nodes)

            if hide_chunks:
                keep_nodes = [n for n in Gsub.nodes if _node_type(Gsub, n) != "chunk"]
                Gsub = Gsub.subgraph(keep_nodes).copy()

            st.write(f"Rendering subgraph: **{Gsub.number_of_nodes()}** nodes, **{Gsub.number_of_edges()}** edges")

            nodes, edges, options = nx_to_vis(Gsub, dark=graph_dark)
            evt = vis_click(
                nodes=nodes,
                edges=edges,
                height=graph_height,
                options=options,
                key="kg_click",
            )

            clicked = (evt or {}).get("selected_node")
            if clicked:
                st.session_state.kg_selected = clicked

            # --- Export buttons ---
            dl_col1, dl_col2 = st.columns(2)
            with dl_col1:
                html_bytes = graph_to_standalone_html(Gsub, height_px=graph_height).encode("utf-8")
                st.download_button(
                    "Download as interactive HTML",
                    data=html_bytes,
                    file_name="knowledge_graph.html",
                    mime="text/html",
                    key="dl_html",
                )
            with dl_col2:
                json_bytes = graph_to_json(Gsub).encode("utf-8")
                st.download_button(
                    "Download as JSON",
                    data=json_bytes,
                    file_name="knowledge_graph.json",
                    mime="application/json",
                    key="dl_json",
                )

        # --- Selected node panel (always safe; runs even if no graph rendered this run) ---
        selected = st.session_state.kg_selected

        if selected:
            st.markdown("### Selected node")
            st.write(f"**ID:** `{selected}`")

            st.button(
                "Expand around selected node",
                key="expand_selected_btn",
                on_click=expand_around_selected,
            )

            if selected in G.nodes:
                st.write(f"**Label:** {_node_label(G, selected)}")
                st.write(f"**Type:** {_node_type(G, selected)}")

                with st.expander("Node attributes", expanded=False):
                    st.json(dict(G.nodes[selected]))

                neigh = list(G.neighbors(selected)) if hasattr(G, "neighbors") else []
                if neigh:
                    with st.expander("Neighbors (sample)", expanded=False):
                        for nn in neigh[:50]:
                            st.write(f"- {_node_label(G, nn)}  (`{nn}`)")
            else:
                st.info("That selected node id isn’t present in the loaded GraphML (it may be from an older render).")

        # --- Relations pairs table (optional; independent of selection) ---
        if show_relations_table:
            full_rel_path = os.path.join(index_dir, "kv_store_full_relations.json")
            if not os.path.exists(full_rel_path):
                st.warning(f"Missing `kv_store_full_relations.json` in `{index_dir}` (can’t show relation pairs).")
            else:
                st.markdown("### Relation pairs (from kv_store_full_relations.json)")

                full_rel = load_full_relations_json(full_rel_path)
                pair_counts, pair_docs = build_relation_pair_index(full_rel)

                term = st.text_input("Filter pairs containing", value="", key="rel_term")
                top_n = st.slider("Max rows", 10, 300, 80, 10, key="rel_top_n")

                pairs = filter_relation_pairs(pair_counts, term=term, top_n=top_n)
                rows = []
                for (a, b), c in pairs:
                    docs = sorted(list(pair_docs[(a, b)]))
                    rows.append(
                        {
                            "entity_a": a,
                            "entity_b": b,
                            "count": c,
                            "supporting_doc_ids (sample)": ", ".join(docs[:6]) + (" ..." if len(docs) > 6 else ""),
                            "doc_id_count": len(docs),
                        }
                    )

                st.dataframe(rows, use_container_width=True)

                if pairs:
                    i = st.selectbox(
                        "Show evidence doc-ids for a pair",
                        options=list(range(len(pairs))),
                        format_func=lambda k: f"{pairs[k][0][0]}  —  {pairs[k][0][1]}  (x{pairs[k][1]})",
                        key="rel_pair_pick",
                    )
                    (a, b), _c = pairs[i]
                    st.write("Supporting internal doc/chunk IDs:")
                    st.code("\n".join(sorted(pair_docs[(a, b)])))

                    if st.checkbox("Check if these doc-ids exist as graph nodes", value=False, key="rel_docid_check"):
                        hits = [d for d in sorted(pair_docs[(a, b)]) if d in G.nodes]
                        st.write(f"Doc-ids present as graph nodes: **{len(hits)}** / **{len(pair_docs[(a, b)])}**")
                        if hits:
                            st.code("\n".join(hits[:50]))