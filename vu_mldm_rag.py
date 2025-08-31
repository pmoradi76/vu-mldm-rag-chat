# vu_mldm_rag.py
# ------------------------------------------------------------
# 🎓 VU "Machine Learning and Data Mining" — RAG Chat App
# FAISS + SentenceTransformers + AWS Bedrock (Claude) + Streamlit
#
# Features
# - Ingest 5 content types as .txt (program, unit page, outline, assessment strategy, sessions*)
# - Add robust metadata to every chunk (doc_type, unit, code, session, assessment, week, tags, etc.)
# - FAISS (cosine) retrieval using all-MiniLM-L6-v2
# - Bedrock Claude via boto3 "converse" API
# - Chat memory (optional) + source tagging [S1], [S2], …
# - Save/Load index & chat memory
#
# Suggested .txt formatting (optional but helpful):
#   You may include a light "front matter" block at the top of any file:
#   ---
#   title: K-Means (Session 3)
#   session_id: S3
#   week: 3
#   assessment_id: A1
#   assessment_type: assignment
#   rubric_criteria: clustering, silhouette, ethical_use
#   url: https://vu.edu.au/units/mldm/session3
#   ---
#   (body text...)
#
#   If front matter is absent, the app heuristically infers fields from the file name and text.
#
# ------------------------------------------------------------

import os
import re
import json
import time
import pathlib
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import streamlit as st
from botocore.config import Config
import boto3
from sentence_transformers import SentenceTransformer
import faiss

# -------------------------------
# Config & constants
# -------------------------------
DEFAULT_AWS_PROFILE = os.getenv("AWS_PROFILE", "RMIT-ResearchAdmin-381492026792")
DEFAULT_AWS_REGION = os.getenv("AWS_REGION", "ap-southeast-2")
DEFAULT_MODEL_ID = os.getenv("BEDROCK_MODEL_ID", "anthropic.claude-3-sonnet-20240229-v1:0")

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
STORE_DIR = "rag_store_vu_mldm"

SYSTEM_RAG = (
    "You are a helpful assistant for Victoria University’s unit 'Machine Learning and Data Mining'. "
    "Answer ONLY from the provided CONTEXT. If the answer is unknown, say you don't know. "
    "Prefer concrete details (figures, weeks, due dates, URLs, contact info). Use Australian English. "
    "Do NOT refer to 'previous conversation' unless a MEMORY block is provided. "
    "When you state a fact, append the relevant source tag like [S1] or [S2]."
)

st.set_page_config(page_title="VU MLDM — RAG Chat", page_icon="🎓", layout="wide")
st.title("🎓 VU — Machine Learning & Data Mining (RAG + Memory)")

# -------------------------------
# Sidebar: Configuration
# -------------------------------
with st.sidebar:
    st.header("⚙️ AWS / Model")
    aws_profile = st.text_input("AWS_PROFILE", value=DEFAULT_AWS_PROFILE)
    aws_region = st.text_input("AWS_REGION", value=DEFAULT_AWS_REGION)
    model_id = st.text_input("Bedrock Model ID", value=DEFAULT_MODEL_ID)
    st.caption("Your AWS profile must allow Bedrock access with the selected model.")

    st.divider()
    st.header("🏷️ Unit Metadata (applied to all docs)")
    unit_name = st.text_input("Unit Name", value="Machine Learning and Data Mining")
    unit_code = st.text_input("Unit Code", value="N/A")
    unit_url  = st.text_input("Unit URL", value="https://www.vu.edu.au/units/machine-learning-and-data-mining")
    coordinator = st.text_input("Unit Coordinator", value="Dr Parham Moradi")
    campus = st.text_input("Campus", value="City Tower")
    delivery = st.text_input("Delivery/Block", value="Block Model (4-week units)")
    year = st.text_input("Academic Year", value="2025")
    program_name = st.text_input("Program Name", value="Bachelor of Information Technology")
    program_url = st.text_input("Program URL", value="https://www.vu.edu.au/courses/bachelor-of-information-technology-nbit")

    st.divider()
    st.header("🔎 Retrieval")
    top_k = st.slider("Top-K passages", 1, 15, 6)
    include_memory = st.checkbox("Include chat memory in prompts", value=True)
    max_tokens = st.slider("Max tokens (answer)", 200, 2000, 700, step=50)

# -------------------------------
# Bedrock client (cached)
# -------------------------------
@st.cache_resource(show_spinner=False)
def bedrock_client(profile: str, region: str):
    session = boto3.Session(profile_name=profile) if profile else boto3.Session()
    return session.client(
        "bedrock-runtime",
        region_name=region,
        config=Config(read_timeout=300, retries={"max_attempts": 3})
    )

brt = bedrock_client(aws_profile, aws_region)

def bedrock_claude(
    messages: List[Dict[str, Any]],
    *,
    system_prompt: Optional[str] = None,
    max_tokens: int = 700,
    temperature: float = 0.2,
    top_p: float = 0.9,
    model_id_override: Optional[str] = None,
) -> str:
    kwargs = {
        "modelId": model_id_override or model_id,
        "messages": messages,
        "inferenceConfig": {"maxTokens": max_tokens, "temperature": temperature, "topP": top_p},
    }
    if system_prompt:
        kwargs["system"] = [{"text": system_prompt}]
    resp = brt.converse(**kwargs)
    return resp["output"]["message"]["content"][0]["text"]

# -------------------------------
# Embeddings + FAISS
# -------------------------------
@st.cache_resource(show_spinner=False)
def get_embedder():
    return SentenceTransformer(EMBED_MODEL_NAME)

class FaissRAG:
    def __init__(self, model_name: str = EMBED_MODEL_NAME):
        self.embedder = get_embedder()
        self.index = None
        self.id_to_meta: Dict[int, Dict[str, Any]] = {}
        self.next_id = 0

    def _ensure_index(self, dim: int):
        if self.index is None:
            self.index = faiss.IndexFlatIP(dim)  # cosine via normalised vectors

    def _embed(self, texts: List[str]) -> np.ndarray:
        vecs = self.embedder.encode(
            texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
        )
        return vecs.astype("float32")

    def add_docs(self, docs: List[Dict[str, Any]]):
        if not docs:
            return
        texts = [d["text"] for d in docs]
        vecs = self._embed(texts)
        self._ensure_index(vecs.shape[1])
        self.index.add(vecs)
        base = self.next_id
        for i, d in enumerate(docs):
            self.id_to_meta[base + i] = d["meta"]
        self.next_id += len(docs)

    def search(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        if self.index is None or self.next_id == 0:
            return []
        qv = self._embed([query])
        sims, ids = self.index.search(qv, k)
        out = []
        for _id, score in zip(ids[0], sims[0]):
            if _id == -1:
                continue
            meta = self.id_to_meta.get(int(_id), {})
            out.append({"id": int(_id), "score": float(score), "meta": meta})
        return out

    def save(self, path: str):
        os.makedirs(path, exist_ok=True)
        if self.index is None:
            # create empty placeholder index if nothing yet
            faiss.write_index(faiss.IndexFlatIP(1), os.path.join(path, "index.faiss"))
        else:
            faiss.write_index(self.index, os.path.join(path, "index.faiss"))
        with open(os.path.join(path, "meta.json"), "w", encoding="utf-8") as f:
            json.dump({"id_to_meta": self.id_to_meta, "next_id": self.next_id}, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str, model_name: str = EMBED_MODEL_NAME):
        rag = cls(model_name)
        rag.index = faiss.read_index(os.path.join(path, "index.faiss"))
        with open(os.path.join(path, "meta.json"), "r", encoding="utf-8") as f:
            meta = json.load(f)
        rag.id_to_meta = {int(k): v for k, v in meta.get("id_to_meta", {}).items()}
        rag.next_id = int(meta.get("next_id", 0))
        return rag

# -------------------------------
# Utilities
# -------------------------------
FRONT_MATTER_RE = re.compile(r"^\s*---\s*\n(.*?)\n---\s*\n", re.DOTALL)

def parse_front_matter(text: str) -> Tuple[Dict[str, Any], str]:
    """
    Return (front_matter_dict, body_text)
    """
    m = FRONT_MATTER_RE.match(text or "")
    fm: Dict[str, Any] = {}
    if m:
        raw = m.group(1)
        for line in raw.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                fm[k.strip().lower()] = v.strip()
        body = text[m.end():]
        return fm, body.strip()
    return {}, (text or "").strip()

def chunk_text(text: str, words_per_chunk: int = 220, overlap: int = 30) -> List[str]:
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = words[i : i + words_per_chunk]
        if not chunk:
            break
        chunks.append(" ".join(chunk))
        i += max(1, words_per_chunk - overlap)
    return chunks

def infer_session_from_filename(name: str) -> Dict[str, Any]:
    """
    Tries to infer session_id & title from patterns like:
    'session_03_kmeans.txt', 'S2-DecisionTrees.txt', 'Week4-ANNs.txt'
    """
    base = pathlib.Path(name).stem
    out = {"session_id": "", "session_title": ""}
    m = re.search(r"(?:session|s|week)\s*[_\-]?\s*(\d+)", base, flags=re.I)
    if m:
        out["session_id"] = f"S{int(m.group(1))}"
    # Title guess = remove prefixes and underscores
    title = re.sub(r"(?i)(session|week)\s*[_\-]?\s*\d+", "", base)
    title = title.replace("_", " ").replace("-", " ").strip()
    if title:
        out["session_title"] = title.title()
    return out

def extract_light_signals(body: str) -> Dict[str, Any]:
    """
    Heuristics to capture week, assessment_id, assessment_type, rubric hints, URL.
    """
    meta: Dict[str, Any] = {}
    m = re.search(r"(?i)\bweek\s*[:\-]?\s*(\d{1,2})\b", body)
    if m: meta["week"] = m.group(1)
    m = re.search(r"(?i)\bassessment\s*[:\-]?\s*(A\d+|assignment\s*\d+|quiz\s*\d+|project\s*\d+)", body)
    if m: meta["assessment_id"] = m.group(1).replace(" ", "").upper()
    m = re.search(r"(?i)\b(assignment|quiz|project|exam)\b", body)
    if m: meta["assessment_type"] = m.group(1).lower()
    m = re.search(r"(?i)\brubric\b", body)
    if m: meta["rubric_criteria"] = "present"
    m = re.search(r"https?://\S+", body)
    if m: meta["url"] = m.group(0)
    return meta

def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")

def make_docs_from_text(
    *,
    text: str,
    doc_type: str,  # program | unit_page | outline | assessment | session
    file_name: str,
    global_meta: Dict[str, Any],
    words_per_chunk: int = 220,
    overlap: int = 30,
) -> List[Dict[str, Any]]:
    fm, body = parse_front_matter(text)
    # Session inference (file-based) + heuristics
    sess_guess = infer_session_from_filename(file_name) if doc_type == "session" else {}
    heur = extract_light_signals(body)

    base_meta = {
        "doc_type": doc_type,
        "file_name": file_name,
        "ingested_at": now_iso(),
        **global_meta,          # unit_name, code, year, delivery, program, etc.
        **sess_guess,           # session_id/session_title (if session)
        **heur,                 # week, assessment_id/type, rubric presence, url
        **fm,                   # front matter overrides
    }

    chunks = chunk_text(body, words_per_chunk, overlap)
    docs = []
    for i, ch in enumerate(chunks):
        meta = {
            **base_meta,
            "chunk_id": f"{doc_type}-{file_name}-{i}",
            "section": fm.get("title", base_meta.get("session_title") or doc_type),
            "preview": ch[:200],
            "text": ch,  # kept for debug in sources panel
        }
        docs.append({"text": ch, "meta": meta})
    return docs

def build_sources_block(hits: List[Dict[str, Any]], max_chars_per_source: int = 1400) -> Tuple[str, List[Dict[str, Any]]]:
    lines = ["SOURCES:"]
    source_map = []
    for i, h in enumerate(hits, start=1):
        tag = f"S{i}"
        m = h["meta"]
        header = (
            f"[{tag}] doc_type={m.get('doc_type','')}; unit='{m.get('unit_name','')}'; "
            f"section='{m.get('section','')}'; session_id='{m.get('session_id','')}'; "
            f"assessment_id='{m.get('assessment_id','')}'; week='{m.get('week','')}'"
        )
        body = (m.get("text") or m.get("preview") or "")[:max_chars_per_source]
        lines.append(header); lines.append(body); lines.append("")
        source_map.append({"tag": tag, "meta": m})
    return "\n".join(lines), source_map

# -------------------------------
# Upload & Ingest
# -------------------------------
st.subheader("📥 Load data & build index")

col_prog, col_unit, col_outline, col_assess, col_sessions = st.columns([1,1,1,1,2])
with col_prog:
    up_program = st.file_uploader("1) Program (program.txt)", type=["txt"])
with col_unit:
    up_unit = st.file_uploader("2) Unit page (unit_page.txt)", type=["txt"])
with col_outline:
    up_outline = st.file_uploader("3) Outline (outline.txt)", type=["txt"])
with col_assess:
    up_assess = st.file_uploader("4) Assessment strategy (assessment.txt)", type=["txt"])
with col_sessions:
    up_sessions = st.file_uploader("5) Sessions (one .txt per session)", type=["txt"], accept_multiple_files=True)

def read_file(f) -> Optional[str]:
    try:
        return f.read().decode("utf-8").strip()
    except Exception:
        try:
            return f.read().decode("latin-1").strip()
        except Exception:
            return None

def global_unit_meta() -> Dict[str, Any]:
    return {
        "unit_name": unit_name,
        "unit_code": unit_code,
        "unit_url": unit_url,
        "unit_coordinator": coordinator,
        "campus": campus,
        "delivery": delivery,
        "year": year,
        "program_name": program_name,
        "program_url": program_url,
    }

# Buttons to build/load index
idx_c1, idx_c2 = st.columns([1,1])
with idx_c1:
    build_clicked = st.button("🚀 Build / Rebuild FAISS index", type="primary")
with idx_c2:
    load_clicked = st.button("📦 Load existing index from disk")

if build_clicked:
    docs: List[Dict[str, Any]] = []
    gmeta = global_unit_meta()

    if up_program:
        txt = read_file(up_program) or ""
        docs += make_docs_from_text(text=txt, doc_type="program", file_name=up_program.name, global_meta=gmeta)
    if up_unit:
        txt = read_file(up_unit) or ""
        docs += make_docs_from_text(text=txt, doc_type="unit_page", file_name=up_unit.name, global_meta=gmeta)
    if up_outline:
        txt = read_file(up_outline) or ""
        docs += make_docs_from_text(text=txt, doc_type="outline", file_name=up_outline.name, global_meta=gmeta)
    if up_assess:
        txt = read_file(up_assess) or ""
        docs += make_docs_from_text(text=txt, doc_type="assessment", file_name=up_assess.name, global_meta=gmeta)
    if up_sessions:
        for f in up_sessions:
            txt = read_file(f) or ""
            docs += make_docs_from_text(text=txt, doc_type="session", file_name=f.name, global_meta=gmeta)

    if not docs:
        st.warning("No files uploaded. Please upload at least one .txt file.")
    else:
        rag = FaissRAG()
        rag.add_docs(docs)
        pathlib.Path(STORE_DIR).mkdir(exist_ok=True)
        rag.save(STORE_DIR)
        st.session_state["index_ready"] = True
        st.session_state["memory"] = []  # reset memory
        st.success(f"Indexed {rag.next_id} chunks to `{STORE_DIR}`.")

if load_clicked:
    try:
        rag = FaissRAG.load(STORE_DIR)
        st.session_state["index_ready"] = True
        st.success(f"Loaded index with {rag.next_id} chunks from `{STORE_DIR}`.")
    except Exception as e:
        st.error(f"Failed to load index: {e}")

# -------------------------------
# Chat
# -------------------------------
st.divider()
st.subheader("💬 Chat with the Unit Assistant")

if "index_ready" not in st.session_state or not st.session_state["index_ready"]:
    st.info("Build or load the FAISS index to start chatting.")
else:
    # Load rag each request (keeps state simple)
    rag = FaissRAG.load(STORE_DIR)

    # Init histories
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []  # list of {"role":"user"/"assistant","content":str}
    if "memory" not in st.session_state:
        st.session_state["memory"] = []        # list of {"q":..., "a":...}

    # Render history
    for m in st.session_state["chat_history"]:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    # Quick prompts row (optional helpers)
    qp1, qp2, qp3 = st.columns(3)
    with qp1:
        if st.button("Examples ▸ Assessment & Rubric"):
            st.session_state["prefill"] = "What is the assessment strategy and where can I find the rubric for the K-Means session?"
    with qp2:
        if st.button("Examples ▸ Weekly Topics"):
            st.session_state["prefill"] = "Which topics are covered in Week 3, and what are the learning outcomes?"
    with qp3:
        if st.button("Examples ▸ Deadlines"):
            st.session_state["prefill"] = "When is Assignment 1 due and what sections are required?"

    prefill = st.session_state.pop("prefill", "") if "prefill" in st.session_state else ""
    #user_q = st.chat_input("Ask anything about this unit…", key="chat_input", placeholder=prefill or "e.g., What’s in the outline for sessions on clustering?")
    user_q = st.chat_input(
        key="chat_input",
        placeholder=prefill or "Ask anything about this unit…"
    )
    if user_q:
        # show user message
        st.session_state["chat_history"].append({"role": "user", "content": user_q})
        with st.chat_message("user"):
            st.markdown(user_q)

        # Retrieval
        hits = rag.search(user_q, k=top_k)
        context, source_map = build_sources_block(hits)

        # Build messages
        messages = []
        if include_memory and st.session_state["memory"]:
            mem_parts = [f"Turn {i} - Q: {t['q']}\nA: {t['a']}" for i, t in enumerate(st.session_state["memory"], 1)]
            mem_blob = "\n\n".join(mem_parts)[-4000:]
            messages.append({"role": "user", "content": [{"text": f"MEMORY:\n{mem_blob}"}]})

        messages.extend([
            {"role": "user", "content": [{"text": context[:12000]}]},
            {"role": "user", "content": [{"text": (
                "QUESTION: " + user_q +
                "\n\nAnswer only from CONTEXT. If unknown, say you don't know. "
                "Append source tags like [S1], [S2] next to facts."
            )}]},
        ])

        try:
            answer = bedrock_claude(
                messages,
                system_prompt=SYSTEM_RAG,
                max_tokens=max_tokens,
                temperature=0.2,
                top_p=0.9,
                model_id_override=model_id
            )
        except Exception as e:
            answer = f"⚠️ Bedrock call failed: `{e}`. Check AWS_PROFILE/REGION, permissions, and model ID."

        # Show assistant response
        st.session_state["chat_history"].append({"role": "assistant", "content": answer})
        with st.chat_message("assistant"):
            st.markdown(answer)

            with st.expander("Show sources (retrieved passages)"):
                for s in source_map:
                    m = s["meta"]
                    st.markdown(
                        f"**[{s['tag']}]** "
                        f"doc_type=`{m.get('doc_type','')}` | section=`{m.get('section','')}` | "
                        f"session_id=`{m.get('session_id','')}` | assessment_id=`{m.get('assessment_id','')}` | "
                        f"week=`{m.get('week','')}`  \n"
                        f"Unit: {m.get('unit_name','')} ({m.get('unit_code','')})  \n"
                        f"URL: {m.get('url','') or m.get('unit_url','') or 'N/A'}  \n"
                        f"File: {m.get('file_name','')}"
                    )
                    st.code(m.get("text") or m.get("preview") or "", language="markdown")

        # Update memory
        st.session_state["memory"].append({"q": user_q, "a": answer})

    # Tools row
    c1, c2, c3, c4 = st.columns([1,1,1,1])
    with c1:
        if st.button("🧹 Clear chat"):
            st.session_state["chat_history"] = []
            st.session_state["memory"] = []
            st.experimental_rerun()
    with c2:
        if st.button("💾 Save memory"):
            os.makedirs(STORE_DIR, exist_ok=True)
            with open(os.path.join(STORE_DIR, "chat_memory.json"), "w", encoding="utf-8") as f:
                json.dump(st.session_state["memory"], f, ensure_ascii=False, indent=2)
            st.success("Memory saved to rag_store_vu_mldm/chat_memory.json")
    with c3:
        if st.button("📂 Load memory"):
            try:
                with open(os.path.join(STORE_DIR, "chat_memory.json"), "r", encoding="utf-8") as f:
                    st.session_state["memory"] = json.load(f)
                st.success("Memory loaded.")
            except Exception as e:
                st.error(f"Could not load memory: {e}")
    with c4:
        if st.button("🗄️ Index stats"):
            st.info(f"Chunks in index: {rag.next_id}")

# ------------------------------------------------------------
# End
# ------------------------------------------------------------

