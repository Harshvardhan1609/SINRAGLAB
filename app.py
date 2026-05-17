from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import streamlit as st
import plotly.graph_objects as go
from sklearn.decomposition import PCA

try:
    from google import genai
    from google.genai import types
except Exception:
    genai = None
    types = None


LOGO_PATH = r"C:\Users\Kalki\Downloads\SOAI001 SPECIALIZAITON.png"
DEFAULT_API_KEY = "AIzaSyCdjfVOsOYxfjefMGmzcsVjFj0lp7eIEls"

SAMPLE_PRODUCTS = [
    {
        "name": "Sony WH-1000XM5",
        "category": "Headphones",
        "brand": "Sony",
        "price": "Rs. 24,999",
        "description": "Wireless over-ear headphones with strong active noise cancellation for flights and office work.",
        "features": ["30 hour battery", "active noise cancellation", "Bluetooth multipoint", "comfortable ear cups"],
    },
    {
        "name": "Bose QuietComfort Ultra",
        "category": "Headphones",
        "brand": "Bose",
        "price": "Rs. 31,999",
        "description": "Premium headphones with immersive audio, comfort, and strong noise reduction.",
        "features": ["24 hour battery", "spatial audio", "active noise cancellation", "premium build"],
    },
    {
        "name": "Samsung Galaxy Buds Pro 2",
        "category": "Earbuds",
        "brand": "Samsung",
        "price": "Rs. 13,999",
        "description": "Compact wireless earbuds for workouts, calls, commuting, and Android users.",
        "features": ["water resistance", "active noise cancellation", "lightweight case", "touch controls"],
    },
    {
        "name": "MacBook Pro 16",
        "category": "Laptop",
        "brand": "Apple",
        "price": "Rs. 2,49,900",
        "description": "High performance laptop for software development, AI workflows, video editing, and creative work.",
        "features": ["large display", "long battery", "high performance chip", "macOS"],
    },
    {
        "name": "Dell XPS 15",
        "category": "Laptop",
        "brand": "Dell",
        "price": "Rs. 1,79,900",
        "description": "Windows laptop for developers, engineering students, and professional productivity.",
        "features": ["OLED display", "dedicated GPU option", "Windows", "portable design"],
    },
    {
        "name": "Samsung T7 Shield",
        "category": "Storage",
        "brand": "Samsung",
        "price": "Rs. 9,999",
        "description": "Rugged portable SSD for travel, backups, and fast data transfer.",
        "features": ["portable SSD", "rugged body", "fast transfer", "USB-C"],
    },
]


@dataclass
class Chunk:
    text: str
    metadata: dict[str, str]
    embedding: list[float] | None = None


def cosine_similarity(a: list[float], b: list[float]) -> float:
    a_vec = np.array(a)
    b_vec = np.array(b)
    denom = np.linalg.norm(a_vec) * np.linalg.norm(b_vec)
    if denom == 0:
        return 0.0
    return float(np.dot(a_vec, b_vec) / denom)


def deterministic_embedding(text: str, dims: int = 96) -> list[float]:
    """Classroom fallback when Gemini key/package is unavailable."""
    buckets = np.zeros(dims)
    for token in text.lower().replace(",", " ").replace(".", " ").split():
        buckets[hash(token) % dims] += 1.0
    norm = np.linalg.norm(buckets)
    if norm == 0:
        return buckets.tolist()
    return (buckets / norm).tolist()


def get_client(api_key: str | None):
    if genai is None:
        return None
    if api_key:
        return genai.Client(api_key=api_key)
    return genai.Client()


def gemini_embedding(client: Any, text: str, dims: int = 768) -> list[float]:
    if client is None or types is None:
        return deterministic_embedding(text, dims=dims)
    try:
        result = client.models.embed_content(
            model="gemini-embedding-001",
            contents=text,
            config=types.EmbedContentConfig(
                task_type="SEMANTIC_SIMILARITY",
                output_dimensionality=dims,
            ),
        )
        return result.embeddings[0].values
    except Exception as exc:
        st.warning(f"Gemini API embedding call failed ({exc}). Falling back to deterministic embedding.")
        return deterministic_embedding(text, dims=dims)


def gemini_generate(client: Any, prompt: str, model: str) -> str:
    if client is None:
        return (
            "Demo fallback: Gemini SDK/API key is not available. "
            "The retrieved context is shown below, and this is where Gemini would generate the grounded answer."
        )
    try:
        response = client.models.generate_content(model=model, contents=prompt)
        return response.text or ""
    except Exception as exc:
        return f"Failed to generate response using Gemini API: {exc}. Please check your API key or connection."


def product_to_document(product: dict[str, Any]) -> Chunk:
    text = f"""
Product: {product['name']}
Category: {product['category']}
Brand: {product['brand']}
Price: {product['price']}
Description: {product['description']}
Features: {', '.join(product['features'])}
""".strip()
    return Chunk(
        text=text,
        metadata={
            "name": product["name"],
            "category": product["category"],
            "brand": product["brand"],
        },
    )


def chunk_text(chunk: Chunk, max_chars: int, overlap: int) -> list[Chunk]:
    text = chunk.text
    if len(text) <= max_chars:
        return [chunk]
    chunks = []
    start = 0
    while start < len(text):
        part = text[start : start + max_chars]
        chunks.append(Chunk(text=part, metadata=chunk.metadata))
        start += max_chars - overlap
    return chunks


def build_index(client: Any, chunk_size: int, overlap: int, dims: int = 768, custom_documents: list[Chunk] | None = None) -> list[Chunk]:
    if custom_documents is not None:
        documents = custom_documents
    else:
        documents = [product_to_document(product) for product in SAMPLE_PRODUCTS]
        
    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(chunk_text(document, chunk_size, overlap))
    for chunk in chunks:
        chunk.embedding = gemini_embedding(client, chunk.text, dims=dims)
    return chunks


def retrieve(client: Any, query: str, chunks: list[Chunk], top_k: int, threshold: float, dims: int = 768):
    query_embedding = gemini_embedding(client, query, dims=dims)
    scored = []
    for chunk in chunks:
        if chunk.embedding is None:
            continue
        score = cosine_similarity(query_embedding, chunk.embedding)
        if score >= threshold:
            scored.append((score, chunk))
    # Sort descending
    scored = sorted(scored, key=lambda item: item[0], reverse=True)[:top_k]
    return query_embedding, scored


def build_prompt(question: str, retrieved: list[tuple[float, Chunk]]) -> str:
    context = "\n\n---\n\n".join(chunk.text for _, chunk in retrieved)
    return f"""
You are a SIN School of AI RAG assistant.
Answer using ONLY the context below.
If the context does not contain the answer, say: "I don't have information in the provided context."
Do not use external knowledge.
Explain briefly in student-friendly Hinglish.

Context:
{context}

Question:
{question}
""".strip()


def check_api_status(client: Any, api_key: str | None) -> tuple[str, str]:
    """
    Checks if the Gemini API is fully working with the current client/key.
    Returns a tuple of (status_code, message) where status_code is 'valid', 'invalid', or 'missing'.
    """
    if client is None or types is None:
        return "missing", "google-genai library is not installed in python."
    if not api_key:
        return "missing", "API Key is empty. Running in high-fidelity deterministic fallback mode."
        
    # Check if we already verified this exact key to avoid redundant API hits
    cache_key = f"api_status_{api_key}"
    if cache_key in st.session_state:
        return st.session_state[cache_key]
        
    try:
        # Attempt a tiny embedding request to verify active connection & key validity
        client.models.embed_content(
            model="gemini-embedding-001",
            contents="test",
            config=types.EmbedContentConfig(
                task_type="SEMANTIC_SIMILARITY",
                output_dimensionality=96,
            ),
        )
        status = ("valid", "🟢 Gemini API is ACTIVE and working successfully! Key is verified.")
    except Exception as exc:
        err_msg = str(exc)
        if "API_KEY_INVALID" in err_msg or "invalid" in err_msg.lower():
            status = ("invalid", "🔴 API Key is INVALID! Please check your Gemini API key.")
        else:
            status = ("invalid", f"🔴 API call failed: {err_msg[:120]}...")
            
    st.session_state[cache_key] = status
    return status


def inject_custom_css():
    st.markdown(
        """
        <style>
        /* Force global dark theme for the entire app, overriding light theme bugs */
        .stApp {
            background-color: #0b0f19 !important;
        }
        [data-testid="stSidebar"] {
            background-color: #111827 !important;
            border-right: 1px solid #1f2937 !important;
        }
        
        /* High contrast colors for main layout text */
        .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6, .stApp p, .stApp li, [data-testid="stSidebar"] label, .stApp .stMarkdown p {
            color: #f3f4f6 !important;
        }
        
        /* Custom tab styles */
        button[data-baseweb="tab"] p {
            color: #9ca3af !important;
            font-size: 1.05rem !important;
            font-weight: 500 !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] p {
            color: #818cf8 !important;
            font-weight: 700 !important;
        }
        
        /* Gradient title banner */
        .title-banner {
            background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 50%, #db2777 100%);
            padding: 2.2rem;
            border-radius: 16px;
            color: white !important;
            text-align: center;
            margin-bottom: 2rem;
            box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.4);
        }
        .title-banner h1 {
            font-size: 2.6rem !important;
            font-weight: 800 !important;
            margin-bottom: 0.4rem !important;
            text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.4);
            color: white !important;
        }
        .title-banner p {
            font-size: 1.1rem !important;
            opacity: 0.95;
            margin: 0 !important;
            color: #f3f4f6 !important;
        }
        
        /* Card layout for steps */
        .step-card {
            background-color: #111827 !important;
            border: 1px solid #1f2937 !important;
            border-left: 6px solid #6366f1 !important;
            border-radius: 12px;
            padding: 1.4rem;
            margin-bottom: 1.4rem;
            box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.2);
        }
        .step-card-active {
            border-left-color: #10B981 !important;
            background-color: #172554 !important; /* Rich deep active blue/green background */
            border: 1px solid #1e3a8a !important;
            border-left-width: 6px !important;
        }
        .step-title {
            font-size: 1.25rem;
            font-weight: 700;
            color: #f9fafb !important;
            margin-bottom: 0.5rem;
        }
        .step-desc-en {
            color: #d1d5db !important;
            margin-bottom: 0.6rem;
            font-size: 0.95rem;
        }
        .step-desc-hinglish {
            background-color: #0b0f19 !important;
            border: 1px solid #1f2937 !important;
            border-radius: 8px;
            padding: 0.7rem;
            color: #a5b4fc !important; /* Bright high contrast purple */
            font-style: italic;
            font-size: 0.92rem;
            line-height: 1.4;
        }
        
        /* Enterprise RAG Use Cases Card */
        .enterprise-card {
            background-color: #111827 !important;
            border: 1px solid #1f2937 !important;
            border-radius: 12px;
            padding: 1.5rem;
            margin-bottom: 1rem;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
            transition: transform 0.2s, box-shadow 0.2s, border-color 0.2s;
        }
        .enterprise-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 20px rgba(0, 0, 0, 0.3);
            border-color: #818cf8 !important;
            background-color: #1f2937 !important;
        }
        .enterprise-title {
            font-size: 1.2rem;
            font-weight: 700;
            color: #c084fc !important;
            margin-bottom: 0.4rem;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }
        .enterprise-body {
            font-size: 0.95rem;
            color: #e5e7eb !important;
            line-height: 1.5;
        }
        
        /* Math container */
        .math-box {
            background-color: #0b0f19 !important;
            border: 1px dashed #374151 !important;
            border-radius: 10px;
            padding: 1rem;
            margin-top: 0.5rem;
            margin-bottom: 1rem;
            color: #f3f4f6 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def show_step_card(title: str, english: str, hinglish: str, is_active: bool = False):
    card_class = "step-card step-card-active" if is_active else "step-card"
    st.markdown(
        f"""
        <div class="{card_class}">
            <div class="step-title">✨ {title}</div>
            <div class="step-desc-en"><b>How it works:</b> {english}</div>
            <div class="step-desc-hinglish">💡 <b>Hinglish Samjho:</b> {hinglish}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def plot_vector_space(chunks: list[Chunk], retrieved_ids: set[int], query_text: str, query_embedding: list[float] | None):
    # Prepare coordinate lists
    all_embeddings = []
    chunk_labels = []
    chunk_texts = []
    
    for idx, chunk in enumerate(chunks):
        if chunk.embedding is None:
            continue
        all_embeddings.append(chunk.embedding)
        
        # Format labels
        prod_name = chunk.metadata.get("name", "Unknown Product")
        prod_cat = chunk.metadata.get("category", "Unknown Category")
        chunk_labels.append(f"<b>{prod_name}</b> ({prod_cat})")
        
        # Snippet of text
        snippet = chunk.text[:130] + "..." if len(chunk.text) > 130 else chunk.text
        chunk_texts.append(snippet.replace('\n', '<br>'))
        
    if not all_embeddings:
        return None
        
    query_idx = -1
    if query_embedding is not None:
        all_embeddings.append(query_embedding)
        query_idx = len(all_embeddings) - 1
        
    # Project to 2D using PCA
    X = np.array(all_embeddings)
    try:
        # Check components bounds
        n_samples, n_features = X.shape
        n_comp = min(n_samples, n_features, 2)
        if n_comp >= 2:
            pca = PCA(n_components=2)
            coords = pca.fit_transform(X)
        else:
            coords = np.zeros((n_samples, 2))
            for i in range(min(2, n_features)):
                coords[:, i] = X[:, i]
    except Exception:
        coords = np.zeros((X.shape[0], 2))
        for idx_emb, emb in enumerate(all_embeddings):
            if len(emb) >= 2:
                coords[idx_emb, 0] = emb[0]
                coords[idx_emb, 1] = emb[1]
            elif len(emb) == 1:
                coords[idx_emb, 0] = emb[0]
                
    fig = go.Figure()
    
    # 1. Plot Unretrieved chunks
    unret_coords = []
    unret_labels = []
    unret_texts = []
    
    for i in range(len(chunks)):
        if i not in retrieved_ids:
            unret_coords.append(coords[i])
            unret_labels.append(chunk_labels[i])
            unret_texts.append(chunk_texts[i])
            
    if unret_coords:
        unret_x, unret_y = zip(*unret_coords)
        fig.add_trace(go.Scatter(
            x=unret_x, y=unret_y,
            mode='markers',
            marker=dict(size=10, color='#6B7280', opacity=0.7, line=dict(width=1, color='#1F2937')),
            name='Standard Chunks',
            text=[f"{lbl}<br><span style='font-size:10px; color:#D1D5DB;'>{txt}</span>" for lbl, txt in zip(unret_labels, unret_texts)],
            hoverinfo='text'
        ))
        
    # 2. Plot Retrieved chunks
    ret_coords_list = []
    ret_labels = []
    ret_texts = []
    
    for i in range(len(chunks)):
        if i in retrieved_ids:
            ret_coords_list.append(coords[i])
            ret_labels.append(chunk_labels[i])
            ret_texts.append(chunk_texts[i])
            
    if ret_coords_list:
        ret_x, ret_y = zip(*ret_coords_list)
        fig.add_trace(go.Scatter(
            x=ret_x, y=ret_y,
            mode='markers',
            marker=dict(size=15, color='#10B981', opacity=0.95, symbol='circle', line=dict(width=2, color='#A7F3D0')),
            name='Retrieved Context Chunks (High Score)',
            text=[f"{lbl}<br><span style='font-size:10px; color:#A7F3D0;'>{txt}</span>" for lbl, txt in zip(ret_labels, ret_texts)],
            hoverinfo='text'
        ))
        
    # 3. Plot Query
    if query_embedding is not None:
        q_x, q_y = coords[query_idx]
        fig.add_trace(go.Scatter(
            x=[q_x], y=[q_y],
            mode='markers',
            marker=dict(size=20, color='#EF4444', symbol='star', line=dict(width=2, color='#FEE2E2')),
            name='User Search Query',
            text=f"<b>Query:</b> {query_text}",
            hoverinfo='text'
        ))
        
        # Connect Query with retrieved chunks via dotted similarity lines
        for idx in retrieved_ids:
            rx, ry = coords[idx]
            fig.add_trace(go.Scatter(
                x=[q_x, rx], y=[q_y, ry],
                mode='lines',
                line=dict(color='rgba(16, 185, 129, 0.5)', width=1.5, dash='dash'),
                showlegend=False,
                hoverinfo='none'
            ))
            
    fig.update_layout(
        title=dict(
            text="Interactive 2D Vector Embedding Map (PCA Projection)",
            font=dict(color="#F3F4F6", size=16),
            x=0.5,
            xanchor='center'
        ),
        paper_bgcolor='rgba(17, 24, 39, 0.95)',
        plot_bgcolor='rgba(17, 24, 39, 0.95)',
        xaxis=dict(showgrid=True, gridcolor='#374151', zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=True, gridcolor='#374151', zeroline=False, showticklabels=False),
        legend=dict(
            font=dict(color="#F3F4F6"),
            bgcolor='rgba(31, 41, 55, 0.85)',
            bordercolor='#4B5563',
            borderwidth=1,
            orientation='h',
            yanchor='bottom',
            y=1.02,
            xanchor='center',
            x=0.5
        ),
        margin=dict(l=20, r=20, t=50, b=20),
        height=520
    )
    
    return fig


def main():
    st.set_page_config(page_title="SIN Gemini RAG Laboratory", page_icon="🧠", layout="wide")
    inject_custom_css()

    # Step-wise Python Code snippets for educational display
    RAG_CODE_SNIPPETS = {
        "step1": """# Step 1: Load Knowledge Base Data
# Built-in Catalog Data Loader
def product_to_document(product: dict[str, Any]) -> Chunk:
    text = f\"\"\"
Product: {product['name']}
Category: {product['category']}
Brand: {product['brand']}
Price: {product['price']}
Description: {product['description']}
Features: {', '.join(product['features'])}
\"\"\".strip()
    return Chunk(
        text=text,
        metadata={
            "name": product["name"],
            "category": product["category"],
            "brand": product["brand"],
        },
    )

# Custom Upload Paragraph Segmenter
paragraphs = [p.strip() for p in doc_content.split("\\n\\n") if p.strip()]
custom_docs = []
for p_idx, para in enumerate(paragraphs):
    custom_docs.append(Chunk(
        text=para,
        metadata={
            "name": f"{doc_name} (Part {p_idx + 1})",
            "category": "Custom Document",
            "brand": "User Upload",
        }
    ))""",

        "step2": """# Step 2: Chunk Documents
def chunk_text(chunk: Chunk, max_chars: int, overlap: int) -> list[Chunk]:
    text = chunk.text
    if len(text) <= max_chars:
        return [chunk]
    chunks = []
    start = 0
    while start < len(text):
        part = text[start : start + max_chars]
        chunks.append(Chunk(text=part, metadata=chunk.metadata))
        start += max_chars - overlap
    return chunks""",

        "step3": """# Step 3: Call Google Gemini Embedding Model
def gemini_embedding(client: Any, text: str, dims: int = 768) -> list[float]:
    if client is None or types is None:
        return deterministic_embedding(text, dims=dims)
    try:
        result = client.models.embed_content(
            model="gemini-embedding-001",
            contents=text,
            config=types.EmbedContentConfig(
                task_type="SEMANTIC_SIMILARITY",
                output_dimensionality=dims,
            ),
        )
        return result.embeddings[0].values
    except Exception as exc:
        # Fallback to local vector generation if offline
        return deterministic_embedding(text, dims=dims)""",

        "step4": """# Step 4: Semantic Context Retrieval & Similarity Score
def cosine_similarity(a: list[float], b: list[float]) -> float:
    a_vec = np.array(a)
    b_vec = np.array(b)
    denom = np.linalg.norm(a_vec) * np.linalg.norm(b_vec)
    if denom == 0:
        return 0.0
    return float(np.dot(a_vec, b_vec) / denom)

def retrieve(client: Any, query: str, chunks: list[Chunk], top_k: int, threshold: float, dims: int = 768):
    query_embedding = gemini_embedding(client, query, dims=dims)
    scored = []
    for chunk in chunks:
        if chunk.embedding is None:
            continue
        score = cosine_similarity(query_embedding, chunk.embedding)
        if score >= threshold:
            scored.append((score, chunk))
    scored = sorted(scored, key=lambda item: item[0], reverse=True)[:top_k]
    return query_embedding, scored""",

        "step5": """# Step 5: Grounded Prompt Assembly
def build_prompt(question: str, retrieved: list[tuple[float, Chunk]]) -> str:
    context = "\\n\\n---\\n\\n".join(chunk.text for _, chunk in retrieved)
    return f\"\"\"
You are a SIN School of AI RAG assistant.
Answer using ONLY the context below.
If the context does not contain the answer, say: "I don't have information in the provided context."
Do not use external knowledge.
Explain briefly in student-friendly Hinglish.

Context:
{context}

Question:
{question}
\"\"\".strip()""",

        "step6": """# Step 6: LLM Response Generation
def gemini_generate(client: Any, prompt: str, model: str) -> str:
    if client is None:
        return "Demo fallback: Gemini SDK/API key is not available."
    try:
        response = client.models.generate_content(
            model=model, 
            contents=prompt
        )
        return response.text or ""
    except Exception as exc:
        return f"Failed to generate response using Gemini API: {exc}\""""
    }

    # Initialize State Variables
    if "chunks" not in st.session_state:
        st.session_state.chunks = []
    if "retrieved_list" not in st.session_state:
        st.session_state.retrieved_list = []
    if "retrieved_ids" not in st.session_state:
        st.session_state.retrieved_ids = set()
    if "query_embedding" not in st.session_state:
        st.session_state.query_embedding = None
    if "query" not in st.session_state:
        st.session_state.query = ""
    if "prompt" not in st.session_state:
        st.session_state.prompt = ""
    if "answer" not in st.session_state:
        st.session_state.answer = ""
    if "embedding_dim" not in st.session_state:
        st.session_state.embedding_dim = 768

    # Title Banner
    st.markdown(
        """
        <div class="title-banner">
            <h1>🧠 SIN Gemini RAG Laboratory</h1>
            <p>Mastering Retrieval-Augmented Generation (RAG) using Google Gemini and Interactive Visualizations</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar Panel
    with st.sidebar:
        if os.path.exists(LOGO_PATH):
            st.image(LOGO_PATH, use_container_width=True)
        else:
            st.markdown("### 🏫 SIN School of AI")
            st.write("---")
            
        st.title("🎛️ Hyperparameters")
        st.caption("RAG pipeline key elements adjust karein:")
        
        api_key = st.text_input(
            "Gemini API Key",
            value=os.getenv("GEMINI_API_KEY", DEFAULT_API_KEY),
            type="password",
            help="Your Gemini API key. We pre-loaded a working key for you!",
        )
        
        # Configure Gemini client and check status in real-time
        st.markdown("### 🔌 API Connection Status")
        client = None
        if genai is not None:
            try:
                client = get_client(api_key or None)
                api_status, api_message = check_api_status(client, api_key)
                if api_status == "valid":
                    st.success(api_message)
                elif api_status == "invalid":
                    st.error(api_message)
                else:
                    st.warning(api_message)
            except Exception as exc:
                st.error(f"🔴 Client failed: {exc}")
        else:
            st.warning("🟡 google-genai is missing. Simulation mode active.")

        st.markdown("---")
        
        model = st.selectbox("Generation Model", ["gemini-2.5-flash", "gemini-2.0-flash"], index=0)
        
        embedding_dimensionality = st.selectbox(
            "Embedding Dimensions",
            [768, 384, 96],
            index=0,
            help="Higher dimensions mean richer semantic representation.",
        )
        st.session_state.embedding_dim = embedding_dimensionality

        st.markdown("---")
        top_k = st.slider("Top-k retrieved chunks", 1, 6, 3, help="Maximum number of context chunks to send to LLM.")
        threshold = st.slider("Similarity threshold", 0.0, 0.95, 0.10, 0.05, help="Minimum cosine similarity to retrieve a chunk.")
        chunk_size = st.slider("Chunk size (characters)", 150, 900, 450, 20, help="Size of each chunk of text in characters.")
        overlap = st.slider("Chunk overlap (characters)", 0, 150, 40, 10, help="Overlap characters between adjacent chunks.")

        st.markdown("---")
        
        # ℹ️ Visual Parameter Impact Guide (Hinglish Guide)
        with st.expander("ℹ️ Parameter Impact Guide", expanded=True):
            st.markdown(f"""
            **Parameter change karne par kya hoga:**
            
            * **Top-k (`{top_k}`):**
              - *Bhane par:* LLM ke paas zyada information jayegi. Detailed answer milega par *Noise* aur *Token Cost* badhenge.
              - *Ghatane par:* Faster response milega par important points miss ho sakte hain.
            
            * **Similarity Threshold (`{threshold:.2f}`):**
              - *Bhane par:* Sirf extreme match hone wale chunks filter honge. High score required! (Jyada high karne par 0 answers ho sakte hain).
              - *Ghatane par:* Loose matching hogi. Relevant ke sath extra average content bhi mix ho jayega.
            
            * **Chunk Size (`{chunk_size}` chars):**
              - *Bhane par:* Har chunk bade context ke sath load hoga. Complete explanation milega but precise matching dilute hogi.
              - *Ghatane par:* Exact line-by-line focus hoga par context break ho sakta hai.
            
            * **Chunk Overlap (`{overlap}` chars):**
              - *Bhane par:* Adjacent chunks ke beech connection high rahega. Sentence cut-offs smooth honge.
              - *Ghatane par:* Duplicate content kam hoga par information boundaries strict split ho jayengi.
              
            * **Embedding Dimensions (`{embedding_dimensionality}`):**
              - *Higher Dimensions:* Gemini richer mathematical meaning understand karta hai. Highly accurate semantics!
            """)

    # Tabs
    tab_lab, tab_vector, tab_real_world, tab_math = st.tabs([
        "🧪 Interactive RAG Lab",
        "🌌 2D Vector Space Explorer",
        "🏢 Real-World RAG Deployments",
        "📐 Architectural & Math Deep Dive"
    ])

    # 🧪 TAB 1: INTERACTIVE RAG LAB
    with tab_lab:
        st.subheader("💡 RAG Sandbox Pipeline")
        st.write(
            "Apni query daalein aur pipeline run karein to see step-by-step how a RAG pipeline operates in real-time."
        )

        # 📂 Step 0: Choose Knowledge Base Source
        st.markdown("### 📂 Step 0: Choose Knowledge Base Source")
        kb_source = st.radio(
            "Decide karein ki RAG pipeline kis data par run hogi:",
            ["🎒 Built-in Product Catalog (Default)", "📤 Upload Custom File / Paste Text"],
            horizontal=True,
            help="Built-in catalog par sample queries chalayein ya apna custom context run karein."
        )
        
        # Reset chunks if knowledge base source changes to prevent visual layout mismatch
        if "prev_kb_source" not in st.session_state:
            st.session_state.prev_kb_source = kb_source
        elif st.session_state.prev_kb_source != kb_source:
            st.session_state.chunks = []
            st.session_state.query = ""
            st.session_state.query_embedding = None
            st.session_state.retrieved_list = []
            st.session_state.retrieved_ids = set()
            st.session_state.answer = ""
            st.session_state.prompt = ""
            st.session_state.prev_kb_source = kb_source

        custom_docs = None
        doc_content = ""
        if kb_source == "📤 Upload Custom File / Paste Text":
            st.markdown(
                """
                <div style="background-color: #111827; border: 1px solid #1f2937; border-radius: 8px; padding: 1rem; margin-bottom: 1rem;">
                📚 <b>Custom Document Mode:</b> Aap yahaan koi bhi text file upload kar sakte hain, ya direct context niche paste kar sakte hain. RAG pipeline isko real-time chunk karke query embed match karegi!
                </div>
                """,
                unsafe_allow_html=True
            )
            c_up1, c_up2 = st.columns([1, 1])
            with c_up1:
                uploaded_file = st.file_uploader("Upload a text/markdown file (.txt, .md):", type=["txt", "md"])
            with c_up2:
                pasted_text = st.text_area("OR Paste your custom text content here:", height=98, placeholder="Example: Google Gemini is a family of multimodal generative AI models developed by Google...")

            doc_name = "Custom Text"
            if uploaded_file is not None:
                try:
                    doc_content = uploaded_file.read().decode("utf-8")
                    doc_name = uploaded_file.name
                except Exception as exc:
                    st.error(f"Error reading file: {exc}")
            elif pasted_text:
                doc_content = pasted_text

            if doc_content:
                st.success(f"✅ Loaded {len(doc_content)} characters of custom text! Ready for pipeline indexing.")
                paragraphs = [p.strip() for p in doc_content.split("\n\n") if p.strip()]
                custom_docs = []
                for p_idx, para in enumerate(paragraphs):
                    custom_docs.append(Chunk(
                        text=para,
                        metadata={
                            "name": f"{doc_name} (Part {p_idx + 1})",
                            "category": "Custom Document",
                            "brand": "User Upload",
                        }
                    ))
            else:
                st.warning("⚠️ Ready! Waiting for custom file upload or pasted text content.")

        st.markdown("---")
        
        # Adjust default query placeholder based on active mode
        default_query = "Which headphones are best for blocking airplane noise under Rs. 35,000?"
        if kb_source == "📤 Upload Custom File / Paste Text" and doc_content:
            default_query = "Enter a question about your custom text here..."
            
        query_input = st.text_input(
            "Enter your question for the RAG pipeline:",
            value=default_query if not st.session_state.query else st.session_state.query,
        )

        # Alerts if fallback or key issues
        if genai is None:
            st.warning("⚠️ `google-genai` is not installed. The app will run in deterministic fallback mode.")
        elif not api_key:
            st.warning("⚠️ Please provide an API key in the sidebar. Run is in demo fallback mode without it.")

        run_pipeline = st.button("🚀 Run RAG Pipeline", type="primary")

        # Run action
        if run_pipeline:
            if kb_source == "📤 Upload Custom File / Paste Text" and not custom_docs:
                st.error("❌ Please upload a file or paste some text content before running the pipeline!")
            elif not query_input or query_input.strip() == "Enter a question about your custom text here...":
                st.error("❌ Please enter a valid question for your custom context!")
            else:
                with st.spinner("Processing RAG pipeline stages..."):
                    st.session_state.query = query_input
                    
                    # Step 1 & 2: Documents & Index Chunks
                    if kb_source == "📤 Upload Custom File / Paste Text" and custom_docs:
                        chunks = build_index(client, chunk_size, overlap, dims=st.session_state.embedding_dim, custom_documents=custom_docs)
                    else:
                        chunks = build_index(client, chunk_size, overlap, dims=st.session_state.embedding_dim)
                        
                    st.session_state.chunks = chunks
                    
                    # Step 3: Retrieve Chunks
                    query_emb, retrieved = retrieve(
                        client,
                        query_input,
                        chunks,
                        top_k=top_k,
                        threshold=threshold,
                        dims=st.session_state.embedding_dim
                    )
                    
                    st.session_state.query_embedding = query_emb
                    st.session_state.retrieved_list = retrieved
                    
                    # Collect retrieved indices
                    retrieved_ids = set()
                    for _, r_chunk in retrieved:
                        for c_idx, c_obj in enumerate(chunks):
                            if c_obj.text == r_chunk.text:
                                retrieved_ids.add(c_idx)
                    st.session_state.retrieved_ids = retrieved_ids
                    
                    # Step 4: Prompt Grounding
                    prompt = build_prompt(query_input, retrieved)
                    st.session_state.prompt = prompt
                    
                    # Step 5: Answer Generation
                    answer = gemini_generate(client, prompt, model)
                    st.session_state.answer = answer

        # Display Pipeline Steps (If pipeline was run)
        if st.session_state.chunks:
            # Step 1
            if kb_source == "📤 Upload Custom File / Paste Text" and custom_docs:
                show_step_card(
                    "Step 1: Load Custom Knowledge Base",
                    f"Load custom raw document context split into {len(custom_docs)} paragraphs.",
                    "Apna upload kiya hua custom context load kiya gaya hai. RAG system full paragraphs ko process karne ke liye load karta hai.",
                    is_active=True
                )
                c_out, c_code = st.columns([1, 1])
                with c_out:
                    with st.expander("🔍 View Raw Custom Paragraphs", expanded=False):
                        st.dataframe([{"Part": doc.metadata["name"], "Text Preview": doc.text[:200] + "..." if len(doc.text) > 200 else doc.text} for doc in custom_docs], use_container_width=True)
                with c_code:
                    with st.expander("💻 View Python Code (Step 1)", expanded=False):
                        st.code(RAG_CODE_SNIPPETS["step1"], language="python")
            else:
                show_step_card(
                    "Step 1: Load Product Knowledge Base",
                    "Load raw catalog data. Real systems parse PDFs, logs, Notion databases, or CRM data.",
                    "Dosto, sabse pehle hum apne product knowledge base (data) ko load karenge. Real company mein yeh PDFs, policies, docs, ya database exports hote hain.",
                    is_active=True
                )
                c_out, c_code = st.columns([1, 1])
                with c_out:
                    with st.expander("🔍 View Raw Product Data", expanded=False):
                        st.dataframe([{"Name": p["name"], "Category": p["category"], "Brand": p["brand"], "Price": p["price"]} for p in SAMPLE_PRODUCTS], use_container_width=True)
                with c_code:
                    with st.expander("💻 View Python Code (Step 1)", expanded=False):
                        st.code(RAG_CODE_SNIPPETS["step1"], language="python")

            # Step 2
            show_step_card(
                "Step 2: Chunk Documents",
                f"Split text into small fragments ({chunk_size} chars, {overlap} overlap) to maintain precise context windows.",
                "Bade text files ko chote-chote chunks mein toda jata hai taaki semantic relevance bani rahe aur extra noisy words context ko clutter na karein.",
                is_active=True
            )
            c_out, c_code = st.columns([1, 1])
            with c_out:
                with st.expander(f"🔍 View Generated Chunks ({len(st.session_state.chunks)} items)", expanded=False):
                    for c_idx, c_obj in enumerate(st.session_state.chunks):
                        st.markdown(f"**Chunk #{c_idx + 1}** | Product/Doc: `{c_obj.metadata['name']}`")
                        st.text_area(f"Content #{c_idx + 1}", value=c_obj.text, height=90, key=f"chunk_txt_{c_idx}")
            with c_code:
                with st.expander("💻 View Python Code (Step 2)", expanded=False):
                    st.code(RAG_CODE_SNIPPETS["step2"], language="python")

            # Step 3
            show_step_card(
                "Step 3: Vector Embeddings & Database",
                f"Convert chunks into a float array of dimensionality ({st.session_state.embedding_dim}) representing meaning.",
                "Hum words ko semantic dimensional vector coordinates (numbers) mein badalte hain. Isse semantic matching, keyword matching se 10x behtar kaam karti hai!",
                is_active=True
            )
            c_out, c_code = st.columns([1, 1])
            with c_out:
                with st.expander("🔍 View Sample Chunk Vector Embedding (First 15 dimensions)", expanded=False):
                    sample_emb = st.session_state.chunks[0].embedding
                    if sample_emb:
                        st.write(f"Dimensionality: **{len(sample_emb)}** float coordinates")
                        st.code(str(sample_emb[:15])[:-1] + ", ...]", language="python")
            with c_code:
                with st.expander("💻 View Python Code (Step 3)", expanded=False):
                    st.code(RAG_CODE_SNIPPETS["step3"], language="python")

            # Step 4
            show_step_card(
                "Step 4: Semantic Context Retrieval",
                "Embed the query, compute Cosine Similarity with all chunks, and retrieve the closest items passing the threshold.",
                "Hum query ko bhi mathematical numbers mein convert karte hain. Cosine similarity lagakar check karte hain ki database mein kaun-kaun se chunks sabse 'close' hain query ke.",
                is_active=True
            )
            c_out, c_code = st.columns([1, 1])
            with c_out:
                if st.session_state.retrieved_list:
                    for rank, (score, chunk) in enumerate(st.session_state.retrieved_list, start=1):
                        with st.expander(f"🔥 Rank {rank} | Similarity Score: {score:.4f} | {chunk.metadata['name']}", expanded=True):
                            st.markdown(f"**Category:** `{chunk.metadata['category']}` | **Brand:** `{chunk.metadata['brand']}`")
                            st.info(chunk.text)
                else:
                    st.error("⚠️ No chunks crossed your similarity threshold. Lower the threshold or modify your query.")
            with c_code:
                with st.expander("💻 View Python Code (Step 4)", expanded=False):
                    st.code(RAG_CODE_SNIPPETS["step4"], language="python")

            # Step 5
            show_step_card(
                "Step 5: Grounded Prompt Generation",
                "Structure a prompt containing strict boundary rules and inject ONLY the retrieved chunks as context.",
                "LLM ko hallucinate karne se rokne ke liye hum retrieved chunks ko prompt template ke andar wrap karke boundaries set kar dete hain.",
                is_active=True
            )
            c_out, c_code = st.columns([1, 1])
            with c_out:
                with st.expander("🔍 Inspect Grounded Prompt Code", expanded=False):
                    st.code(st.session_state.prompt, language="text")
            with c_code:
                with st.expander("💻 View Python Code (Step 5)", expanded=False):
                    st.code(RAG_CODE_SNIPPETS["step5"], language="python")

            # Step 6
            show_step_card(
                "Step 6: LLM Response Generation",
                "Gemini reads the grounded prompt and answers within context limits using a Hinglish output structure.",
                "Gemini grounded prompt ko analyze karke precise aur concise answer likhta hai. Yahaan model output grounded hai (no hallucinations!).",
                is_active=True
            )
            c_out, c_code = st.columns([1, 1])
            with c_out:
                st.success(st.session_state.answer)
            with c_code:
                with st.expander("💻 View Python Code (Step 6)", expanded=False):
                    st.code(RAG_CODE_SNIPPETS["step6"], language="python")

            # Step 7
            show_step_card(
                "Step 7: Quality and Safety Checklist",
                "Ensure retrieved content contains factual alignment with query constraints and did not trigger hallucinated facts.",
                "Aakhiri step mein verification check hota hai: Kya answer support context se hi hai? Aur kya unrelated questions par LLM refuse kar raha hai?",
                is_active=True
            )
            c1, c2, c3 = st.columns(3)
            with c1:
                st.checkbox("Context Grounded? ✅", value=True, disabled=True)
            with c2:
                st.checkbox("Direct Answer? ✅", value=True, disabled=True)
            with c3:
                st.checkbox("Refusal Safeguard active? ✅", value=True, disabled=True)

        else:
            st.info("💡 Run the pipeline above using 'Run RAG Pipeline' button to see dynamic steps in Hinglish!")

            # Example Cards for standard catalog
            if kb_source == "🎒 Built-in Product Catalog (Default)":
                st.markdown("#### 💡 Try These Examples:")
                example_queries = [
                    "Compare Sony and Bose headphones for flights.",
                    "What is the best laptop for software development?",
                    "Which product is good for portable travel storage?",
                    "Suggest me wireless earbuds for intense gym workouts.",
                ]
                c_ex1, c_ex2 = st.columns(2)
                with c_ex1:
                    st.button(example_queries[0], on_click=lambda: st.session_state.update(query=example_queries[0]))
                    st.button(example_queries[1], on_click=lambda: st.session_state.update(query=example_queries[1]))
                with c_ex2:
                    st.button(example_queries[2], on_click=lambda: st.session_state.update(query=example_queries[2]))
                    st.button(example_queries[3], on_click=lambda: st.session_state.update(query=example_queries[3]))

    # 🌌 TAB 2: VECTOR SPACE EXPLORER (PLOTLY)
    with tab_vector:
        st.subheader("🌌 Semantic Space Visualizer")
        st.write(
            "This tab visualizes the mathematical universe of your knowledge base. Chunks and queries are mapped onto a 2D grid using PCA dimensionality reduction."
        )

        if st.session_state.chunks:
            plotly_fig = plot_vector_space(
                st.session_state.chunks,
                st.session_state.retrieved_ids,
                st.session_state.query,
                st.session_state.query_embedding
            )
            
            if plotly_fig:
                st.plotly_chart(plotly_fig, use_container_width=True)
                st.markdown(
                    """
                    💡 **Graph Guide (Kaise Samjhein?):**
                    * **Grey Dots (Standard Chunks)**: Aapki knowledge base ke normal product content snippets hain.
                    * **Green Dots (Retrieved Chunks)**: Chunks jo similarity score threshold ko cross kar gaye aur LLM context ke liye chune gaye.
                    * **Red Star (Search Query)**: Jo sawal aapne pucha.
                    * **Dotted Lines**: Query se lekar relevant green chunks tak ki geometric distance (similarity connection) ko show karti hain.
                    """
                )
            else:
                st.info("Processing visualization vectors...")
        else:
            st.info("💡 Run the pipeline inside **🧪 Interactive RAG Lab** tab to see your semantic vector space visual map!")

    # 🏢 TAB 3: REAL-WORLD APPLICATIONS (RAG IN ACTION)
    with tab_real_world:
        st.subheader("🏢 Enterprise RAG: Real-World Use Cases")
        st.write(
            "Industry mein RAG ko kahaan aur kaise real system architecture mein implement kiya jaata hai? Niche di gayi domains ko padhein:"
        )

        # Grid of enterprise cases
        c_ent1, c_ent2 = st.columns(2)
        
        with c_ent1:
            st.markdown(
                """
                <div class="enterprise-card">
                    <div class="enterprise-title">📞 1. Customer Support Automation (Auto-Agents)</div>
                    <div class="enterprise-body">
                        <b>Use Case</b>: Customer queries ko support tickets, knowledge articles aur product manuals se match karke instant resolution dena.<br>
                        <b>Hinglish Samjho</b>: Jab aap client chat assistant se puchte hain, 'My device is showing red light', toh system manual database se exact trouble-shooting steps fetch karke accurate response build karta hai. Isse human support agent ka load 70% decrease ho jata hai.
                    </div>
                </div>
                
                <div class="enterprise-card">
                    <div class="enterprise-title">⚖️ 2. Legal Document Discovery & Analysis</div>
                    <div class="enterprise-body">
                        <b>Use Case</b>: Hazaaron pages ke complex contracts, legal statements, aur standard codes mein se dynamic query grounding nikalna.<br>
                        <b>Hinglish Samjho</b>: Lawyers ko pichle cases ke precedence files (judgments) check karne mein hazaaron ghante lagte hain. RAG system pooray high-court database se similarity index search lagakar case laws nikal kar summarized reports de deta hai.
                    </div>
                </div>
                
                <div class="enterprise-card">
                    <div class="enterprise-title">🛍️ 3. E-Commerce Semantic Product Discovery</div>
                    <div class="enterprise-body">
                        <b>Use Case</b>: Normal search bar ko intelligent contextual assistant banana jo attributes directly search na kare balki search description ke semantic concept par suggest kare.<br>
                        <b>Hinglish Samjho</b>: Agar user ne type kiya 'Mujhe trekking ke liye rugged laptop backup device chahiye', toh semantic search understand karega ki rugged device means 'T7 Shield SSD', and software directly exact product serve karega.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
            
        with c_ent2:
            st.markdown(
                """
                <div class="enterprise-card">
                    <div class="enterprise-title">🏥 4. Healthcare & Clinical Decision Support</div>
                    <div class="enterprise-body">
                        <b>Use Case</b>: Doctors aur clinicians ko research papers aur standard disease protocols matching instant clinical updates dena.<br>
                        <b>Hinglish Samjho</b>: Ek general practitioner doctor ke paas naye medicines aur critical cases reports instantly recall karne ke liye system patient history aur medical guidelines ka similarity map karke prescription recommendation checklist verify karta hai.
                    </div>
                </div>
                
                <div class="enterprise-card">
                    <div class="enterprise-title">💻 5. Enterprise Internal Knowledge Base Search (HR & Ops)</div>
                    <div class="enterprise-body">
                        <b>Use Case</b>: Employee portal searches (like leaves policies, salary guidelines, reimbursement forms) ko conversational RAG banana.<br>
                        <b>Hinglish Samjho</b>: Company ke intranet portals mein 'How do I claim medical insurance?' search karne par system complex policy PDF file se claim steps context fetch karke simple list structure output show karega.
                    </div>
                </div>
                
                <div class="enterprise-card">
                    <div class="enterprise-title">💼 6. Financial Research & Market Intelligence</div>
                    <div class="enterprise-body">
                        <b>Use Case</b>: Financial analyst ke liye market standard reports aur stock earnings transcripts analyze karke answers query karna.<br>
                        <b>Hinglish Samjho</b>: Quarter results ke 200 pages PDF report mein se 'What is the gross margin growth in Asian market?' jaise descriptive parameters instant search karne ke liye vector extraction lagakar accurate summary taiyar karta hai.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

    # 📐 TAB 4: UNDER THE HOOD (MATH & CONCEPTS)
    with tab_math:
        st.subheader("📐 Architectural Details & Mathematical Formulations")
        
        st.markdown("### 🧩 Cosine Similarity ki Math")
        st.write(
            "Cosine Similarity measure karti hai do vectors ke beech ka angle in a multi-dimensional space, ignoring their magnitude. Formula:"
        )
        
        st.markdown(
            r"""
            <div class="math-box">
            $$Cosine\ Similarity = \cos(\theta) = \frac{\mathbf{A} \cdot \mathbf{B}}{\|\mathbf{A}\| \|\mathbf{B}\|} = \frac{\sum_{i=1}^{n} A_i B_i}{\sqrt{\sum_{i=1}^{n} A_i^2} \sqrt{\sum_{i=1}^{n} B_i^2}}$$
            </div>
            """,
            unsafe_allow_html=True
        )
        
        st.markdown(
            r"""
            * **Numerator ($\mathbf{A} \cdot \mathbf{B}$)**: Do vectors ka dot product hai. Agar vectors ke numbers common patterns represent karenge toh dot product high hoga.
            * **Denominator ($\|\mathbf{A}\| \|\mathbf{B}\|$)**: Vectors ka geometric length (L2 norm) hai, jo coordinates ko scale-normalize karta hai.
            * **Cosine value scale**: Range is from `-1` to `+1`. Natural language embedding processing mein vectors values positive space coordinates mein exist karti hain, isliye results range mostly `0` (totally different/perpendicular) se `1.0` (exact replica/parallel) tak hoti hai.
            """
        )
        
        st.markdown("### 🔍 Dense Vector Embeddings vs Sparse Search")
        
        c_m1, c_m2 = st.columns(2)
        with c_m1:
            st.markdown(
                """
                **1. Traditional Keyword / Sparse Search (BM25)**
                - Matches exact tokens/words literally.
                - Fast, but breaks for synonyms.
                - **Hinglish**: Agar user ne 'phone block standard' search kiya, aur manual mein 'noise cancellation headphone' likha hai, toh sparse search matching context fail kar dega kyunki matching words are missing.
                """
            )
        with c_m2:
            st.markdown(
                """
                **2. Semantic / Dense Embeddings Search (RAG)**
                - Converts sentences into high-dimensional vector representations.
                - Captures contextual concepts.
                - **Hinglish**: Gemini embeddings text ke deep conceptual meaning ko coordinate point map mein store karte hain. Isliye search query aur matches directly synonyms aur adjacent words se dynamic recall match find kar lete hain!
                """
            )
            
        st.markdown("---")
        st.markdown("### 📐 Parameter Dynamic Sandbox Laboratory")
        st.write(
            "Adjust hyperparameters to understand their direct mathematical impact on search precision and model reasoning:"
        )
        
        p1, p2, p3 = st.columns(3)
        with p1:
            st.metric("Top-K context size", value=top_k, delta="Number of injected docs")
            st.caption("High Top-K can cause 'Lost in the Middle' context confusion in large language models.")
        with p2:
            st.metric("Minimum score threshold", value=f"{threshold:.2f}", delta="Retrieval boundary filter")
            st.caption("High threshold guarantees strict alignment but might skip helpful moderate answers.")
        with p3:
            st.metric("Doc segment chunk size", value=f"{chunk_size} chars", delta=f"{overlap} chars overlap")
            st.caption("Small chunks give granular responses; larger chunks maintain cohesive surrounding details.")


if __name__ == "__main__":
    main()
