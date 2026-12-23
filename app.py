"""
DocuChat — Premium AI PDF Assistant
Modern ChatGPT-inspired SaaS interface powered by Streamlit, Google Gemini, and ChromaDB.
"""

from __future__ import annotations

import html
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Iterator, Optional

import streamlit as st
from dotenv import load_dotenv

from rag_engine import (
    DEFAULT_CHAT_MODEL,
    PDFVectorStore,
    compute_file_hash,
    format_chat_markdown,
    stream_answer,
)

# ---------------------------------------------------------------------------
# Automatic environment loading (works from any working directory)
# ---------------------------------------------------------------------------
ENV_FILE = Path(__file__).resolve().parent / ".env"
PLACEHOLDER_API_KEY = "your-gemini-api-key-here"
if ENV_FILE.exists():
    load_dotenv(dotenv_path=ENV_FILE, override=True)

# Fixed sensible RAG defaults (kept hidden from end users for a clean SaaS UX)
CHAT_MODEL = DEFAULT_CHAT_MODEL
RETRIEVAL_TOP_K = 4
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

st.set_page_config(
    page_title="DocuChat — Your Documents, Your AI Assistant",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Premium Purple · Blue · White Design System
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    :root {
        --brand-purple: #6D28D9;
        --brand-violet: #7C3AED;
        --brand-indigo: #4F46E5;
        --brand-blue: #2563EB;
        --brand-sky: #3B82F6;
        --grad-brand: linear-gradient(135deg, #6D28D9 0%, #4F46E5 52%, #2563EB 100%);
        --grad-brand-hover: linear-gradient(135deg, #5B21B6 0%, #4338CA 52%, #1D4ED8 100%);
        --grad-soft: linear-gradient(135deg, rgba(109, 40, 217, 0.08) 0%, rgba(37, 99, 235, 0.08) 100%);
        --ink-primary: #0F172A;
        --ink-secondary: #475569;
        --ink-muted: #64748B;
        --surface-white: #FFFFFF;
        --surface-glass: rgba(255, 255, 255, 0.84);
        --border-subtle: rgba(99, 102, 241, 0.14);
        --border-strong: rgba(99, 102, 241, 0.30);
        --shadow-sm: 0 2px 10px rgba(79, 70, 229, 0.06);
        --shadow-md: 0 10px 30px rgba(79, 70, 229, 0.10);
        --shadow-lg: 0 18px 46px rgba(79, 70, 229, 0.14);
    }

    /* Typography & smooth ambient gradient canvas */
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    }

    .stApp {
        background:
            radial-gradient(ellipse 80% 55% at 15% -5%, rgba(124, 58, 237, 0.14), transparent 60%),
            radial-gradient(ellipse 65% 50% at 88% 4%, rgba(37, 99, 235, 0.13), transparent 58%),
            radial-gradient(ellipse 70% 55% at 50% 105%, rgba(99, 102, 241, 0.10), transparent 60%),
            linear-gradient(180deg, #F8F7FF 0%, #F4F7FF 52%, #FFFFFF 100%);
        color: var(--ink-primary);
    }

    /* Hide Streamlit developer toolbar controls while keeping sidebar toggle usable */
    #MainMenu { display: none !important; }
    footer { display: none !important; }
    [data-testid="stDecoration"] { display: none !important; }
    [data-testid="stToolbarActions"] { display: none !important; }
    [data-testid="stAppDeployButton"] { display: none !important; }
    .stDeployButton { display: none !important; }
    [data-testid="stStatusWidget"] { display: none !important; }
    div[data-testid="stHeaderActionElements"] { display: none !important; }
    header[data-testid="stHeader"] {
        background: transparent !important;
        box-shadow: none !important;
    }

    /* Keep sidebar reopen toggle sleek and subtle */
    [data-testid="stExpandSidebarButton"],
    [data-testid="collapsedControl"] button {
        background: rgba(255, 255, 255, 0.9) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 12px !important;
        box-shadow: var(--shadow-sm) !important;
        color: var(--brand-indigo) !important;
        transition: all 0.2s ease !important;
    }
    [data-testid="stExpandSidebarButton"]:hover,
    [data-testid="collapsedControl"] button:hover {
        border-color: var(--border-strong) !important;
        transform: translateY(-1px);
    }

    /* Main container width & spacing */
    .block-container {
        max-width: 900px !important;
        padding-top: 2.2rem !important;
        padding-bottom: 6.5rem !important;
        padding-left: 1.5rem !important;
        padding-right: 1.5rem !important;
    }

    /* ------------------------------------------------------------------
       Modern Sidebar
       ------------------------------------------------------------------ */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(255, 255, 255, 0.96) 0%, rgba(246, 247, 255, 0.97) 100%) !important;
        border-right: 1px solid var(--border-subtle) !important;
        box-shadow: 4px 0 28px rgba(79, 70, 229, 0.05);
    }
    section[data-testid="stSidebar"] > div:first-child {
        padding-top: 1.15rem !important;
        padding-left: 0.95rem !important;
        padding-right: 0.95rem !important;
    }

    .sb-brand {
        display: flex;
        align-items: center;
        gap: 0.72rem;
        padding: 0.2rem 0.15rem 0.95rem 0.15rem;
    }
    .sb-logo {
        width: 38px;
        height: 38px;
        border-radius: 12px;
        background: var(--grad-brand);
        display: flex;
        align-items: center;
        justify-content: center;
        color: #FFFFFF;
        font-size: 1.1rem;
        box-shadow: 0 8px 18px rgba(79, 70, 229, 0.28);
        flex-shrink: 0;
    }
    .sb-brand-name {
        font-size: 1.12rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        background: var(--grad-brand);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1.1;
    }
    .sb-brand-tag {
        font-size: 0.71rem;
        font-weight: 600;
        color: var(--ink-muted);
        margin-top: 0.12rem;
    }

    .sb-section {
        display: flex;
        align-items: center;
        justify-content: space-between;
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #6366F1;
        margin: 1.15rem 0 0.5rem 0.15rem;
    }
    .sb-count {
        font-size: 0.68rem;
        font-weight: 700;
        color: var(--brand-indigo);
        background: rgba(99, 102, 241, 0.10);
        border-radius: 999px;
        padding: 0.08rem 0.48rem;
        letter-spacing: 0;
    }
    .sb-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(99, 102, 241, 0.18), transparent);
        margin: 0.85rem 0 0.35rem 0;
    }
    .sb-empty {
        font-size: 0.78rem;
        color: var(--ink-muted);
        background: rgba(255, 255, 255, 0.7);
        border: 1px dashed rgba(99, 102, 241, 0.22);
        border-radius: 12px;
        padding: 0.65rem 0.75rem;
        text-align: center;
        margin-bottom: 0.4rem;
    }

    /* Sidebar buttons — polished SaaS feel */
    section[data-testid="stSidebar"] .stButton > button {
        border-radius: 11px !important;
        font-size: 0.83rem !important;
        font-weight: 600 !important;
        padding: 0.52rem 0.78rem !important;
        border: 1px solid var(--border-subtle) !important;
        background: rgba(255, 255, 255, 0.82) !important;
        color: var(--ink-primary) !important;
        transition: all 0.2s cubic-bezier(0.22, 1, 0.36, 1) !important;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03) !important;
        text-align: left !important;
    }
    section[data-testid="stSidebar"] .stButton > button:hover {
        border-color: var(--border-strong) !important;
        background: #FFFFFF !important;
        color: var(--brand-indigo) !important;
        transform: translateY(-1px);
        box-shadow: 0 6px 16px rgba(79, 70, 229, 0.10) !important;
    }
    section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
        background: var(--grad-brand) !important;
        color: #FFFFFF !important;
        border: none !important;
        box-shadow: 0 8px 20px rgba(79, 70, 229, 0.28) !important;
        justify-content: center !important;
    }
    section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
        background: var(--grad-brand-hover) !important;
        color: #FFFFFF !important;
        transform: translateY(-1.5px);
        box-shadow: 0 12px 26px rgba(79, 70, 229, 0.36) !important;
    }
    section[data-testid="stSidebar"] .stButton > button:disabled {
        opacity: 0.62 !important;
        transform: none !important;
        box-shadow: none !important;
    }

    /* Attractive Drag & Drop PDF Upload Zone */
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
        background: linear-gradient(135deg, rgba(124, 58, 237, 0.05) 0%, rgba(37, 99, 235, 0.06) 100%) !important;
        border: 1.5px dashed rgba(99, 102, 241, 0.42) !important;
        border-radius: 16px !important;
        padding: 1.05rem 0.85rem !important;
        transition: all 0.22s ease !important;
    }
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"]:hover {
        background: linear-gradient(135deg, rgba(124, 58, 237, 0.09) 0%, rgba(37, 99, 235, 0.10) 100%) !important;
        border-color: var(--brand-indigo) !important;
        box-shadow: 0 8px 22px rgba(79, 70, 229, 0.11) !important;
    }
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {
        border-radius: 999px !important;
        border: 1px solid rgba(99, 102, 241, 0.32) !important;
        background: #FFFFFF !important;
        color: var(--brand-indigo) !important;
        font-weight: 600 !important;
        font-size: 0.78rem !important;
        padding: 0.32rem 0.85rem !important;
        transition: all 0.18s ease !important;
    }
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button:hover {
        background: var(--grad-brand) !important;
        color: #FFFFFF !important;
        border-color: transparent !important;
    }
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] small {
        color: var(--ink-muted) !important;
        font-size: 0.71rem !important;
    }

    /* Hide redundant uploaded-file preview list chrome lightly */
    section[data-testid="stSidebar"] [data-testid="stFileUploaderFile"] {
        background: #FFFFFF;
        border: 1px solid var(--border-subtle);
        border-radius: 10px;
        padding: 0.25rem 0.45rem;
        margin-top: 0.35rem;
    }

    /* Document cards in sidebar */
    .doc-item {
        background: #FFFFFF;
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 0.56rem 0.7rem;
        transition: all 0.2s ease;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.03);
    }
    .doc-item:hover {
        border-color: var(--border-strong);
        box-shadow: var(--shadow-sm);
    }
    .doc-item-title {
        font-size: 0.8rem;
        font-weight: 600;
        color: var(--ink-primary);
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .doc-item-meta {
        font-size: 0.7rem;
        color: var(--ink-muted);
        margin-top: 0.1rem;
    }

    /* Compact top bar inside main chat area */
    .topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.75rem;
        flex-wrap: wrap;
        background: var(--surface-glass);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid var(--border-subtle);
        border-radius: 16px;
        padding: 0.65rem 1rem;
        margin-bottom: 1.35rem;
        box-shadow: var(--shadow-sm);
    }
    .topbar-title-wrap {
        display: flex;
        align-items: center;
        gap: 0.58rem;
        min-width: 0;
    }
    .topbar-dot {
        width: 9px;
        height: 9px;
        border-radius: 999px;
        background: var(--grad-brand);
        box-shadow: 0 0 0 4px rgba(99, 102, 241, 0.16);
        flex-shrink: 0;
    }
    .topbar-title {
        font-size: 0.92rem;
        font-weight: 700;
        color: var(--ink-primary);
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .topbar-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.32rem;
        font-size: 0.74rem;
        font-weight: 600;
        color: var(--brand-indigo);
        background: rgba(99, 102, 241, 0.09);
        border: 1px solid rgba(99, 102, 241, 0.18);
        border-radius: 999px;
        padding: 0.24rem 0.7rem;
    }
    .topbar-pill-ready {
        color: #1D4ED8;
        background: rgba(37, 99, 235, 0.08);
        border-color: rgba(37, 99, 235, 0.22);
    }

    /* ------------------------------------------------------------------
       Welcome Screen ("Your Documents, Your AI Assistant")
       ------------------------------------------------------------------ */
    @keyframes fadeSlideUp {
        from { opacity: 0; transform: translateY(12px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes floatSlow {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-5px); }
    }
    @keyframes pulseDot {
        0%, 80%, 100% { transform: scale(0.65); opacity: 0.45; }
        40% { transform: scale(1.0); opacity: 1; }
    }

    .welcome-hero {
        text-align: center;
        padding: 2.8rem 1.2rem 1.7rem 1.2rem;
        animation: fadeSlideUp 0.55s ease-out;
    }
    .welcome-orb {
        width: 72px;
        height: 72px;
        margin: 0 auto 1.35rem auto;
        border-radius: 22px;
        background: var(--grad-brand);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 2rem;
        color: #FFFFFF;
        box-shadow: 0 18px 38px rgba(79, 70, 229, 0.30), 0 0 0 10px rgba(99, 102, 241, 0.08);
        animation: floatSlow 4.2s ease-in-out infinite;
    }
    .welcome-eyebrow {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: var(--brand-purple);
        background: rgba(124, 58, 237, 0.09);
        border: 1px solid rgba(124, 58, 237, 0.20);
        border-radius: 999px;
        padding: 0.3rem 0.85rem;
        margin-bottom: 1rem;
    }
    .welcome-headline {
        font-size: clamp(1.9rem, 4vw, 2.75rem);
        font-weight: 800;
        letter-spacing: -0.035em;
        line-height: 1.12;
        margin: 0 auto 0.8rem auto;
        max-width: 680px;
        background: linear-gradient(135deg, #1E1B4B 0%, #6D28D9 48%, #2563EB 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .welcome-sub {
        font-size: 1.02rem;
        line-height: 1.6;
        color: var(--ink-secondary);
        max-width: 560px;
        margin: 0 auto 2rem auto;
    }

    .feature-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 1rem;
        margin: 0 auto 1.4rem auto;
        max-width: 790px;
        text-align: left;
    }
    .feature-card {
        background: rgba(255, 255, 255, 0.88);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid var(--border-subtle);
        border-radius: 18px;
        padding: 1.2rem 1.15rem;
        box-shadow: var(--shadow-sm);
        transition: all 0.25s cubic-bezier(0.22, 1, 0.36, 1);
    }
    .feature-card:hover {
        transform: translateY(-4px);
        border-color: var(--border-strong);
        box-shadow: var(--shadow-md);
    }
    .feature-icon {
        width: 40px;
        height: 40px;
        border-radius: 12px;
        background: var(--grad-soft);
        border: 1px solid rgba(99, 102, 241, 0.16);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.18rem;
        margin-bottom: 0.78rem;
    }
    .feature-title {
        font-size: 0.93rem;
        font-weight: 700;
        color: var(--ink-primary);
        margin-bottom: 0.28rem;
    }
    .feature-text {
        font-size: 0.81rem;
        line-height: 1.5;
        color: var(--ink-muted);
    }

    .upload-hint-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        font-size: 0.84rem;
        font-weight: 600;
        color: var(--brand-indigo);
        background: rgba(255, 255, 255, 0.88);
        border: 1px solid rgba(99, 102, 241, 0.24);
        border-radius: 999px;
        padding: 0.52rem 1.1rem;
        box-shadow: var(--shadow-sm);
        margin-top: 0.6rem;
    }

    /* Starter prompt buttons in main area */
    .stButton > button {
        border-radius: 14px !important;
        border: 1px solid var(--border-subtle) !important;
        background: rgba(255, 255, 255, 0.88) !important;
        color: var(--ink-primary) !important;
        font-weight: 600 !important;
        font-size: 0.86rem !important;
        padding: 0.8rem 1rem !important;
        box-shadow: var(--shadow-sm) !important;
        transition: all 0.22s cubic-bezier(0.22, 1, 0.36, 1) !important;
    }
    .stButton > button:hover {
        border-color: rgba(99, 102, 241, 0.45) !important;
        background: #FFFFFF !important;
        color: var(--brand-purple) !important;
        transform: translateY(-2px);
        box-shadow: var(--shadow-md) !important;
    }

    /* ------------------------------------------------------------------
       Chat Bubbles (ChatGPT-inspired User Right · AI Left)
       ------------------------------------------------------------------ */
    .chat-row {
        display: flex;
        width: 100%;
        margin: 0.85rem 0 0.55rem 0;
        animation: fadeSlideUp 0.28s ease-out;
    }
    .user-row {
        justify-content: flex-end;
    }
    .user-bubble {
        max-width: 78%;
        background: var(--grad-brand);
        color: #FFFFFF;
        font-size: 0.94rem;
        line-height: 1.58;
        font-weight: 500;
        padding: 0.82rem 1.12rem;
        border-radius: 20px 20px 5px 20px;
        box-shadow: 0 10px 24px rgba(79, 70, 229, 0.22);
        word-wrap: break-word;
        overflow-wrap: break-word;
    }

    /* Assistant message bubble using native Streamlit markdown rendering */
    div[data-testid="stChatMessage"] {
        background: rgba(255, 255, 255, 0.94) !important;
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid var(--border-subtle) !important;
        border-radius: 6px 20px 20px 20px !important;
        padding: 1rem 1.2rem 0.9rem 1.05rem !important;
        margin: 0.45rem 0 0.9rem 0 !important;
        max-width: 90%;
        box-shadow: var(--shadow-sm) !important;
        animation: fadeSlideUp 0.30s ease-out;
    }
    div[data-testid="stChatMessage"] p {
        font-size: 0.94rem !important;
        line-height: 1.65 !important;
        color: var(--ink-primary) !important;
    }
    div[data-testid="stChatMessage"] li {
        font-size: 0.93rem !important;
        line-height: 1.6 !important;
        color: var(--ink-primary) !important;
    }
    div[data-testid="stChatMessage"] [data-testid="stChatMessageAvatarCustom"],
    div[data-testid="stChatMessage"] > div:first-child {
        border-radius: 12px !important;
    }

    /* Typing indicator animation */
    .typing-card {
        display: inline-flex;
        align-items: center;
        gap: 0.65rem;
        padding: 0.32rem 0.15rem;
    }
    .typing-dots {
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
    }
    .typing-dots span {
        width: 8px;
        height: 8px;
        border-radius: 999px;
        background: var(--grad-brand);
        display: inline-block;
        animation: pulseDot 1.35s infinite ease-in-out;
    }
    .typing-dots span:nth-child(2) { animation-delay: 0.18s; }
    .typing-dots span:nth-child(3) { animation-delay: 0.36s; }
    .typing-label {
        font-size: 0.86rem;
        font-weight: 500;
        color: var(--ink-muted);
    }

    /* Source reference expanders & cards */
    div[data-testid="stChatMessage"] [data-testid="stExpander"] {
        margin-top: 0.7rem;
        border: 1px solid rgba(99, 102, 241, 0.18) !important;
        border-radius: 13px !important;
        background: rgba(248, 247, 255, 0.85) !important;
        overflow: hidden;
    }
    div[data-testid="stChatMessage"] [data-testid="stExpander"] summary {
        font-size: 0.81rem !important;
        font-weight: 600 !important;
        color: var(--brand-indigo) !important;
        padding: 0.5rem 0.8rem !important;
    }
    .source-card {
        background: #FFFFFF;
        border: 1px solid var(--border-subtle);
        border-left: 3.5px solid #6366F1;
        border-radius: 11px;
        padding: 0.72rem 0.88rem;
        margin-bottom: 0.5rem;
        transition: all 0.18s ease;
    }
    .source-card:hover {
        border-color: var(--border-strong);
        box-shadow: var(--shadow-sm);
    }
    .source-meta {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
        margin-bottom: 0.32rem;
        flex-wrap: wrap;
    }
    .source-name {
        font-size: 0.79rem;
        font-weight: 700;
        color: var(--ink-primary);
    }
    .source-page {
        font-size: 0.71rem;
        font-weight: 700;
        color: var(--brand-purple);
        background: rgba(124, 58, 237, 0.09);
        border-radius: 999px;
        padding: 0.1rem 0.55rem;
    }
    .source-quote {
        font-size: 0.79rem;
        line-height: 1.5;
        color: var(--ink-secondary);
        white-space: pre-wrap;
    }

    /* Floating glassmorphic Chat Input */
    div[data-testid="stBottom"] {
        background: linear-gradient(180deg, rgba(248, 247, 255, 0) 0%, rgba(248, 247, 255, 0.92) 38%, rgba(255, 255, 255, 0.98) 100%) !important;
        padding-top: 0.9rem !important;
        padding-bottom: 0.85rem !important;
    }
    div[data-testid="stChatInput"] {
        max-width: 860px;
        margin: 0 auto;
    }
    div[data-testid="stChatInput"] > div {
        background: #FFFFFF !important;
        border: 1.5px solid rgba(99, 102, 241, 0.28) !important;
        border-radius: 22px !important;
        box-shadow: 0 12px 32px rgba(79, 70, 229, 0.12) !important;
        transition: all 0.2s ease !important;
    }
    div[data-testid="stChatInput"] > div:focus-within {
        border-color: var(--brand-violet) !important;
        box-shadow: 0 14px 36px rgba(109, 40, 217, 0.18), 0 0 0 4px rgba(124, 58, 237, 0.10) !important;
    }
    div[data-testid="stChatInput"] button {
        background: var(--grad-brand) !important;
        color: #FFFFFF !important;
        border-radius: 14px !important;
        transition: all 0.18s ease !important;
    }
    div[data-testid="stChatInput"] button:hover {
        background: var(--grad-brand-hover) !important;
        transform: scale(1.04);
    }

    /* Download button polish */
    section[data-testid="stSidebar"] .stDownloadButton > button {
        border-radius: 11px !important;
        font-size: 0.8rem !important;
        font-weight: 600 !important;
        border: 1px solid var(--border-subtle) !important;
        background: rgba(255, 255, 255, 0.82) !important;
        color: var(--brand-indigo) !important;
        transition: all 0.2s ease !important;
    }
    section[data-testid="stSidebar"] .stDownloadButton > button:hover {
        border-color: var(--border-strong) !important;
        background: #FFFFFF !important;
        transform: translateY(-1px);
    }

    /* Mobile & Tablet responsiveness */
    @media (max-width: 768px) {
        .block-container {
            padding-top: 1.5rem !important;
            padding-left: 0.85rem !important;
            padding-right: 0.85rem !important;
            padding-bottom: 5.8rem !important;
        }
        .welcome-hero {
            padding: 1.5rem 0.5rem 1.1rem 0.5rem;
        }
        .welcome-orb {
            width: 58px;
            height: 58px;
            font-size: 1.55rem;
            border-radius: 18px;
        }
        .welcome-sub {
            font-size: 0.92rem;
        }
        .feature-grid {
            grid-template-columns: 1fr;
            gap: 0.72rem;
        }
        .user-bubble {
            max-width: 90%;
            font-size: 0.9rem;
            padding: 0.74rem 0.95rem;
        }
        div[data-testid="stChatMessage"] {
            max-width: 97%;
            padding: 0.85rem 0.95rem !important;
        }
        .topbar {
            padding: 0.55rem 0.8rem;
            margin-bottom: 1rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def format_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.1f} MB"


def get_api_key() -> str:
    """Automatically read GEMINI_API_KEY from .env, environment, or Streamlit Secrets."""
    if ENV_FILE.exists():
        load_dotenv(dotenv_path=ENV_FILE, override=True)

    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key and env_key != PLACEHOLDER_API_KEY:
        return env_key

    try:
        secret_key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
        if secret_key and secret_key != PLACEHOLDER_API_KEY:
            return secret_key
    except Exception:
        pass

    return ""


def friendly_error(exc: Exception) -> str:
    """Convert API or file errors into clear, non-technical messages."""
    msg = str(exc)
    lower = msg.lower()
    if "api_key_invalid" in lower or "api key not valid" in lower or "401" in lower:
        return "We couldn't connect to the AI service. Please verify your configured API key."
    if "429" in lower or "resource_exhausted" in lower or "quota" in lower:
        return "The AI service is temporarily busy. Please wait a few seconds and try again."
    if "gemini_api_key is missing" in lower:
        return "Service configuration is incomplete. Please make sure GEMINI_API_KEY is set in your .env file."
    return msg


def make_chat_title(first_message: str) -> str:
    cleaned = " ".join(first_message.strip().split())
    return cleaned if len(cleaned) <= 34 else cleaned[:33].rstrip() + "…"


def render_user_bubble(content: str) -> None:
    safe_html = html.escape(content).replace("\n", "<br>")
    st.markdown(
        f"""
        <div class="chat-row user-row">
            <div class="user-bubble">{safe_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_typing_indicator(label: str = "Searching your documents...") -> str:
    return f"""
    <div class="typing-card">
        <div class="typing-dots"><span></span><span></span><span></span></div>
        <span class="typing-label">{html.escape(label)}</span>
    </div>
    """


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return

    unique_pages = []
    seen = set()
    for src in sources:
        key = (src["filename"], src["page"])
        if key not in seen:
            seen.add(key)
            unique_pages.append(f"{src['filename']} p.{src['page']}")

    summary = ", ".join(unique_pages[:2])
    if len(unique_pages) > 2:
        summary += f" +{len(unique_pages) - 2} more"

    with st.expander(f"📎 Sources · {summary}", expanded=False):
        for idx, src in enumerate(sources, start=1):
            fname = html.escape(str(src["filename"]))
            page = int(src["page"])
            quote = html.escape(str(src["text"]))
            st.markdown(
                f"""
                <div class="source-card">
                    <div class="source-meta">
                        <span class="source-name">[{idx}] {fname}</span>
                        <span class="source-page">Page {page}</span>
                    </div>
                    <div class="source-quote">{quote}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def init_session_state() -> None:
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = PDFVectorStore()
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "chat_sessions" not in st.session_state:
        st.session_state.chat_sessions = []
    if "active_session_id" not in st.session_state:
        st.session_state.active_session_id = uuid.uuid4().hex
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0


def sync_active_chat() -> None:
    """Save the active conversation into sidebar Chat History automatically."""
    if not st.session_state.messages:
        return

    session_id = st.session_state.active_session_id
    first_user_msg = next(
        (m["content"] for m in st.session_state.messages if m["role"] == "user"),
        "New conversation",
    )
    title = make_chat_title(first_user_msg)
    timestamp = datetime.now().strftime("%I:%M %p")

    existing = next(
        (s for s in st.session_state.chat_sessions if s["id"] == session_id),
        None,
    )
    snapshot = list(st.session_state.messages)

    if existing:
        existing["title"] = title
        existing["messages"] = snapshot
        existing["time"] = timestamp
        st.session_state.chat_sessions.remove(existing)
        st.session_state.chat_sessions.insert(0, existing)
    else:
        st.session_state.chat_sessions.insert(
            0,
            {
                "id": session_id,
                "title": title,
                "messages": snapshot,
                "time": timestamp,
            },
        )


def start_new_chat() -> None:
    sync_active_chat()
    st.session_state.active_session_id = uuid.uuid4().hex
    st.session_state.messages = []
    st.session_state.pending_prompt = None


def load_chat_session(session_id: str) -> None:
    sync_active_chat()
    target = next(
        (s for s in st.session_state.chat_sessions if s["id"] == session_id),
        None,
    )
    if target:
        st.session_state.active_session_id = target["id"]
        st.session_state.messages = list(target["messages"])
        st.session_state.pending_prompt = None


def delete_chat_session(session_id: str) -> None:
    st.session_state.chat_sessions = [
        s for s in st.session_state.chat_sessions if s["id"] != session_id
    ]
    if st.session_state.active_session_id == session_id:
        st.session_state.active_session_id = uuid.uuid4().hex
        st.session_state.messages = []


def prepend_first_chunk(first_chunk: str, remaining: Iterator[str]) -> Iterator[str]:
    if first_chunk:
        yield first_chunk
    for chunk in remaining:
        yield chunk


init_session_state()
store: PDFVectorStore = st.session_state.vector_store
active_api_key = get_api_key()

# ---------------------------------------------------------------------------
# Sidebar — Brand · New Chat · Chat History · Uploaded Documents
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="sb-brand">
            <div class="sb-logo">✨</div>
            <div>
                <div class="sb-brand-name">DocuChat</div>
                <div class="sb-brand-tag">AI Document Assistant</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("＋  New Chat", type="primary", use_container_width=True, key="new_chat_btn"):
        start_new_chat()
        st.rerun()

    # Chat History
    history_count = len(st.session_state.chat_sessions)
    st.markdown(
        f'<div class="sb-section"><span>Chat History</span><span class="sb-count">{history_count}</span></div>',
        unsafe_allow_html=True,
    )
    if st.session_state.chat_sessions:
        for chat in st.session_state.chat_sessions[:12]:
            is_active = chat["id"] == st.session_state.active_session_id
            prefix = "🟣 " if is_active else "💬 "
            col_chat, col_del = st.columns([5.2, 1], vertical_alignment="center")
            with col_chat:
                if st.button(
                    f"{prefix}{chat['title']}",
                    key=f"chat_{chat['id']}",
                    use_container_width=True,
                    help=f"Opened at {chat['time']}",
                ):
                    load_chat_session(chat["id"])
                    st.rerun()
            with col_del:
                if st.button("×", key=f"del_chat_{chat['id']}", help="Delete conversation"):
                    delete_chat_session(chat["id"])
                    st.rerun()
    else:
        st.markdown(
            '<div class="sb-empty">Your conversations will appear here</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="sb-divider"></div>', unsafe_allow_html=True)

    # Uploaded Documents
    doc_count = len(store.documents)
    st.markdown(
        f'<div class="sb-section"><span>Uploaded Documents</span><span class="sb-count">{doc_count}</span></div>',
        unsafe_allow_html=True,
    )

    uploaded_files = st.file_uploader(
        "Drop PDFs here to analyze",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"pdf_uploader_{st.session_state.uploader_key}",
        label_visibility="collapsed",
        help="Drag and drop one or more PDF files.",
    )

    if uploaded_files:
        unindexed = [
            uf for uf in uploaded_files if not store.has_document(compute_file_hash(uf.getvalue()))
        ]
        if unindexed:
            btn_text = f"✨  Process {len(unindexed)} Document{'s' if len(unindexed) != 1 else ''}"
            if st.button(
                btn_text,
                type="primary",
                use_container_width=True,
                key="process_pdfs_btn",
            ):
                if not active_api_key:
                    st.error("GEMINI_API_KEY was not found in your .env file.")
                else:
                    added_names: list[str] = []
                    errors: list[tuple[str, str]] = []
                    progress_slot = st.empty()
                    progress_bar = st.progress(0)

                    for i, uf in enumerate(unindexed):
                        progress_slot.markdown(
                            render_typing_indicator(f"Analyzing {uf.name}..."),
                            unsafe_allow_html=True,
                        )
                        try:
                            info, was_added = store.index_pdf(
                                api_key=active_api_key,
                                filename=uf.name,
                                file_bytes=uf.getvalue(),
                                chunk_size=CHUNK_SIZE,
                                chunk_overlap=CHUNK_OVERLAP,
                            )
                            if was_added:
                                added_names.append(info.filename)
                        except Exception as exc:
                            errors.append((uf.name, friendly_error(exc)))
                        progress_bar.progress((i + 1) / len(unindexed))

                    progress_slot.empty()
                    progress_bar.empty()

                    for fname, err in errors:
                        st.error(f"**{fname}**: {err}")
                    if added_names:
                        st.toast(
                            f"Added {len(added_names)} document{'s' if len(added_names) != 1 else ''}. Ready to chat!",
                            icon="✨",
                        )
                        st.session_state.uploader_key += 1
                        st.rerun()

    if store.documents:
        for doc_id, doc in list(store.documents.items()):
            safe_name = html.escape(doc.filename)
            col_doc, col_rm = st.columns([5.2, 1], vertical_alignment="center")
            with col_doc:
                st.markdown(
                    f"""
                    <div class="doc-item" title="{safe_name}">
                        <div class="doc-item-title">📄 {safe_name}</div>
                        <div class="doc-item-meta">{doc.page_count} page{'s' if doc.page_count != 1 else ''} · {format_size(doc.size_bytes)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with col_rm:
                if st.button("×", key=f"rm_doc_{doc_id}", help=f"Remove {doc.filename}"):
                    store.remove_document(doc_id)
                    st.rerun()
    else:
        st.markdown(
            '<div class="sb-empty">Upload PDFs above to start asking questions</div>',
            unsafe_allow_html=True,
        )

    # Discreet export option only when a conversation exists
    if st.session_state.messages:
        st.markdown('<div class="sb-divider"></div>', unsafe_allow_html=True)
        export_md = format_chat_markdown(
            st.session_state.messages,
            [d.filename for d in store.documents.values()],
        )
        st.download_button(
            "↓  Export Conversation",
            data=export_md,
            file_name="docuchat_conversation.md",
            mime="text/markdown",
            use_container_width=True,
        )


# ---------------------------------------------------------------------------
# Main Workspace — Compact Floating Top Bar
# ---------------------------------------------------------------------------
active_title = "New Conversation"
if st.session_state.messages:
    first_q = next(
        (m["content"] for m in st.session_state.messages if m["role"] == "user"),
        "Conversation",
    )
    active_title = make_chat_title(first_q)

if doc_count > 0:
    pill_class = "topbar-pill topbar-pill-ready"
    pill_text = f"● {doc_count} document{'s' if doc_count != 1 else ''} ready"
else:
    pill_class = "topbar-pill"
    pill_text = "○ Upload a PDF to begin"

st.markdown(
    f"""
    <div class="topbar">
        <div class="topbar-title-wrap">
            <span class="topbar-dot"></span>
            <span class="topbar-title">{html.escape(active_title)}</span>
        </div>
        <span class="{pill_class}">{html.escape(pill_text)}</span>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Welcome Screen / Starter Prompts
# ---------------------------------------------------------------------------
if not st.session_state.messages:
    st.markdown(
        """
        <div class="welcome-hero">
            <div class="welcome-orb">✨</div>
            <div class="welcome-eyebrow">✦ Intelligent Document Workspace</div>
            <h1 class="welcome-headline">Your Documents, Your AI Assistant</h1>
            <p class="welcome-sub">
                Upload reports, research papers, contracts, or study notes and have natural
                conversations backed by instant answers and exact page citations.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if doc_count == 0:
        st.markdown(
            """
            <div class="feature-grid">
                <div class="feature-card">
                    <div class="feature-icon">⚡</div>
                    <div class="feature-title">Instant Answers</div>
                    <div class="feature-text">Ask complex questions across multiple PDFs and get clear responses streamed in real time.</div>
                </div>
                <div class="feature-card">
                    <div class="feature-icon">📎</div>
                    <div class="feature-title">Verified Citations</div>
                    <div class="feature-text">Every answer links directly back to the exact document name, page number, and source excerpt.</div>
                </div>
                <div class="feature-card">
                    <div class="feature-icon">🔒</div>
                    <div class="feature-title">Private Workspace</div>
                    <div class="feature-text">Your uploaded documents stay isolated inside your session and can be removed anytime.</div>
                </div>
            </div>
            <div style="text-align:center;">
                <span class="upload-hint-pill">← Drag and drop a PDF in the sidebar to get started</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        starter_prompts = [
            "✨  Summarize the key takeaways from my documents",
            "📊  Highlight the most important facts, dates, and numbers",
            "🧠  Explain the main concepts in simple, clear language",
            "✅  List all recommendations, action items, or conclusions",
        ]
        col1, col2 = st.columns(2)
        for idx, label in enumerate(starter_prompts):
            target = col1 if idx % 2 == 0 else col2
            clean_prompt = label.split("  ", 1)[1]
            with target:
                if st.button(label, key=f"starter_{idx}", use_container_width=True):
                    st.session_state.pending_prompt = clean_prompt
                    st.rerun()


# ---------------------------------------------------------------------------
# Render Conversation History
# ---------------------------------------------------------------------------
for msg in st.session_state.messages:
    if msg["role"] == "user":
        render_user_bubble(msg["content"])
    else:
        with st.chat_message("assistant", avatar="✨"):
            st.markdown(msg["content"])
            if msg.get("sources"):
                render_sources(msg["sources"])


# ---------------------------------------------------------------------------
# Chat Input & Streaming Response
# ---------------------------------------------------------------------------
typed_prompt: Optional[str] = st.chat_input(
    "Message DocuChat about your documents..."
    if doc_count > 0
    else "Upload a PDF in the sidebar to start chatting...",
    disabled=(doc_count == 0),
)

user_prompt = typed_prompt or st.session_state.pending_prompt
if st.session_state.pending_prompt:
    st.session_state.pending_prompt = None

if user_prompt:
    if not active_api_key:
        st.error("GEMINI_API_KEY was not found in your .env file.")
        st.stop()
    if doc_count == 0:
        st.info("Please upload and process a PDF in the sidebar first.")
        st.stop()

    render_user_bubble(user_prompt)

    prior_history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    sync_active_chat()

    with st.chat_message("assistant", avatar="✨"):
        typing_slot = st.empty()
        typing_slot.markdown(
            render_typing_indicator("Searching your documents..."),
            unsafe_allow_html=True,
        )

        sources_payload: list[dict] = []
        answer_text = ""

        try:
            retrieved = store.retrieve(
                api_key=active_api_key,
                query=user_prompt,
                top_k=RETRIEVAL_TOP_K,
            )

            sources_payload = [
                {
                    "filename": c.filename,
                    "page": c.page,
                    "chunk_index": c.chunk_index,
                    "score": c.score,
                    "text": c.text,
                }
                for c in retrieved
            ]

            typing_slot.markdown(
                render_typing_indicator("Thinking..."),
                unsafe_allow_html=True,
            )

            token_stream = stream_answer(
                api_key=active_api_key,
                question=user_prompt,
                chunks=retrieved,
                chat_history=prior_history,
                model=CHAT_MODEL,
            )

            first_chunk = next(token_stream, "")
            typing_slot.empty()

            if first_chunk:
                answer_text = st.write_stream(
                    prepend_first_chunk(first_chunk, token_stream)
                )
            else:
                answer_text = "I couldn't generate a response. Please try rephrasing your question."
                st.markdown(answer_text)

            if sources_payload:
                render_sources(sources_payload)

        except Exception as exc:
            typing_slot.empty()
            err_msg = friendly_error(exc)
            answer_text = f"⚠️ {err_msg}"
            st.error(err_msg)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": str(answer_text),
                "sources": sources_payload,
            }
        )
        sync_active_chat()
