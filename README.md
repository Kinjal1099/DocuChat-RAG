# ✨ DocuChat — Your Documents, Your AI Assistant

A modern, beginner-friendly **RAG-based PDF chatbot** built with **Python**, **Streamlit**, the **Google Gemini API** (`google-genai`), and **ChromaDB**.

Upload one or more PDFs, ask questions in natural language, and get real-time streamed answers grounded in your documents with exact **page references and quoted excerpts**.

---

## ✨ Features

- **Modern SaaS Interface** — Clean purple, blue, and white design with gradient background, rounded chat bubbles, animated typing indicators, and responsive desktop/mobile layout.
- **Multi-PDF Drag & Drop Upload** — Upload multiple PDFs at once, remove individual documents anytime, and skip duplicate files automatically.
- **Grounded RAG Answers** — Uses `gemini-embedding-001` (768-dim) + **ChromaDB** cosine similarity search to find the most relevant passages, then streams answers using `gemini-3.5-flash-lite`.
- **Verified Source Citations** — Inline `[filename, p. X]` citations plus an expandable **Sources** section displaying exact quoted passages and page numbers.
- **Chat History & Export** — Start a **New Chat**, switch between or delete past conversations from the sidebar, and export conversations to Markdown (`.md`).
- **Cloud-Ready Privacy** — Uses an isolated in-memory ChromaDB collection per session, keeping each user's documents private on **Streamlit Community Cloud** with no disk-lock issues.

---

## 🗂️ Project Structure

```text
DocuChat/
├── .streamlit/
│   ├── config.toml            # Theme, minimal toolbar & upload limit (50 MB)
│   └── secrets.toml.example   # Template for Streamlit Cloud secrets
├── app.py                     # Streamlit UI, chat bubbles, history & upload flows
├── rag_engine.py              # PDF parsing, chunking, embeddings, ChromaDB & Gemini
├── requirements.txt           # Lightweight Python dependencies
├── .env.example               # Template for local GEMINI_API_KEY
├── .gitignore                 # Excludes .env, secrets, venv, and cache files
└── README.md
```

---

## 🚀 Local Setup

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
```

### 2. Create a virtual environment & install dependencies

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure your Google Gemini API key

Get a free API key from [Google AI Studio](https://aistudio.google.com/apikey), then copy `.env.example` to `.env` and add your key:

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
```

**macOS / Linux:**
```bash
cp .env.example .env
```

Open `.env` and set:
```env
GEMINI_API_KEY=your-gemini-api-key-here
```

> **Security:** `.env` and `.streamlit/secrets.toml` are listed in `.gitignore` and will never be committed to GitHub. The app loads `GEMINI_API_KEY` automatically via `python-dotenv` (and falls back to `st.secrets` on Streamlit Cloud).

### 4. Run the app

```bash
streamlit run app.py
```

---

## ☁️ Deploy on Streamlit Community Cloud

1. Push this project to a **GitHub** repository (ensure `.env`, `.streamlit/secrets.toml`, and `venv/` are not committed).
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Choose your repository, branch, and set **Main file path** to `app.py`.
4. Open **Advanced settings → Secrets** and add:
   ```toml
   GEMINI_API_KEY = "your-gemini-api-key-here"
   ```
5. Click **Deploy** — your app will be live in about a minute!

---

## 🧠 How It Works

1. **Extract:** `pypdf` extracts selectable text from each page while preserving filenames and page numbers.
2. **Chunk:** `rag_engine.py` splits pages into overlapping passages (~1,000 characters) to preserve context across breaks.
3. **Embed & Store:** `gemini-embedding-001` generates embeddings and stores them in an isolated in-memory **ChromaDB** collection.
4. **Retrieve:** Your question is embedded and matched against the top-4 most relevant excerpts via cosine similarity.
5. **Generate:** `gemini-3.5-flash-lite` streams a concise answer grounded strictly in those excerpts with page citations.

---

## 🛠️ Notes

- **Scanned PDFs:** Image-only/scanned PDFs without selectable text require OCR before uploading.
- **API Key Errors:** If the app reports that `GEMINI_API_KEY` is missing or invalid, check `.env` (local) or **Secrets** (Streamlit Community Cloud) and restart the app.
- **Local Persistence (Optional):** To persist indexed PDFs on disk across local restarts, swap `chromadb.EphemeralClient()` in `rag_engine.py` with `chromadb.PersistentClient(path="./chroma_db")`.
