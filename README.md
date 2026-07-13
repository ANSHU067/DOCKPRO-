# DOCPRO 📄 — AI Document Search & Chat Platform

Welcome to **DOCPRO**, a premium, high-performance Retrieval-Augmented Generation (RAG) dashboard. It enables users to upload document files (PDFs, Word documents, text files), index their contents into a local vector database, and chat interactively with them in a beautiful, ChatGPT-inspired user interface powered by the ultra-fast **Groq API**.

---

## 🚀 Key Features

*   **Multi-Format Document Support**: Seamlessly upload and process `.pdf`, `.docx`, and `.txt` files.
*   **Intelligent Text Chunks**: Uses a sentence-boundary-aware text chunking pipeline (`chunker.py`) that respects semantic meaning, token limits, and sentence overlaps.
*   **Dual Embedding Generation Modes**:
    *   **High-Fidelity Mode**: Generates deep semantic text representation vectors locally using `sentence-transformers` (e.g. `all-MiniLM-L6-v2`).
    *   **Offline Fallback Mode**: Employs a lightweight, custom-built `LocalHashingEmbedder` utilizing hashing vectorization (`scikit-learn` or pure Python MD5 hashing) if standard embedding model servers/packages are unavailable.
*   **Ephemeral Vector Database**: Integrates `ChromaDB` as an in-memory vector store, allowing fast similarity lookups (`Cosine` space search) without persistent file-system bloat.
*   **Multi-Model Selection**: Chat with your files using high-end models available via the Groq API:
    *   `llama-3.3-70b-versatile`
    *   `llama-3.1-8b-instant`
    *   `mixtral-8x7b-32768`
    *   `gemma2-9b-it`
*   **Aesthetic UI/UX**:
    *   **Premium Style Override**: Designed with sleek CSS styling overrides (`style.css`), featuring custom fonts like **Outfit** and **Plus Jakarta Sans**.
    *   **Light & Dark Theme Toggle**: Easily toggle themes via a single button click in the sidebar, modifying layout CSS variables dynamically.
    *   **Comprehensive Conversation Manager**: Supports creating new chats, searching past conversation history, renaming chat cards, deleting logs, and pinning favorite chats.
    *   **Streaming Responses**: Displays answers character-by-character in real-time.
    *   **Detailed Document Dashboard**: Check indexed document counts, size bytes, total chunks, and easily delete files individually or reset the database completely.

---

## 🛠️ Key Technologies & Packages

DOCPRO is built using a modern, lightweight, and performant Python-based AI stack. The following dependencies are defined in `requirements.txt`:

| Package / Tool | Version | Description |
| :--- | :--- | :--- |
| **`streamlit`** | `1.59.1` | Renders the responsive dashboard layout, chat loops, sidebar elements, and reactive state. |
| **`groq`** | `1.5.0` | Integrates LLM processing utilizing Groq's high-speed inference engine. |
| **`chromadb`** | `1.5.9` | Embeds a local, highly-optimized ephemeral vector database for quick similarity queries. |
| **`sentence-transformers`** | `5.6.0` | Powers local embedding computation mapping text chunks to vector spaces. |
| **`pypdf`** | `6.14.2` | Extracts text layouts from uploaded PDF documents. |
| **`python-docx`** | `1.2.0` | Extracts text paragraph sequences from Microsoft Word `.docx` documents. |
| **`scikit-learn`** | `1.9.0` | Supports feature vector transformations inside fallback embedding pipelines. |
| **`python-dotenv`** | `1.2.2` | Loads credentials/API key details securely from local `.env` files. |

---

## 🏗️ Project Architecture

```mermaid
graph TD
    User([User Interface]) -->|Upload Files| App[app.py]
    User -->|Ask Question| App
    
    subgraph Data Processing Pipeline
        App -->|File Bytes| Loader[file_loader.py]
        Loader -->|Raw Text| Chunker[chunker.py]
        Chunker -->|Tokens & Sentences| Embedder[local_embedder.py / sentence-transformers]
        Embedder -->|Vectors| DB[(VectorStore - vector_store.py)]
    end
    
    subgraph RAG Retrieval & LLM Inference
        App -->|Query Vector| DB
        DB -->|Retrieve Top K Context| App
        App -->|History + Grounded Context| RAG[rag.py]
        RAG -->|Prompt Assembly| LLM[llm.py]
        LLM -->|Stream request| GroqAPI{{Groq API}}
        GroqAPI -->|Stream Answer| User
    end
```

### Module Breakdown:
1.  **[app.py](file:///Users/anshusonkar067/Desktop/DOCPRO%20%F0%9F%93%84/app.py)**: The main entry point. Initializes state, handles user interaction, streams LLM output, manages sidebar configs, custom styling, file uploads, and session management.
2.  **[config.py](file:///Users/anshusonkar067/Desktop/DOCPRO%20%F0%9F%93%84/config.py)**: Configures global constants, default model list, default temperature, chunk sizes, and the grounding instruction guidelines prompt.
3.  **[file_loader.py](file:///Users/anshusonkar067/Desktop/DOCPRO%20%F0%9F%93%84/file_loader.py)**: Adapts raw bytes into text streams for `.txt`, `.pdf`, and `.docx` extension formats.
4.  **[chunker.py](file:///Users/anshusonkar067/Desktop/DOCPRO%20%F0%9F%93%84/chunker.py)**: Recursively splits files using sentence delimiters, overlapping boundaries, and safety splits for overly long sentences.
5.  **[local_embedder.py](file:///Users/anshusonkar067/Desktop/DOCPRO%20%F0%9F%93%84/local_embedder.py)**: Provides an offline hashing-based embedding vectorizer fallback option.
6.  **[vector_store.py](file:///Users/anshusonkar067/Desktop/DOCPRO%20%F0%9F%93%84/vector_store.py)**: Implements database setup, insertion of chunks, cosine distance filters, indexing source tags, source deletion, and search.
7.  **[rag.py](file:///Users/anshusonkar067/Desktop/DOCPRO%20%F0%9F%93%84/rag.py)**: Constructs message histories and formats the system context prompt to ground AI responses in the retrieved chunks.
8.  **[style.css](file:///Users/anshusonkar067/Desktop/DOCPRO%20%F0%9F%93%84/style.css)**: Implements custom font family rules, scrollbars, chat bubble layouts, dark/light theme properties, floating inputs, and thinking animations.

---

## ⚙️ Setup & Installation

### 1. Prerequisites
Make sure Python 3.10+ is installed on your system.

### 2. Clone and Setup Environment
Navigate to the project root directory and create a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
Run the installation command for the required libraries:
```bash
pip install -r requirements.txt
```

### 4. Configure API Key
Create a `.env` file in the root directory:
```env
GROQ_API_KEY=your_actual_groq_api_key_here
```
*(Alternatively, you can paste your Groq API Key dynamically into the sidebar key config field when running the application).*

---

## 🚀 Running the App

To launch the dashboard, execute:
```bash
streamlit run app.py
```

Open the local network URL displayed in your terminal (usually `http://localhost:8501`) to start uploading files and conversing with DOCPRO!
