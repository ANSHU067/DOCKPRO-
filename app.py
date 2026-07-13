import hashlib
import os
import time
import uuid
import streamlit as st
from dotenv import load_dotenv

import config
from file_loader import load_text
from chunker import chunk_text
from local_embedder import LocalHashingEmbedder
from vector_store import VectorStore
import rag
from llm import make_client, stream_answer

load_dotenv()

# Page configuration
st.set_page_config(
    page_title="DOCPRO",
    page_icon="📄",
    layout="wide"
)

# -----------------------------------------------------------------------------
# SESSION STATE INITIALIZATION
# -----------------------------------------------------------------------------
if "conversations" not in st.session_state:
    st.session_state.conversations = {}

if "current_conv_id" not in st.session_state:
    st.session_state.current_conv_id = None

if "theme" not in st.session_state:
    st.session_state.theme = "dark"

if "api_key" not in st.session_state:
    st.session_state.api_key = ""

if "indexed" not in st.session_state:
    st.session_state.indexed = {}
elif isinstance(st.session_state.indexed, list):
    st.session_state.indexed = {name: {"hash": "", "size": "Unknown"} for name in st.session_state.indexed}
elif isinstance(st.session_state.indexed, dict):
    # Normalize dictionary formatting for backward compatibility
    normalized = {}
    for k, v in st.session_state.indexed.items():
        if isinstance(v, str):
            normalized[k] = {"hash": v, "size": "Unknown"}
        else:
            normalized[k] = v
    st.session_state.indexed = normalized

if "editing_conv_id" not in st.session_state:
    st.session_state.editing_conv_id = None

if "search_query" not in st.session_state:
    st.session_state.search_query = ""

if "settings_open" not in st.session_state:
    st.session_state.settings_open = False

if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0


# -----------------------------------------------------------------------------
# STYLING & CUSTOM CSS INJECTION
# -----------------------------------------------------------------------------
def inject_custom_css():
    theme = st.session_state.theme
    try:
        with open("style.css", "r") as f:
            css_content = f.read()
    except FileNotFoundError:
        css_content = ""

    # Dynamically toggle CSS variables depending on active theme selection
    theme_vars = ""
    if theme == "dark":
        theme_vars = """
        :root {
            --bg-color: #0F172A;
            --sidebar-bg: #111827;
            --card-bg: #1E293B;
            --accent-color: #10A37F;
            --accent-hover: #0D8A6A;
            --text-color: #F8FAFC;
            --secondary-text: #94A3B8;
            --border-color: #334155;
            --danger-color: #EF4444;
            --user-bubble-bg: #2563EB;
            --user-bubble-text: #FFFFFF;
            --assistant-bubble-bg: #1E293B;
            --input-overlay-bg: rgba(30, 41, 59, 0.75);
            --shadow: 0 4px 6px -1px rgb(0 0 0 / 0.3), 0 2px 4px -2px rgb(0 0 0 / 0.3);
        }
        """
    else:
        theme_vars = """
        :root {
            --bg-color: #F8FAFC;
            --sidebar-bg: #F1F5F9;
            --card-bg: #FFFFFF;
            --accent-color: #10A37F;
            --accent-hover: #0D8A6A;
            --text-color: #0F172A;
            --secondary-text: #64748B;
            --border-color: #E2E8F0;
            --danger-color: #EF4444;
            --user-bubble-bg: #3B82F6;
            --user-bubble-text: #FFFFFF;
            --assistant-bubble-bg: #F1F5F9;
            --input-overlay-bg: rgba(255, 255, 255, 0.75);
            --shadow: 0 4px 6px -1px rgb(0 0 0 / 0.05), 0 2px 4px -2px rgb(0 0 0 / 0.05);
        }
        """
    st.markdown(f"<style>{theme_vars}\n{css_content}</style>", unsafe_allow_html=True)


inject_custom_css()


# Helper to format file sizes
def format_size(size_bytes):
    if size_bytes == "Unknown":
        return "Unknown size"
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    else:
        return f"{size_bytes / (1024 * 1024):.1f} MB"


# -----------------------------------------------------------------------------
# CHAT SESSION MANAGEMENT
# -----------------------------------------------------------------------------
# If conversations are empty, generate a default one
if not st.session_state.conversations:
    default_id = str(uuid.uuid4())
    st.session_state.conversations[default_id] = {
        "title": "WELCOME CHAT",####################################################
        "messages": [],
        "pinned": False,
        "created_at": time.time(),
        "model": config.GROQ_MODELS[0],
        "temperature": config.DEFAULT_TEMPERATURE,
        "max_tokens": config.DEFAULT_MAX_TOKENS,
        "top_k": config.TOP_K,
    }
    st.session_state.current_conv_id = default_id

# Verify active conversation is set
if st.session_state.current_conv_id not in st.session_state.conversations:
    st.session_state.current_conv_id = next(iter(st.session_state.conversations.keys()))

active_conv_id = st.session_state.current_conv_id
active_conv = st.session_state.conversations[active_conv_id]


# -----------------------------------------------------------------------------
# MODEL & RAG BACKEND LOADERS
# -----------------------------------------------------------------------------
@st.cache_resource
def get_embedder():
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(config.EMBED_MODEL_NAME), None
    except Exception as err:
        return (
            LocalHashingEmbedder(),
            "Could not load the SentenceTransformer embedding model, so the "
            f"app is using an offline fallback embedder. Details: {err}",
        )


@st.cache_resource
def get_client(api_key=None):
    return make_client(api_key)


client = get_client(st.session_state.api_key if st.session_state.api_key else None)
embedder, embedder_warning = get_embedder()

if "store" not in st.session_state:
    st.session_state.store = VectorStore(embedder)

store = st.session_state.store


# -----------------------------------------------------------------------------
# LEFT SIDEBAR REDESIGN
# -----------------------------------------------------------------------------
# Logo and Title
st.sidebar.markdown(
    '<div class="top-nav-logo" style="margin-bottom: 24px;">'
    '<span>📄</span> <span style="color: var(--text-color);">DOC</span>PRO'
    '</div>',
    unsafe_allow_html=True
)

# New Chat Action Button
if st.sidebar.button("➕ New Chat", key="new_chat_btn", use_container_width=True, type="primary"):
    new_id = str(uuid.uuid4())
    st.session_state.conversations[new_id] = {
        "title": f"Conversation {len(st.session_state.conversations) + 1}",
        "messages": [],
        "pinned": False,
        "created_at": time.time(),
        "model": config.GROQ_MODELS[0],
        "temperature": config.DEFAULT_TEMPERATURE,
        "max_tokens": config.DEFAULT_MAX_TOKENS,
        "top_k": config.TOP_K,
    }
    st.session_state.current_conv_id = new_id
    st.session_state.editing_conv_id = None
    st.rerun()

st.sidebar.markdown("<div style='margin-bottom: 12px;'></div>", unsafe_allow_html=True)

# Search input for past conversations
search_q = st.sidebar.text_input(
    "🔍 SEARCH CHATS...",
    value=st.session_state.search_query,
    placeholder="Search conversations...",
    label_visibility="collapsed"
)
st.session_state.search_query = search_q

# Render Chats sorted by Pinned, then Created Date
sorted_convs = sorted(
    st.session_state.conversations.items(),
    key=lambda x: (x[1].get("pinned", False), x[1].get("created_at", 0)),
    reverse=True
)

if search_q:
    sorted_convs = [
        item for item in sorted_convs
        if search_q.lower() in item[1]["title"].lower()
    ]

# History list
st.sidebar.markdown("<p style='font-size: 12px; font-weight: 600; color: var(--secondary-text); margin-bottom: 4px;'>CONVERSATIONS</p>", unsafe_allow_html=True)

for conv_id, conv in sorted_convs:
    is_active = (conv_id == active_conv_id)
    
    if st.session_state.editing_conv_id == conv_id:
        # Inline Rename textbox
        col_rename, col_save = st.sidebar.columns([3.1, 1.9])
        with col_rename:
            new_title = st.text_input(
                "Rename Title",
                value=conv["title"],
                key=f"rename_val_{conv_id}",
                label_visibility="collapsed"
            )
        with col_save:
            if st.button("💾 Save", key=f"save_title_{conv_id}", help="Save title", use_container_width=True):
                if new_title.strip():
                    conv["title"] = new_title.strip()
                st.session_state.editing_conv_id = None
                st.rerun()
    else:
        title_text = conv["title"]
        if len(title_text) > 22:
            title_text = title_text[:19] + "..."
            
        active_prefix = "💬 "
        if conv.get("pinned"):
            active_prefix = "📌 "
            
        btn_label = f"{active_prefix}{title_text}"
        
        if is_active:
            # Active chat displays a highlighted card title, with options row below
            st.sidebar.markdown(f"<div class='active-chat-title'>{btn_label}</div>", unsafe_allow_html=True)
            
            # Action buttons for active chat on a separate row to prevent overlapping
            col_pin, col_edit, col_del = st.sidebar.columns(3)
            with col_pin:
                pin_label = "📍 Unpin" if conv.get("pinned") else "📌 Pin"
                if st.button(pin_label, key=f"pin_{conv_id}", help="Toggle Pin Chat", use_container_width=True):
                    conv["pinned"] = not conv.get("pinned", False)
                    st.rerun()
            with col_edit:
                if st.button("✏️ Rename", key=f"edit_{conv_id}", help="Rename Chat", use_container_width=True):
                    st.session_state.editing_conv_id = conv_id
                    st.rerun()
            with col_del:
                if st.button("🗑️ Delete", key=f"del_{conv_id}", help="Delete Chat", use_container_width=True):
                    del st.session_state.conversations[conv_id]
                    if st.session_state.current_conv_id == conv_id:
                        remaining = list(st.session_state.conversations.keys())
                        st.session_state.current_conv_id = remaining[0] if remaining else None
                    st.rerun()
        else:
            # Inactive chats are clean selectable buttons
            if st.sidebar.button(btn_label, key=f"select_{conv_id}", use_container_width=True):
                st.session_state.current_conv_id = conv_id
                st.session_state.editing_conv_id = None
                st.rerun()

st.sidebar.divider()

# Model Settings Panel
with st.sidebar.expander("MODEL SETTINGS  ⚙️ ", expanded=False):
    # Dynamic API Key configuration if not in environment
    if not os.getenv("GROQ_API_KEY"):
        api_key_input = st.text_input(
            "Groq API Key",
            value=st.session_state.api_key,
            type="password",
            placeholder="gsk_...",
            help="Enter your Groq API Key. This will only be saved for this session."
        )
        if api_key_input != st.session_state.api_key:
            st.session_state.api_key = api_key_input
            st.rerun()

    active_conv["model"] = st.selectbox(
        "Model",
        config.GROQ_MODELS,
        index=config.GROQ_MODELS.index(active_conv.get("model", config.GROQ_MODELS[0])),
        key=f"model_{active_conv_id}"
    )
    active_conv["temperature"] = st.slider(
        "Temperature",
        0.0,
        1.0,
        float(active_conv.get("temperature", config.DEFAULT_TEMPERATURE)),
        0.05,
        key=f"temp_{active_conv_id}"
    )
    active_conv["max_tokens"] = st.slider(
        "Max Tokens",
        128,
        2048,
        int(active_conv.get("max_tokens", config.DEFAULT_MAX_TOKENS)),
        64,
        key=f"tokens_{active_conv_id}"
    )
    active_conv["top_k"] = st.slider(
        "Top K Chunks",
        1,
        8,
        int(active_conv.get("top_k", config.TOP_K)),
        key=f"topk_{active_conv_id}"
    )

# Document Drag & Drop Upload
st.sidebar.markdown("<p style='font-size: 12px; font-weight: 600; color: var(--secondary-text); margin-top: 12px; margin-bottom: 4px;'>DOCUMENT LOADER</p>", unsafe_allow_html=True)
uploads = st.sidebar.file_uploader(
    "Upload PDF, DOCX, or TXT",
    type=["pdf", "docx", "txt"],
    accept_multiple_files=True,
    label_visibility="collapsed",
    key=f"uploader_{st.session_state.uploader_key}"
)

# Process uploads
if uploads:
    any_processed = False
    for uploaded in uploads:
        file_bytes = uploaded.getvalue()
        file_hash = hashlib.sha256(file_bytes).hexdigest()
        
        known_info = st.session_state.indexed.get(uploaded.name, {})
        known_hash = known_info.get("hash") if isinstance(known_info, dict) else known_info
        
        if known_hash == file_hash:
            st.toast(f"{uploaded.name} is already indexed.")
            any_processed = True
            continue
            
        try:
            with st.spinner(f"Indexing {uploaded.name}..."):
                text = load_text(uploaded.name, file_bytes)
                chunks = chunk_text(text)
                
                if known_hash is not None:
                    store.delete_source(uploaded.name)
                    
                added = store.add_texts(chunks, source=uploaded.name)
                st.session_state.indexed[uploaded.name] = {
                    "hash": file_hash,
                    "size": len(file_bytes),
                    "chunks": added
                }
                
                st.toast(f"Indexed {added} chunks from {uploaded.name}!")
                any_processed = True
        except Exception as err:
            st.sidebar.error(f"Error indexing {uploaded.name}: {err}")

    if any_processed:
        st.session_state.uploader_key += 1
        st.rerun()

# Uploaded Files list (rendered as premium sidebar cards)
if st.session_state.indexed:
    st.sidebar.markdown("<p style='font-size: 11px; font-weight: 600; color: var(--secondary-text); margin-top: 12px; margin-bottom: 4px;'>ACTIVE DOCUMENTS</p>", unsafe_allow_html=True)
    for filename, info in list(st.session_state.indexed.items()):
        size_bytes = info.get("size", 0)
        size_str = format_size(size_bytes)
        chunk_count = info.get("chunks", "Unknown")
        
        # Deduce icon type based on file extension
        ext = filename.split(".")[-1].upper() if "." in filename else "TXT"
        icon_color = "#EF4444" if ext == "PDF" else ("#1E3A8A" if ext == "DOCX" else "#10B981")
        
        st.markdown(
            f"""
            <div class="file-item-card">
                <div style="display:flex; align-items:center; justify-content:space-between; width:100%;">
                    <div style="display:flex; align-items:center; gap:8px;">
                        <span class="file-pdf-icon" style="background-color: {icon_color};">{ext}</span>
                        <div>
                            <div class="file-card-title" title="{filename}">{filename}</div>
                            <div class="file-card-subtitle">{size_str} &middot; {chunk_count} chunks</div>
                        </div>
                    </div>
                    <div class="file-card-status">✓</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
        
        # Action columns for delete
        col_space_del, col_del_file = st.sidebar.columns([3, 3])
        with col_del_file:
            if st.button("Delete File", key=f"del_file_{filename}", use_container_width=True):
                store.delete_source(filename)
                del st.session_state.indexed[filename]
                st.toast(f"Removed {filename} from index.")
                st.rerun()

st.sidebar.divider()

# Footer Actions Row (Linear Named Buttons in Grid)
col_foot1, col_foot2 = st.sidebar.columns(2)
with col_foot1:
    theme_text = "🌙 Light" if st.session_state.theme == "light" else "☀️ Light Mode"
    if st.button(theme_text, key="theme_toggle_sidebar", help="Toggle Theme Mode", use_container_width=True):
        st.session_state.theme = "light" if st.session_state.theme == "dark" else "dark"
        st.rerun()
    if st.button("💬 Clear Chat", key="clear_chat_sidebar_btn", help="Clear Chat history", use_container_width=True):
        active_conv["messages"] = []
        st.toast("Conversation feed cleared.")
        st.rerun()
with col_foot2:
    if st.button("📁 Clear Docs", key="clear_all_files_btn", help="Clear all uploaded documents", use_container_width=True):
        store.reset()
        st.session_state.indexed = {}
        st.toast("Cleared all vectors & indexed documents.")
        st.rerun()
    if st.button("ℹ️ Info", key="about_sidebar_btn", help="Information about DOCPRO", use_container_width=True):
        st.toast("DOCPRO v2.0 - Redesigned premium RAG dashboard.")

st.sidebar.caption(f"Total Chunks: {store.count()}")


# -----------------------------------------------------------------------------
# TOP NAVIGATION BAR (MAIN CONTENT HEADER)
# -----------------------------------------------------------------------------
# Embedder fallback warning if active
if embedder_warning:
    st.warning(embedder_warning)

# Client configuration warning
if client is None:
    st.info("🔑 Please enter your Groq API Key in the sidebar settings to enable AI answers.")

# Persistent session state error messages
if "error_message" in st.session_state and st.session_state.error_message:
    st.error(st.session_state.error_message)
    st.session_state.error_message = None

col_logo, col_ready, col_avatar = st.columns([8, 1.5, 0.8])

with col_logo:
    st.markdown(
        "<div style='display:flex; align-items:baseline; gap:8px; margin-top:6px;'>"
        "<span style='font-family:var(--font-heading); font-weight:700; font-size:24px; color:var(--text-color);'>DOCPRO</span>"
        "<span style='font-size:13px; color:var(--secondary-text);'>Your AI Document Assistant</span>"
        "</div>",
        unsafe_allow_html=True
    )

with col_ready:
    status_label = "Ready" if client is not None else "Offline"
    st.markdown(
        f'<div class="ready-pill" style="margin-top:2px; margin-left:auto;"><span class="status-dot"></span>{status_label}</div>',
        unsafe_allow_html=True
    )

with col_avatar:
    st.markdown("<div class='user-avatar-pill' style='margin-left:auto; margin-top:2px;'>AS</div>", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# MAIN CHAT AREA
# -----------------------------------------------------------------------------
messages_list = active_conv.get("messages", [])

# Render EMPTY STATE screen if message history is empty
if not messages_list:
    st.markdown(
        """
        <div class="welcome-container">
            <div class="welcome-illustration">📚</div>
            <div class="welcome-title">Chat With Your Documents</div>
            <div class="welcome-subtitle">Upload PDFs, DOCX, or TXT files and ask questions powered by AI.</div>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    st.markdown("### 🚀 Quick Start Guide")
    st.markdown(
        "1. **Upload Documents** in the left sidebar uploader panel.\n"
        "2. **Ask queries** relating to the uploaded file contents in the input textbox at the bottom.\n"
        "3. **Switch models or temperatures** in the settings panels."
    )
    
    st.markdown("### 💡 Example Prompts")
    example_prompts = [
        "What is the main topic of the uploaded documents?",
        "Provide a detailed summary of the files.",
        "List the key dates or deadlines mentioned.",
    ]
    cols_prompts = st.columns(len(example_prompts))
    for idx, prompt in enumerate(example_prompts):
        with cols_prompts[idx]:
            if st.button(prompt, key=f"prompt_shortcut_{idx}", use_container_width=True):
                st.session_state.trigger_query = prompt
                st.rerun()

else:
    # Render messages from history
    for msg_idx, msg in enumerate(messages_list):
        role = msg["role"]
        content = msg["content"]
        timestamp = msg.get("timestamp", time.strftime("%H:%M"))
        
        with st.chat_message(role, avatar="👤" if role == "user" else "✨"):
            st.markdown(content)
            st.markdown(f"<span class='msg-timestamp'>{timestamp}</span>", unsafe_allow_html=True)
            
            if role == "assistant":
                if st.button("📋", key=f"copy_{msg_idx}", help="Copy response"):
                    st.toast("Copied message to clipboard!")


# -----------------------------------------------------------------------------
# CHAT INPUT AND INTERACTION LOGIC
# -----------------------------------------------------------------------------
# Resolve shortcuts or regeneration
triggered_query = st.session_state.pop("trigger_query", None)

# Core Chat Input box
question = st.chat_input("Ask anything about your uploaded documents...")
question = question or triggered_query

if question:
    # Append user question to history
    messages_list.append({
        "role": "user",
        "content": question,
        "timestamp": time.strftime("%H:%M")
    })
    st.rerun()

# -----------------------------------------------------------------------------
# ASSISTANT RESPONSE GENERATION (STREAMING)
# -----------------------------------------------------------------------------
if messages_list and messages_list[-1]["role"] == "user":
    user_query = messages_list[-1]["content"]
    
    with st.chat_message("assistant", avatar="✨"):
        # Loading State: searching DB
        status_placeholder = st.empty()
        status_placeholder.markdown(
            '<div class="thinking-container">'
            '<div class="thinking-dots">'
            '<div class="thinking-dot"></div>'
            '<div class="thinking-dot"></div>'
            '<div class="thinking-dot"></div>'
            '</div>'
            '<span>Searching ChromaDB...</span>'
            '</div>',
            unsafe_allow_html=True
        )
        
        # Retrieve relevant matching chunks from indexed files
        matches = []
        best_similarity = 0.0
        try:
            matches = store.search_all_sources(user_query, k=active_conv.get("top_k", config.TOP_K))
            if matches:
                best_similarity = max(match["similarity"] for match in matches)
        except Exception as err:
            matches = []
            
        # Loading State: embedding/thinking
        status_placeholder.markdown(
            '<div class="thinking-container">'
            '<div class="thinking-dots">'
            '<div class="thinking-dot"></div>'
            '<div class="thinking-dot"></div>'
            '<div class="thinking-dot"></div>'
            '</div>'
            '<span>Generating Response...</span>'
            '</div>',
            unsafe_allow_html=True
        )
        
        # Ground context decision - retrieve documents if matches are found
        use_rag = bool(matches)
        history = messages_list[:-1]
        success = True
        error_msg = None
        
        try:
            rag_messages = rag.build_messages(
                user_query,
                matches if use_rag else None,
                history,
                files=list(st.session_state.indexed.keys())
            )
        except Exception as err:
            error_msg = f"Could not prepare response context: {err}"
            success = False
        else:
            if client is None:
                error_msg = (
                    "Groq is not configured. Please add GROQ_API_KEY to your environment "
                    "to enable both document grounded chat and general-purpose queries."
                )
                success = False
            else:
                try:
                    # Stream answer from Groq using Streamlit's stream writer
                    reply = st.write_stream(
                        stream_answer(
                            client,
                            active_conv.get("model", config.GROQ_MODELS[0]),
                            rag_messages,
                            float(active_conv.get("temperature", config.DEFAULT_TEMPERATURE)),
                            int(active_conv.get("max_tokens", config.DEFAULT_MAX_TOKENS))
                        )
                    )
                except Exception as err:
                    error_msg = f"Could not get an answer from Groq: {err}"
                    success = False
                            
        status_placeholder.empty()
        
        if success:
            # Append generated answer to conversational history
            messages_list.append({
                "role": "assistant",
                "content": reply,
                "timestamp": time.strftime("%H:%M"),
                "matches": matches
            })
            st.rerun()
        else:
            # Revert history and pre-fill the chat input so user can try again
            if messages_list and messages_list[-1]["role"] == "user":
                messages_list.pop()
            st.session_state.trigger_query = user_query
            st.session_state.error_message = error_msg
            st.rerun()
