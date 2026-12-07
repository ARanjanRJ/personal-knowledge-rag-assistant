import streamlit as st
from pathlib import Path
import tempfile
from ingest import SUPPORTED, load_chunks
from rag_engine import DEFAULT_INDEX_DIR, LocalVectorStore, generate_answer

st.set_page_config(page_title="Personal Knowledge RAG Assistant", page_icon="🧠", layout="wide")
st.title("🧠 Personal Knowledge Base Assistant")
st.caption("Search across your own documents and see which passages support an answer.")

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "source_names" not in st.session_state:
    st.session_state.source_names = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "index_load_attempted" not in st.session_state:
    st.session_state.index_load_attempted = False
if "persist_index" not in st.session_state:
    st.session_state.persist_index = True

if not st.session_state.index_load_attempted:
    st.session_state.index_load_attempted = True
    saved_index = DEFAULT_INDEX_DIR / "knowledge_index.npz"
    if saved_index.is_file():
        try:
            with st.spinner("Restoring your saved local knowledge base..."):
                st.session_state.vector_store = LocalVectorStore.load(DEFAULT_INDEX_DIR)
                st.session_state.source_names = sorted({c.source for c in st.session_state.vector_store.chunks})
        except Exception as exc:
            st.session_state.restore_error = str(exc)

with st.sidebar:
    st.header("Your documents")
    uploads = st.file_uploader(
        "Choose documents to add",
        type=[x.lstrip(".") for x in sorted(SUPPORTED)],
        accept_multiple_files=True,
        help="PDF, DOCX, TXT, Markdown, CSV and PPTX"
    )
    st.caption("Embeddings are generated locally on the machine running this app.")
    st.session_state.persist_index = st.checkbox(
        "Remember index on this device", value=st.session_state.persist_index,
        help="Save extracted text and embeddings in your local user folder so the index survives app restarts."
    )
    st.caption(f"Local index folder: `{DEFAULT_INDEX_DIR}`")
    if st.session_state.get("restore_error"):
        st.warning(f"Could not restore the saved index: {st.session_state.restore_error}")
    st.divider()
    st.header("How answers are generated")
    provider = st.selectbox("Provider", ["Groq", "Ollama"])
    if provider == "Groq":
        api_key = st.text_input("Groq API key", type="password")
        model_name = st.text_input("Groq model", value="llama-3.3-70b-versatile")
        ollama_url = "http://localhost:11434"
    else:
        api_key = ""
        ollama_url = st.text_input("Ollama URL", value="http://localhost:11434")
        model_name = st.text_input("Ollama model", value="llama3.2")
    top_k = st.slider("Retrieved passages", min_value=2, max_value=10, value=5)
    if st.button("Clear knowledge base", use_container_width=True):
        st.session_state.vector_store = None
        st.session_state.source_names = []
        st.session_state.chat_history = []
        saved_index = DEFAULT_INDEX_DIR / "knowledge_index.npz"
        if saved_index.exists():
            saved_index.unlink()
        st.rerun()

left, right = st.columns([1.25, 1])
with left:
    st.subheader("Add documents to your knowledge base")
    if uploads:
        if st.button("Index uploaded sources", type="primary", use_container_width=True):
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    temp_paths = []
                    for upload in uploads:
                        dest = Path(tmp) / Path(upload.name).name
                        dest.write_bytes(upload.getvalue())
                        temp_paths.append(dest)
                    chunks = load_chunks(temp_paths)
                    if not chunks:
                        st.warning("No extractable text found in these files.")
                    else:
                        with st.spinner("Loading local embedding model and indexing your sources..."):
                            store = LocalVectorStore()
                            store.add(chunks)
                        st.session_state.vector_store = store
                        st.session_state.source_names = sorted({c.source for c in chunks})
                        st.session_state.chat_history = []
                        if st.session_state.persist_index:
                            store.save(DEFAULT_INDEX_DIR)
                            st.success(f"Indexed and saved {len(chunks)} passages from {len(st.session_state.source_names)} sources on this device.")
                        else:
                            st.info("Index is available for this app session only; local persistence is turned off.")
                            st.success(f"Indexed {len(chunks)} passages from {len(st.session_state.source_names)} sources.")
            except Exception as exc:
                st.error(f"Could not index sources: {exc}")
    else:
        st.info("Upload one or more documents in the sidebar to build your knowledge base.")

    if st.session_state.source_names:
        st.markdown("**Indexed sources**")
        for source in st.session_state.source_names:
            st.write(f"📄 {source}")

with right:
    st.subheader("Ask a question")
    question = st.text_area("Your question", placeholder="What are the key decisions across my meeting notes?", height=120)
    ask = st.button("Find an answer with sources", type="primary", use_container_width=True,
                    disabled=st.session_state.vector_store is None)
    if ask:
        if not question.strip():
            st.warning("Type a question first.")
        else:
            try:
                with st.spinner("Retrieving relevant passages and generating a grounded answer..."):
                    retrieved = st.session_state.vector_store.search(question, top_k=top_k)
                    answer = generate_answer(question, retrieved, provider, api_key, ollama_url, model_name)
                st.session_state.chat_history.append({"question": question, "answer": answer, "sources": retrieved})
            except Exception as exc:
                st.error(f"Could not generate an answer: {exc}")

if st.session_state.chat_history:
    st.divider()
    st.subheader("Conversation")
    for turn in reversed(st.session_state.chat_history):
        with st.chat_message("user"):
            st.write(turn["question"])
        with st.chat_message("assistant"):
            st.markdown(turn["answer"])
            with st.expander("Passages used for this answer"):
                for i, (score, chunk) in enumerate(turn["sources"], 1):
                    st.markdown(f"**[{i}] {chunk.source} — {chunk.locator}** · similarity {score:.3f}")
                    st.write(chunk.text)

st.caption("The source labels point to passages found in your files. Please check the original document before relying on important details. Scanned-PDF text recognition is not included.")
st.caption("Privacy: when local persistence is enabled, extracted document text and embeddings are saved on the machine running this app. On a hosted deployment, that means the server, not your personal device.")
