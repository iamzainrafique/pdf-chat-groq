import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Configure the web page
st.set_page_config(page_title="Chat with your PDF", page_icon="📄")
st.title("📄 Chat with your PDF")
st.caption("Retrieval-Augmented Generation (RAG) with Streamlit + Groq")

# 2. Verify that the Groq API key is stored safely in Streamlit Secrets
if "GROQ_API_KEY" not in st.secrets or not st.secrets["GROQ_API_KEY"]:
    st.error("Missing GROQ_API_KEY! Please add it in Streamlit Settings → Secrets.")
    st.stop()

client = Groq(api_key=st.secrets["GROQ_API_KEY"])

# 3. Fetch the live list of available chat models from Groq
@st.cache_data(ttl=3600)
def get_groq_models():
    try:
        models = client.models.list().data
        chat_models = [
            m.id for m in models
            if "whisper" not in m.id.lower() and "guard" not in m.id.lower()
        ]
        return sorted(chat_models)
    except Exception:
        return ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"]

# 4. Read PDF page by page and split into ~1,000-character chunks
def chunk_pdf(uploaded_file, chunk_size=1000, overlap=200):
    reader = PdfReader(uploaded_file)
    chunks = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = " ".join((page.extract_text() or "").split())
        if not text:
            continue
        start = 0
        while start < len(text):
            chunks.append({"page": page_num, "text": text[start:start + chunk_size]})
            start += chunk_size - overlap
    return chunks

# 5. Find the most relevant PDF chunks using TF-IDF similarity
def search_chunks(question, chunks, top_k=5):
    texts = [c["text"] for c in chunks]
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(texts + [question])
    scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
    best_indices = scores.argsort()[::-1][:top_k]
    return [chunks[i] for i in best_indices if scores[i] > 0]

# 6. Sidebar controls
with st.sidebar:
    st.header("📁 Documents")
    uploaded_pdf = st.file_uploader("Upload one PDF file", type=["pdf"])

    st.header("⚙️ Settings")
    models = get_groq_models()
    default_idx = models.index("llama-3.3-70b-versatile") if "llama-3.3-70b-versatile" in models else 0
    selected_model = st.selectbox("Groq model", models, index=default_idx)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.1)

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# 7. Stop until a PDF is uploaded
if not uploaded_pdf:
    st.info("Upload a PDF in the sidebar to get started.")
    st.stop()

# Reset chat when a new PDF is uploaded
if st.session_state.get("pdf_name") != uploaded_pdf.name:
    st.session_state.pdf_name = uploaded_pdf.name
    st.session_state.messages = []
    st.session_state.chunks = chunk_pdf(uploaded_pdf)

# Handle scanned PDFs with no selectable text
if not st.session_state.chunks:
    st.warning("This PDF has no readable text (it may be a scanned image). Please upload a text-based PDF.")
    st.stop()

# 8. Show previous chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 9. Handle new user questions
if user_question := st.chat_input("Ask a question about your PDF..."):
    st.session_state.messages.append({"role": "user", "content": user_question})
    with st.chat_message("user"):
        st.markdown(user_question)

    matches = search_chunks(user_question, st.session_state.chunks)

    if not matches:
        reply = "I could not find the answer to that question in the uploaded PDF."
    else:
        context = "\n\n".join([f"[Page {m['page']}]: {m['text']}" for m in matches])
        system_prompt = (
            "Answer the user's question using ONLY the provided PDF excerpts. "
            "Mention the page number(s) you used (e.g., Page 2). "
            "If the answer is not in the excerpts, say so clearly instead of guessing."
        )
        try:
            response = client.chat.completions.create(
                model=selected_model,
                temperature=temperature,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"PDF Excerpts:\n{context}\n\nQuestion: {user_question}"}
                ]
            )
            reply = response.choices[0].message.content
        except Exception as e:
            reply = f"Groq API error: {e}"

    with st.chat_message("assistant"):
        st.markdown(reply)
        if matches:
            with st.expander("Pages used"):
                for m in matches:
                    st.markdown(f"**Page {m['page']}:** {m['text'][:300]}...")

    st.session_state.messages.append({"role": "assistant", "content": reply})