
import streamlit as st
import os
import pandas as pd
import glob
from openai import OpenAI
from sentence_transformers import SentenceTransformer
import chromadb
from langchain_community.document_loaders import TextLoader, PyPDFLoader, Docx2txtLoader
import time

st.set_page_config(page_title="RAG Assistant", layout="wide")

# Load API Key from Streamlit Secrets (Hugging Face or Streamlit Cloud)
GROQ_API_KEY = st.secrets.get("GROQ_API_KEY")
if not GROQ_API_KEY:
    st.error("GROQ_API_KEY not found in Secrets.")
    st.stop()

client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=GROQ_API_KEY)

@st.cache_resource
def load_embedder():
    return SentenceTransformer('all-MiniLM-L6-v2')

embedder = load_embedder()

def get_embedding(text):
    return embedder.encode(text).tolist()

BANNED_WORDS = []
if os.path.exists("banned_words.txt"):
    with open("banned_words.txt", "r") as f:
        BANNED_WORDS = [line.strip().lower() for line in f if line.strip()]

# --- RAG FUNCTIONS ---
def load_documents(directory_path):
    documents = []
    for file_path in glob.glob(f"{directory_path}/*.txt") + glob.glob(f"{directory_path}/*.md"):
        try:
            loader = TextLoader(file_path)
            for doc in loader.load():
                documents.append({"content": doc.page_content, "metadata": {"source": os.path.basename(file_path), "type": "txt", "page_or_row": "N/A"}})
        except: pass
    for file_path in glob.glob(f"{directory_path}/*.pdf"):
        try:
            loader = PyPDFLoader(file_path)
            for i, doc in enumerate(loader.load()):
                documents.append({"content": doc.page_content, "metadata": {"source": os.path.basename(file_path), "type": "pdf", "page_or_row": f"Page {i+1}"}})
        except: pass
    for file_path in glob.glob(f"{directory_path}/*.docx"):
        try:
            loader = Docx2txtLoader(file_path)
            for doc in loader.load():
                documents.append({"content": doc.page_content, "metadata": {"source": os.path.basename(file_path), "type": "docx", "page_or_row": "N/A"}})
        except: pass
    for file_path in glob.glob(f"{directory_path}/*.csv"):
        try:
            df = pd.read_csv(file_path)
            for index, row in df.iterrows():
                row_text = " | ".join([f"{col}: {row[col]}" for col in df.columns])
                documents.append({"content": row_text, "metadata": {"source": os.path.basename(file_path), "type": "csv", "page_or_row": f"Row {index+1}"}})
        except: pass
    return documents

def recursive_split_text(text, max_chunk_size=500, overlap=50):
    separators = ["\n\n", "\n", " ", ""]
    def split_recursive(text_to_split, separators_list):
        if len(text_to_split) <= max_chunk_size or not separators_list: return [text_to_split]
        sep = separators_list[0]
        remaining_seps = separators_list[1:]
        splits = text_to_split.split(sep)
        chunks, current_chunk = [], ""
        for split in splits:
            if len(split) > max_chunk_size:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    current_chunk = ""
                chunks.extend(split_recursive(split, remaining_seps))
            else:
                potential_chunk = (current_chunk + sep + split) if current_chunk else split
                if len(potential_chunk) <= max_chunk_size: current_chunk = potential_chunk
                else:
                    if current_chunk: chunks.append(current_chunk.strip())
                    current_chunk = split
        if current_chunk: chunks.append(current_chunk.strip())
        return chunks
    raw_chunks = split_recursive(text, separators)
    refined_chunks = []
    for i, chunk in enumerate(raw_chunks):
        if i == 0: refined_chunks.append(chunk)
        else:
            overlap_prefix = raw_chunks[i-1][-overlap:] if len(raw_chunks[i-1]) > overlap else ""
            refined_chunks.append(overlap_prefix + " " + chunk)
    return refined_chunks

chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="rag_collection")

def search_database(query, top_k=4, similarity_threshold=0.15):
    query_embedding = get_embedding(query)
    results = collection.query(query_embeddings=[query_embedding], n_results=top_k, include=["documents", "metadatas", "distances"])
    filtered_results = []
    for i in range(len(results["ids"][0])):
        similarity = 1 - results["distances"][0][i]
        if similarity >= similarity_threshold:
            filtered_results.append({"content": results["documents"][0][i], "metadata": results["metadatas"][0][i], "similarity_score": similarity})
    return filtered_results

def check_banned_words(text):
    text_lower = text.lower()
    for word in BANNED_WORDS:
        if word in text_lower: return True
    return False

def rewrite_query(history, current_query):
    if not history: return current_query
    history_context = "\n".join([f"{role}: {msg}" for role, msg in history])
    system_prompt = "You are an expert conversational AI. Rewrite the latest follow-up question so it can be answered fully in isolation."
    user_prompt = f"History:\n{history_context}\n\nLatest Question:\n{current_query}\n\nRewritten standalone question:"
    response = client.chat.completions.create(model="openai/gpt-oss-120b", messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}], temperature=0)
    return response.choices[0].message.content.strip()

def run_conversational_rag(query, history, top_k=4):
    start_time = time.time()
    if check_banned_words(query):
        return "I'm sorry, but I cannot process this request as it contains restricted language.", 0.0, 0, []
    search_query = rewrite_query(history, query)
    retrieved_results = search_database(search_query, top_k=top_k)
    if not retrieved_results:
        return "I could not find relevant documentation in your uploaded files to answer this question.", 0.0, 0, []
    
    contexts = []
    for doc in retrieved_results:
        contexts.append(f"[Source: {doc['metadata']['source']}, {doc['metadata']['page_or_row']}]\nContent: {doc['content']}")
    context_block = "\n\n".join(contexts)

    system_instruction = "You are a helpful assistant. Use ONLY the retrieved context below to answer the user's question. If the context does not contain the answer, explicitly state: 'I don't know based on the provided documents.' Stay short and cite the source file and page/row number."
    user_prompt = f"Context:\n{context_block}\n\nQuestion: {search_query}"

    response = client.chat.completions.create(model="openai/gpt-oss-120b", messages=[{"role": "system", "content": system_instruction}, {"role": "user", "content": user_prompt}], temperature=0.2)
    answer = response.choices[0].message.content.strip()
    duration = time.time() - start_time
    total_tokens = response.usage.total_tokens

    if check_banned_words(answer):
        return "I apologize, but the generated response contained restricted language and was blocked.", duration, total_tokens, retrieved_results
    return answer, duration, total_tokens, retrieved_results

# --- UI ---
st.title("🛠️ Enterprise RAG Assistant")
st.markdown("Upload documents (PDF, DOCX, TXT, CSV), ingest them, and ask questions based ONLY on your files.")

tab1, tab2 = st.tabs(["📂 Knowledge Base", "💬 Chat"])

with tab1:
    st.header("Upload & Ingest Files")
    uploaded_files = st.file_uploader("Choose files", accept_multiple_files=True, type=['pdf', 'docx', 'txt', 'csv'])
    
    if st.button("Ingest Files"):
        if uploaded_files:
            os.makedirs("knowledge_base", exist_ok=True)
            for file in uploaded_files:
                file_path = os.path.join("knowledge_base", file.name)
                with open(file_path, "wb") as f:
                    f.write(file.getbuffer())
            
            docs = load_documents("knowledge_base")
            chunked_documents = []
            for doc in docs:
                chunks = recursive_split_text(doc["content"], max_chunk_size=500, overlap=50)
                for idx, chunk in enumerate(chunks):
                    meta = doc["metadata"].copy()
                    meta["chunk_id"] = idx
                    chunked_documents.append({"content": chunk, "metadata": meta})

            new_ids, new_embeddings, new_documents, new_metadatas = [], [], [], []
            seen_ids = set()
            for item in chunked_documents:
                chunk_id = f"{item['metadata']['source']}_chunk_{item['metadata']['chunk_id']}"
                if chunk_id not in seen_ids:
                    seen_ids.add(chunk_id)
                    new_ids.append(chunk_id)
                    new_documents.append(item["content"])
                    new_metadatas.append(item["metadata"])
                    new_embeddings.append(get_embedding(item["content"]))

            if new_ids:
                collection.upsert(ids=new_ids, embeddings=new_embeddings, documents=new_documents, metadatas=new_metadatas)
                st.success(f"✅ Ingested {len(new_ids)} chunks.")
            else:
                st.warning("No chunks created.")
        else:
            st.warning("Please upload files first.")

    st.subheader("Current Knowledge Base")
    results = collection.get(include=["metadatas"])
    sources = set()
    for meta in results["metadatas"]:
        sources.add(f"{meta['source']} ({meta['type']})")
    if sources:
        st.dataframe(pd.DataFrame(list(sources), columns=["Files in Knowledge Base"]))
    else:
        st.info("Knowledge base is empty.")

with tab2:
    st.header("Chat with your Documents")
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    if prompt := st.chat_input("Ask a question..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                history = [(m["role"], m["content"]) for m in st.session_state.messages[:-1]]
                answer, latency, tokens, retrieved = run_conversational_rag(prompt, history)
                st.markdown(answer)
                
                with st.expander("📊 Retrieved Chunks & Diagnostics"):
                    st.write(f"⏱️ Latency: {latency:.2f}s | 🪙 Tokens: {tokens}")
                    for i, r in enumerate(retrieved):
                        st.markdown(f"**[{i+1}] Source: {r['metadata']['source']} ({r['metadata']['page_or_row']})**")
                        st.caption(f"Similarity: {r['similarity_score']:.3f}")
                        st.text(r['content'])
        
        st.session_state.messages.append({"role": "assistant", "content": answer})
