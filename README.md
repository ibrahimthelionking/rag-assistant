# 🛠️ Enterprise RAG Assistant

This repository contains a Retrieval-Augmented Generation (RAG) chatbot designed to answer questions based strictly on the documents you upload. It supports **PDF, Word (.docx), Text (.txt), and CSV** files.

## 🚀 Features
- **Multi-Format Ingestion:** Upload and process 4 different file types seamlessly.
- **Local Embeddings:** Uses `all-MiniLM-L6-v2` via `sentence-transformers` for free, private vector embeddings.
- **ChromaDB:** Stores document chunks and metadata in a persistent local vector database.
- **Smart Retrieval:** Uses semantic search with a similarity threshold to find the most relevant context.
- **Groq LLM:** Uses the blazing-fast `openai/gpt-oss-120b` model for generating answers based *only* on your documents.
- **Safety Guardrails:** Includes a `banned_words.txt` filter that blocks restricted language in both user questions and model answers.
- **Citations:** Every answer includes the source file name and page/row number.
- **Streamlit UI:** Features a clean chat interface, a knowledge base table, and a panel showing the retrieved chunks.

## 🧠 How it Works (The Pipeline)
1. **Load:** Reads PDF, DOCX, TXT, and CSV files.
2. **Chunk + Embed:** Splits text into 500-character chunks and generates vector embeddings locally.
3. **Store:** Saves the chunks and embeddings into ChromaDB (using `upsert` to prevent duplicates).
4. **Retrieve:** When you ask a question, it finds the top 4 most similar chunks.
5. **Generate:** The retrieved context is fed to the Groq LLM, which generates a cited answer.

## 💻 Run Locally
If you want to run this app on your own machine:
1. Clone the repository: `git clone https://github.com/your-username/rag-assistant.git`
2. Install dependencies: `pip install -r requirements.txt`
3. Set your API key as an environment variable: `export GROQ_API_KEY="your_key_here"`
4. Run the app: `streamlit run app.py`

*Note: The live app is deployed on Streamlit Community Cloud.*
