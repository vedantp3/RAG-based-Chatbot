import os
import traceback
import requests
from flask import Flask, request, jsonify
from bs4 import BeautifulSoup
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings  # Updated import
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from ctransformers import AutoModelForCausalLM
from langchain_community.llms import CTransformers
from dotenv import load_dotenv
from flask_cors import CORS

# Load environment variables
load_dotenv()

# Configuration
CHROMA_DB_PATH = "chroma_store"
EMBEDDING_MODEL = "intfloat/e5-small-v2"
GGUF_MODEL_PATH = "models/mistral-7b-v0.1.Q4_K_M.gguf"
USER_AGENT = os.getenv("USER_AGENT", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/114.0 Safari/537.36")
SCRAPE_URLS = [
    "https://www.walstartechnologies.com/contact/",
    "https://www.walstartechnologies.com/about/",       
    "https://www.walstartechnologies.com/our-team/",
    "https://www.walstartechnologies.com/hire-wordpress-developer/",
    "https://www.walstartechnologies.com/hire-shopify-developer/",
    "https://www.walstartechnologies.com/hire-quality-analyst/",
    "https://www.walstartechnologies.com/hire-graphic-designer/",
    "https://www.walstartechnologies.com/hire-full-stack-developer/",
    "https://www.walstartechnologies.com/hire-python-developer/",
    "https://www.walstartechnologies.com/hire-flutter-developer/",
    "https://www.walstartechnologies.com/hire-laravel-developer/",
    "https://www.walstartechnologies.com/services/",
    "https://www.walstartechnologies.com/web-development/",
    "https://www.walstartechnologies.com/erp-crm-development/",
    "https://www.walstartechnologies.com/ux-design/"
]

# Initialize app
app = Flask(__name__)
CORS(app) 

# Load embeddings
print("[INFO] Loading embeddings...")
embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

# Load LLM
print("[INFO] Loading LLM...")
llm = CTransformers(
    model=GGUF_MODEL_PATH,
    model_type="llama",
    config={"max_new_tokens": 512, "temperature": 0.7}
)

# Helper: Scrape text from a webpage
def scrape_text_from_url(url):
    try:
        print(f"[SCRAPE] Fetching {url}")
        headers = {"User-Agent": USER_AGENT}
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()

        soup = BeautifulSoup(response.content, "html.parser")
        text = soup.get_text(separator=" ", strip=True)
        return text

    except Exception as e:
        print(f"[ERROR] Failed to scrape {url}: {e}")
        return None

# Step 1: Crawl & Vectorize
print("[INFO] Scraping and creating documents...")
documents = []
for url in SCRAPE_URLS:
    text = scrape_text_from_url(url)
    if text:
        documents.append(Document(page_content=text, metadata={"source": url}))

if not documents:
    raise RuntimeError("No documents were scraped. Please check your URLs or network connection.")

# Split documents
splitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=50)
docs = splitter.split_documents(documents)

# Vector store
print("[INFO] Building vector database...")
db = Chroma.from_documents(docs, embeddings, persist_directory=CHROMA_DB_PATH)

retriever = db.as_retriever()

# RAG chain (basic)
def get_answer(query):
    try:
        docs = retriever.invoke(query)
        context = "\n\n".join([doc.page_content for doc in docs])
        prompt = f"""Answer the question based on the context below:\n\nContext:\n{context}\n\nQuestion: {query}\n\nAnswer:"""
        return llm.invoke(prompt)
    except Exception as e:
        return f"[ERROR] Failed to generate response: {str(e)}"

# API endpoint
@app.route("/api/get_response", methods=["POST"])
def chat():
    try:
        data = request.get_json()
        query = data.get("query") if data else None
        if not query:
            return jsonify({"error": "Missing query"}), 400

        response = get_answer(query)
        return jsonify({"response": response})

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

# Status check
@app.route("/", methods=["GET"])
def home():
    return jsonify({"status": "Chatbot is running!"})

# Start server
if __name__ == "__main__":
    print("✅ Chatbot ready with auto-crawl and GPU acceleration.")
    app.run(host="0.0.0.0", port=5000, debug=True)
