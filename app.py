import os
import traceback
from flask import Flask, request, jsonify
from flask_cors import CORS
import os
os.environ['CLICOLOR'] = '0'

import requests
from bs4 import BeautifulSoup
import re 

# Langchain imports 
# from langchain_community.document_loaders import DirectoryLoader, TextLoader 
from langchain_core.documents import Document 

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import Chroma
from langchain_community.llms import LlamaCpp
from langchain.prompts import PromptTemplate

app = Flask(__name__)
CORS(app)



ROOT_URL = "https://www.walstartechnologies.com/"

def discover_internal_links(root_url):
    try:
        response = requests.get(root_url, headers=REQUESTS_HEADERS, timeout=15)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, 'lxml')
        all_links = set()

        for link_tag in soup.find_all('a', href=True):
            href = link_tag['href']
            if href.startswith("mailto:") or href.startswith("tel:") or href.startswith("#"):
                continue
            if href.startswith("/"):
                full_url = root_url.rstrip("/") + href
            elif href.startswith(root_url):
                full_url = href
            else:
                continue
            all_links.add(full_url.split("#")[0])  
        return list(all_links)

    except Exception as e:
        print(f"Error discovering internal links from {root_url}: {e}")
        return []


REQUESTS_HEADERS = {
    'User-Agent': 'MyChatbotScraper/1.0 (mycontact@example.com; +http://mybotinfo.com/scraper_policy)'
}



CHUNK_SIZE = 512
CHUNK_OVERLAP = 64
EMBEDDING_MODEL_LOCAL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL_LOCAL_PATH = "models/mistral-7b-v0.1.Q4_K_M.gguf"
N_GPU_LAYERS = 0
N_BATCH = 512
N_CTX = 8192
MAX_TOKENS = 216

qa_chain = None
models_loaded_successfully = False



def extract_text_from_wordpress_url_bs(url, headers):
    """
    Fetches a WordPress URL and extracts the main textual content using requests and BeautifulSoup.
    """
    try:
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, 'lxml') 

        main_content_area = None
        selectors_to_try = [
            'article', '.entry-content', '.post-content', '.page-content',
            '.td-post-content', '.content-area', 'main', '#content', '#main'
        ]
        for selector in selectors_to_try:
            if selector.startswith('.'): main_content_area = soup.find('div', class_=selector[1:])
            elif selector.startswith('#'): main_content_area = soup.find(id=selector[1:])
            else: main_content_area = soup.find(selector)
            if main_content_area: break

        if not main_content_area: main_content_area = soup.body
        if not main_content_area: return None, "Could not find body tag." # Should not happen

        elements_to_remove_selectors = [
            'script', 'style', 'nav', 'footer', 'aside', '.sidebar', '.comments-area',
            '.related-posts', '.site-header', '.site-footer', '.breadcrumb', '.post-meta',
            '.post-navigation', '.widget-area', '.wp-block-navigation', '.wp-block-template-part'
        ]
        for selector_str in elements_to_remove_selectors:
            for unwanted_element in main_content_area.select(selector_str):
                unwanted_element.decompose()

        text = main_content_area.get_text(separator=' ', strip=True)
        text = re.sub(r'\s\s+', ' ', text)
        
        page_title = soup.title.string if soup.title else "Unknown Title"
        return text, page_title

    except requests.exceptions.RequestException as e:
        print(f"Error fetching URL {url}: {e}")
        return None, f"Request Error: {e}"
    except Exception as e:
        print(f"An error occurred while processing {url}: {e}")
        return None, f"Processing Error: {e}"


def initialize_chatbot():
    global qa_chain, models_loaded_successfully
    if qa_chain is not None:
        print("Chatbot already initialized.")
        models_loaded_successfully = True
        return

    print("Initializing Local LLM chatbot with scraped WordPress content...")

    all_loaded_documents = []

    
    discovered_urls = discover_internal_links(ROOT_URL)
    if discovered_urls:
        print(f"Discovered {len(discovered_urls)} internal URLs to scrape.")
        for url in discovered_urls:
            if not url or not url.startswith(('http://', 'https://')):
                print(f"Skipping invalid URL: {url}")
                continue
            
            print(f"  Scraping: {url}...")
            scraped_text, page_title = extract_text_from_wordpress_url_bs(url, REQUESTS_HEADERS)
            
            if scraped_text:
                doc = Document(
                    page_content=scraped_text,
                    metadata={"source": url, "title": page_title}
                )
                all_loaded_documents.append(doc)
                print(f"    Successfully scraped and created document for: {url} (Title: {page_title})")
            else:
                print(f"    Failed to scrape or extract text from: {url} (Reason: {page_title})") # page_title here contains error
    else:
        print("No WordPress URLs provided for scraping.")


   


    if not all_loaded_documents:
        print(f"ERROR: No documents were loaded. Chatbot cannot be initialized.")
        models_loaded_successfully = False
        return
    print(f"Total documents loaded for processing: {len(all_loaded_documents)}")

    print("Splitting text...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    texts = text_splitter.split_documents(all_loaded_documents)
    if not texts:
        print("ERROR: No text chunks were created after splitting. Check loaded content and splitter settings.")
        models_loaded_successfully = False
        return
    print(f"Split into {len(texts)} chunks.")

    
    print(f"Creating local embeddings with {EMBEDDING_MODEL_LOCAL}...")
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_LOCAL,
            model_kwargs={'device': 'cuda' if N_GPU_LAYERS > 0 else 'cpu'}
        )
    except Exception as e:
        print(f"Error initializing HuggingFaceEmbeddings: {e}")
        traceback.print_exc()
        models_loaded_successfully = False
        return

    print("Creating Chroma vector store...")
    try:
        db = Chroma.from_documents(texts, embeddings)
    except Exception as e:
        print(f"Error creating/loading Chroma vector store: {e}")
        traceback.print_exc()
        models_loaded_successfully = False
        return

    print(f"Initializing LlamaCpp LLM from: {LLM_MODEL_LOCAL_PATH}...")
    if not os.path.exists(LLM_MODEL_LOCAL_PATH):
        print(f"ERROR: LLM model file not found at {LLM_MODEL_LOCAL_PATH}")
        models_loaded_successfully = False
        return
    try:
        llm = LlamaCpp(
            model_path=LLM_MODEL_LOCAL_PATH,
            n_gpu_layers=N_GPU_LAYERS,
            n_batch=N_BATCH,
            n_ctx=N_CTX,
            f16_kv=True,
            temperature=0.3,
            max_tokens=MAX_TOKENS,
            verbose=False,
        )
    except Exception as e:
        print(f"Error initializing LlamaCpp: {e}")
        traceback.print_exc()
        models_loaded_successfully = False
        return

    custom_prompt_template = """
    You are a helpful AI assistant knowledgeable about the provided content, which may come from various web pages or documents.
    Use ONLY the following pieces of context to answer the question at the end.
    If the answer cannot be found in the context, clearly state "I'm sorry, I cannot find information about that in the provided content."
    Do NOT make up an answer or use external knowledge.

    Your primary goal is to explain concepts from the context clearly and concisely IN YOUR OWN WORDS.
    Rephrase the information to make it understandable.
    Aim for a helpful and professional tone.

    Context:
    {context}

    Question: {question}

    Helpful Answer (based *only* on the provided content):
    """
    CUSTOM_QA_PROMPT = PromptTemplate(
        template=custom_prompt_template, input_variables=["context", "question"]
    )

    print("Creating RetrievalQA chain with LlamaCpp...")
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=db.as_retriever(search_kwargs={"k": 3}),
        return_source_documents=True,
        chain_type_kwargs={"prompt": CUSTOM_QA_PROMPT}
    )
    print("Chatbot Initialized Successfully with Local LLM using scraped WordPress and/or local content!")
    models_loaded_successfully = True



@app.route("/")
def home():
    status = "Ready" if models_loaded_successfully and qa_chain else "Initialization Failed or In Progress"
    data_source_info = "Scraped WordPress URLs"
   
    return jsonify({
        "message": "Chatbot API Backend",
        "status": status,
        "loaded_model": LLM_MODEL_LOCAL_PATH if models_loaded_successfully else None,
        "data_source": data_source_info
    })

@app.route("/api/get_response", methods=["POST"])
def get_bot_response_api():
    if request.is_json:
        data = request.get_json()
        query = data.get("query")
    else:
        query = request.form.get("query")

    if not query:
        return jsonify({"error": "Query parameter is missing."}), 400

    if not models_loaded_successfully or qa_chain is None:
        return jsonify({"error": "Chatbot is not ready or initialization failed. Please check server logs."}), 503

    print(f"API - Received query: {query}")
    try:
        result = qa_chain.invoke({"query": query})
        response_text = result.get('result', "Sorry, I couldn't find an answer based on the provided content.")
        
        sources_info = []
        if result.get('source_documents'):
            for doc in result['source_documents']:
            
                source_identifier = doc.metadata.get('source', 'N/A')
                source_title = doc.metadata.get('title', '') 
                sources_info.append({
                    "source_identifier": source_identifier,
                    "title": source_title,
                    "content_preview": doc.page_content[:150] + "..."
                })
        
        print(f"API - Generated response: {response_text}")
        return jsonify({
            "response": response_text,
            "sources": sources_info
            }), 200

    except Exception as e:
        print("---------- ERROR DURING LOCAL LLM CHAIN INVOCATION (API)! ----------")
        traceback.print_exc()
        error_message = f"An error occurred while processing your request: {str(e)[:150]}..."
        return jsonify({"error": error_message}), 500


if __name__ == "__main__":
    if not os.path.exists("models"):
        os.makedirs("models")
        print("Created 'models' directory. Please download your GGUF model file into it.")

    
    initialize_chatbot() 

    if not models_loaded_successfully:
        print("--------------------------------------------------------------------")
        print("CHATBOT INITIALIZATION FAILED. The API will report errors.")
        print("Please check the console output above for specific error messages.")
        print("Ensure your WordPress URLs are correct and accessible, and the LLM model is in 'models'.")
        print("Also, check the selectors in 'extract_text_from_wordpress_url_bs' if content isn't extracted well.")
        print("--------------------------------------------------------------------")
    else:
        print("--------------------------------------------------------------------")
        print("Chatbot initialized. API is ready to accept requests.")
        print(f"Listening on http://127.0.0.1:5000 (or http://0.0.0.0:5000 if host is set)")
        print("Main API endpoint: POST to /api/get_response")
        print("--------------------------------------------------------------------")

    app.run(host='0.0.0.0', debug=True, use_reloader=False)

    