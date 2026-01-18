# 🤖 RAG-Powered Website Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that automatically scrapes website content and answers questions using a local LLM. Built with LangChain, ChromaDB, and Mistral-7B.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Flask](https://img.shields.io/badge/Flask-3.0+-green.svg)
![LangChain](https://img.shields.io/badge/LangChain-Latest-orange.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## 📋 Table of Contents

- [Features](#-features)
- [Architecture](#-architecture)
- [Prerequisites](#-prerequisites)
- [Installation](#-installation)
- [Configuration](#-configuration)
- [Usage](#-usage)
- [API Endpoints](#-api-endpoints)
- [Project Structure](#-project-structure)
- [Embedding Widget](#-embedding-the-chatbot-widget)
- [Troubleshooting](#-troubleshooting)
- [Contributing](#-contributing)
- [License](#-license)

## ✨ Features

- 🌐 **Auto Web Scraping**: Automatically crawls and extracts content from websites
- 🧠 **Local LLM**: Uses Mistral-7B quantized model - runs completely offline
- 🔍 **Semantic Search**: ChromaDB vector store for intelligent document retrieval
- 💬 **Conversational AI**: Context-aware responses based on retrieved documents
- 🎨 **Embeddable Widget**: Drop-in chatbot widget for any website
- 🚀 **REST API**: Flask-based API for easy integration
- 🔒 **Privacy First**: No data sent to external APIs

## 🏗 Architecture

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   Web Scraper   │────▶│  Text Splitter   │────▶│   Embeddings    │
│  (BeautifulSoup)│     │ (RecursiveText)  │     │ (HuggingFace)   │
└─────────────────┘     └──────────────────┘     └────────┬────────┘
                                                          │
                                                          ▼
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   Flask API     │◀────│   RetrievalQA    │◀────│    ChromaDB     │
│   (REST)        │     │   (LangChain)    │     │  (Vector Store) │
└────────┬────────┘     └────────┬─────────┘     └─────────────────┘
         │                       │
         ▼                       ▼
┌─────────────────┐     ┌──────────────────┐
│  Chat Widget    │     │   Mistral-7B     │
│  (HTML/CSS/JS)  │     │   (LlamaCpp)     │
└─────────────────┘     └──────────────────┘
```

## 📦 Prerequisites

- **Python**: 3.8 or higher
- **RAM**: 8GB minimum (16GB recommended)
- **Storage**: ~5GB for the LLM model
- **GPU**: Optional (supports CPU-only mode)

## 🚀 Installation

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/rag-website-chatbot.git
cd rag-website-chatbot
```

### 2. Create Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install flask flask-cors
pip install langchain langchain-community langchain-huggingface
pip install chromadb
pip install sentence-transformers
pip install llama-cpp-python
pip install beautifulsoup4 lxml requests
pip install python-dotenv
pip install ctransformers
```

Or install all at once:

```bash
pip install flask flask-cors langchain langchain-community langchain-huggingface chromadb sentence-transformers llama-cpp-python beautifulsoup4 lxml requests python-dotenv ctransformers
```

### 4. Download the LLM Model

Download a Mistral-7B GGUF model and place it in the `models/` directory:

```bash
mkdir models
# Download from HuggingFace (example):
# https://huggingface.co/TheBloke/Mistral-7B-v0.1-GGUF
# Place the .gguf file in models/
```

Recommended model: `mistral-7b-v0.1.Q4_K_M.gguf` (~4GB)

## ⚙️ Configuration

### Main Configuration (in `app.py`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ROOT_URL` | `https://www.walstartechnologies.com/` | Website to scrape |
| `CHUNK_SIZE` | `512` | Text chunk size for splitting |
| `CHUNK_OVERLAP` | `64` | Overlap between chunks |
| `EMBEDDING_MODEL_LOCAL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `LLM_MODEL_LOCAL_PATH` | `models/mistral-7b-v0.1.Q4_K_M.gguf` | Path to LLM |
| `N_GPU_LAYERS` | `0` | GPU layers (0 = CPU only) |
| `N_CTX` | `8192` | Context window size |
| `MAX_TOKENS` | `216` | Max response tokens |

### Environment Variables (optional)

Create a `.env` file:

```env
USER_AGENT=MyChatbot/1.0
```

## 🎯 Usage

### Start the Server

```bash
python app.py
```

The server will:
1. Discover and scrape all internal links from the target website
2. Split content into chunks and create embeddings
3. Store vectors in ChromaDB
4. Load the local LLM
5. Start the Flask API on `http://127.0.0.1:5000`

### Test the API

```bash
curl -X POST http://127.0.0.1:5000/api/get_response \
  -H "Content-Type: application/json" \
  -d '{"query": "What services do you offer?"}'
```

## 📡 API Endpoints

### `GET /`
Health check and status endpoint.

**Response:**
```json
{
  "message": "Chatbot API Backend",
  "status": "Ready",
  "loaded_model": "models/mistral-7b-v0.1.Q4_K_M.gguf",
  "data_source": "Scraped WordPress URLs"
}
```

### `POST /api/get_response`
Send a question and receive an AI-generated response.

**Request:**
```json
{
  "query": "What is your company about?"
}
```

**Response:**
```json
{
  "response": "Based on the website content, the company offers...",
  "sources": [
    {
      "source_identifier": "https://example.com/about",
      "title": "About Us",
      "content_preview": "We are a technology company..."
    }
  ]
}
```

## 📁 Project Structure

```
medichatbot/
├── app.py                 # Main Flask application with RAG pipeline
├── custom.py              # Alternative implementation with CTransformers
├── templates/
│   └── index.html         # Web interface template
├── htmlcss.css            # Chatbot widget styles
├── js_script.js           # Chatbot widget JavaScript
├── models/
│   └── mistral-7b-v0.1.Q4_K_M.gguf  # LLM model (download separately)
├── chroma_db/             # ChromaDB persistent storage
├── chroma_store/          # Alternative ChromaDB storage
├── my_llm_content/        # Additional document sources
├── Medical_data.pdf       # Sample medical data
├── scraped_data.json      # Cached scraped content
├── venv/                  # Python virtual environment
└── README.md              # This file
```

## 🎨 Embedding the Chatbot Widget

To embed the chatbot on any website, add the following to your HTML:

### 1. Add the CSS (in `<head>`)

```html
<link rel="stylesheet" href="path/to/htmlcss.css">
```

### 2. Add the HTML (before `</body>`)

```html
<button id="chatbot-toggle-button">Chat with Us!</button>

<div id="chatbot-popup" style="display: none;">
  <div id="chatbot-header">
    <span>Website Helper</span>
    <button id="chatbot-close-button">×</button>
  </div>
  <div id="chatbot-messages">
    <div class="bot-message">Hello! How can I help you?</div>
  </div>
  <div id="chatbot-input-area">
    <input type="text" id="chatbot-input" placeholder="Ask a question...">
    <button id="chatbot-send-button">Send</button>
  </div>
  <div id="chatbot-status">Ready</div>
</div>
```

### 3. Add the JavaScript (before `</body>`)

```html
<script src="path/to/js_script.js"></script>
```

### 4. Update the API URL

In `js_script.js`, update `FLASK_API_URL` to point to your server:

```javascript
const FLASK_API_URL = 'http://your-server-ip:5000/api/get_response';
```

## 🔧 Troubleshooting

### Common Issues

| Issue | Solution |
|-------|----------|
| **Model not found** | Ensure the GGUF file is in `models/` directory |
| **Out of memory** | Use a smaller quantized model (Q4_0 instead of Q4_K_M) |
| **Slow responses** | Enable GPU acceleration by setting `N_GPU_LAYERS > 0` |
| **CORS errors** | The API has CORS enabled; check your frontend URL |
| **Empty responses** | Verify the website URL is accessible and has scrapable content |

### GPU Acceleration

For NVIDIA GPUs, install CUDA-enabled llama-cpp-python:

```bash
CMAKE_ARGS="-DLLAMA_CUDA=on" pip install llama-cpp-python --force-reinstall --no-cache-dir
```

Then set `N_GPU_LAYERS` to a higher value (e.g., 35 for full GPU offload).

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [LangChain](https://github.com/langchain-ai/langchain) - LLM framework
- [ChromaDB](https://github.com/chroma-core/chroma) - Vector database
- [llama.cpp](https://github.com/ggerganov/llama.cpp) - Local LLM inference
- [Mistral AI](https://mistral.ai/) - Base model

---

<p align="center">
  Made with ❤️ using RAG Architecture
</p>
