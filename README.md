# AI RAG Chatbot

A retrieval-augmented generation (RAG) chatbot that answers questions about PDF documents using Mistral AI and LangChain.

## Features

- **PDF Processing**: Automatically loads and chunks PDF documents
- **Vector Search**: Uses FAISS for semantic document retrieval
- **AI-Powered Responses**: Integrates Mistral AI for intelligent answer generation
- **Web Interface**: Clean Streamlit UI for easy interaction
- **FastAPI Backend**: RESTful API for chat functionality

## Setup

### Requirements
- Python 3.8+
- Mistral AI API key

### Installation

1. Clone the repository
2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Create a `.env` file with your Mistral API key:
```
MISTRAL_API_KEY=your_api_key_here
```

4. Place your PDF file in the `documents/` folder

## Running

Start the FastAPI backend:
```bash
python app.py
```

In another terminal, launch the Streamlit frontend:
```bash
streamlit run frontend.py
```

Visit `http://localhost:8501` in your browser to chat with the bot.

## Project Structure

- `app.py` - FastAPI backend with RAG pipeline
- `frontend.py` - Streamlit chat interface
- `documents/` - PDF files for analysis
- `requirements.txt` - Python dependencies
