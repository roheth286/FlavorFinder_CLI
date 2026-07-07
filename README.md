# FlavorFinder CLI

An intelligent command-line food recommendation system leveraging vector similarity search and Retrieval-Augmented Generation (RAG). The system features semantic search over a food dataset and integrates with the **Google Gemini API** for natural language conversational recommendations and query comparisons.

## Project Screenshot
![Chatbot Output](chatbot_output.png)

## Features
1. **Interactive Advanced Search (`interactive_search.py`)**: 
   - A ChromaDB-backed similarity search engine.
   - Allows search filtering by cuisine type, calorie limits, or combined parameters.
   - Features built-in search demonstrations to showcase filtering capabilities.
2. **Enhanced RAG Chatbot (`enhanced_rag_chatbot.py`)**:
   - Conversational CLI interface powered by Google Gemini (`gemini-2.5-flash`).
   - Retrieves relevant context from ChromaDB based on natural language query embeddings.
   - Generates natural, informative food suggestions complete with calorie counts, ingredients, and matching explanations.
   - Includes a comparison mode (`compare`) to compare two different food preference queries side-by-side using AI analysis.

---

## Getting Started

### Prerequisites
- Python 3.9+
- A Google Gemini API Key

### Installation

1. **Clone the repository** (or navigate to the workspace directory):
   ```bash
   cd Reccomendation_CLI
   ```

2. **Create and activate a virtual environment**:
   - **On Windows (PowerShell)**:
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **On macOS/Linux**:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**:
   Create a file named `.env` in the root of the project and add your Gemini API Key:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   ```

---

## How to Run

Before running the scripts, make sure your virtual environment is activated and your `.env` file is configured.

### 1. Run the RAG Chatbot
To launch the conversational RAG assistant:
```bash
python enhanced_rag_chatbot.py
```
*In the chatbot, you can type natural queries, `help` for info, `compare` to run side-by-side comparison of two cravings, or `quit` to exit.*

### 2. Run the Interactive Search
To launch the similarity search interface with calorie/cuisine filters and demo modes:
```bash
python interactive_search.py
```

---

## Project Structure

- `enhanced_rag_chatbot.py`: Entry point for the RAG-powered Gemini chatbot.
- `interactive_search.py`: Entry point for the advanced ChromaDB similarity search interface.
- `shared_functions.py`: Shared utilities for loading food data, building ChromaDB collections, and running vector queries.
- `FoodDataSet.json`: JSON database containing food items, ingredients, calories, cuisines, taste profiles, and nutritional factors.
- `requirements.txt`: List of Python packages required for the project.
- `.gitignore`: Specifies files and directories that git should ignore.
- `model/`:
  - `llm_service.py`: Integrates the Google Gemini API client and handles prompts for recommendation and comparison.
  - `cli_interface.py`: Handles terminal-based chat flows, printing formats, and comparison display grids.
  - `context_helper.py`: Formats retrieved search results into clear context prompts and provides robust fallback behaviors.
