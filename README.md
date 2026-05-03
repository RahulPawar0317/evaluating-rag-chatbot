# IPL RAG with TruLens Evaluation

This project implements a Retrieval-Augmented Generation (RAG) system for answering questions about Indian Premier League (IPL) cricket matches, with comprehensive evaluation metrics using TruLens.

## Overview

The system retrieves relevant IPL match data from a vector database and generates answers using Ollama LLM, while evaluating the quality of responses through multiple feedback metrics.

## Features

- **Vector Database**: Chroma vector store for efficient document retrieval
- **LLM Integration**: Ollama-based language model (llama3.1:8b)
- **Evaluation Metrics**: Three key evaluation metrics powered by LiteLLM (Groq)
  - **Groundedness**: Measures how well the answer is grounded in the retrieved context
  - **Answer Relevance**: Evaluates if the answer directly addresses the user's question
  - **Context Relevance**: Assesses if the retrieved context is relevant to the query
- **Interactive Dashboard**: TruLens dashboard for visualizing evaluation results

## Project Structure

```
.
├── rag_with_evaluation.py      # Main script with RAG and evaluation setup
├── testing.py                  # Alternative version with improved error handling
├── ipl_match_data.csv          # IPL match dataset
├── chrome_ipl_db/              # Chroma vector database
│   └── chroma.sqlite3          # SQLite backend
└── README.md                   # This file
```

## Setup

### Prerequisites

- Python 3.8+
- Ollama installed and running
- Required Python packages (see `requirements.txt`)

### Installation

1. **Clone or download the project**

2. **Create a virtual environment** (optional but recommended):
   ```bash
   python -m venv venv
   source venv/Scripts/activate  # On Windows
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

   Key dependencies:
   - langchain-chroma
   - langchain-ollama
   - trulens-core
   - trulens-providers-litellm
   - pandas
   - numpy

4. **Set up Ollama models** (if not already installed):
   ```bash
   ollama pull mxbai-embed-large    # For embeddings
   ollama pull llama3.1:8b          # For LLM
   ```

5. **Set your API keys**:
   - Add your GROQ API key in the script:
     ```python
     os.environ["GROQ_API_KEY"] = "your-key-here"
     ```

## Usage

### Running the Evaluation

```bash
python rag_with_evaluation.py
```

This will:
1. Load IPL match data into Chroma vector database (first run only)
2. Execute test queries with the RAG system
3. Compute evaluation metrics using LiteLLM
4. Display results in the console
5. Launch the TruLens dashboard

### Interactive Dashboard

After running the script, the TruLens dashboard will open at:
```
http://localhost:<PORT>
```

The dashboard provides:
- Leaderboard view of all evaluation runs
- Detailed metrics for each query
- Visual analysis of feedback scores
- Record history

## How It Works

### RAG Pipeline

1. **Retrieval**: User query → Vector search → Top 5 relevant match documents
2. **Generation**: Retrieved context + Query → LLM → Answer
3. **Evaluation**: Answer + Context + Query → Evaluation metrics

### Evaluation Metrics

#### Groundedness
Checks if the generated answer is directly supported by the retrieved context. Scores range from 0-1.

#### Answer Relevance
Measures how well the answer addresses the original question. Scores range from 0-1.

#### Context Relevance
Evaluates how relevant each retrieved document is to the query. Averaged across all retrieved documents.

## Example Query

```python
test_queries = [
    "How many player of the matches does Virat Kohli have?"
]
```

Expected metrics:
- **Answer Relevance**: 1.0 (directly answers the question)
- **Groundedness**: 1.0 (answer supported by context)
- **Context Relevance**: 0.4+ (contextual relevance score)

## Configuration

### Modify Test Queries

Edit the `test_queries` list to test different questions:

```python
test_queries = [
    "Which team won the most matches?",
    "Who was the player of the match in match 5?",
    "List all matches won by Mumbai Indians"
]
```

### Adjust Retrieval Parameters

Modify the number of retrieved documents in the `retrieve()` method:

```python
retriever = vector_store.as_retriever(search_kwargs={"k": 10})  # Change k value
```

### Change Evaluation Models

Update the LiteLLM provider settings:

```python
provider = LiteLLM(model_engine="groq/another-model")
```

## Troubleshooting

### Dashboard closes immediately
Use `testing.py` instead, which includes proper error handling and keeps the dashboard open.

### Missing metrics in results
Ensure:
- TruSession is created before TruApp
- `session=session` is passed to TruApp initialization
- Wait a moment (2 seconds) for feedbacks to process

### Ollama model not found
Run:
```bash
ollama pull mxbai-embed-large
ollama pull llama3.1:8b
```

### LiteLLM cost calculation error
This is a harmless warning. The evaluation metrics are still computed correctly despite the cost calculation error.

## Files

- **rag_with_evaluation.py**: Main production script
- **testing.py**: Development version with improved error handling and dashboard management
- **ipl_match_data.csv**: IPL match dataset with columns for teams, winners, players of match, etc.

## Notes

- First run will create the Chroma database (~4 GB depending on dataset size)
- Evaluation runs are persisted in TruSession's database
- Press Ctrl+C in the terminal to exit the dashboard

## Future Improvements

- Add more evaluation metrics (e.g., faithfulness, relevance)
- Implement batch query evaluation
- Add custom feedback functions
- Export results to CSV/JSON
- Create multiple RAG variants for comparison

## License

This project is for educational purposes.

## Support

For issues with:
- **TruLens**: https://www.trulens.org/
- **Ollama**: https://ollama.ai/
- **LangChain**: https://python.langchain.com/
- **Groq API**: https://console.groq.com/docs/
