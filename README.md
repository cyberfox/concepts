# concepts

SillyTavern chat log clusterer — discover emergent themes in roleplay conversations.

Processes JSONL chat logs, embeds message chunks, and clusters them to report
concept groups that emerge across conversations.

## How it works
- Parses SillyTavern JSONL format
- Embeds messages using TF-IDF + SVD (lightweight, no GPU) or sentence-transformers
- Clusters with HDBSCAN
- Reports top terms per cluster

## Setup
```
pip install -r requirements.txt
python cluster-x.py <chat_log.jsonl>
```

## Requirements
- numpy, scikit-learn, hdbscan
- Optional: sentence-transformers (better quality, needs PyTorch)
- For GGUF embeddings: a local embedding model (not included, download separately)

## Test data
`test_data/` contains sample SillyTavern JSONL files for development.
