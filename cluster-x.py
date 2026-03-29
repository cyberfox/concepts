#!/usr/bin/env python3
"""
Concept Cluster Discovery Tool

Processes chat logs (SillyTavern JSONL format), embeds message chunks,
clusters them, and reports emergent concept groups.

Uses TF-IDF + SVD for embeddings by default (lightweight, no GPU needed).
Optionally use sentence-transformers for better semantic quality.
"""

import json
import re
import sys
import time
import hashlib
from pathlib import Path
from dataclasses import dataclass
from collections import defaultdict, Counter
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
import hdbscan


@dataclass
class Chunk:
    """A chunk of text with metadata."""
    text: str
    source_file: str
    message_index: int
    is_user: bool
    chunk_index: int = 0


def parse_sillytavern_jsonl(filepath: Path) -> list[dict]:
    """Parse a SillyTavern JSONL file, returning message objects."""
    messages = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if 'mes' in obj:
                    messages.append(obj)
            except json.JSONDecodeError as e:
                print(f"Warning: Failed to parse line {i} in {filepath}: {e}", file=sys.stderr)
    return messages


def split_on_markdown_headers(text: str) -> list[str]:
    """Split text on markdown headers, keeping header with content."""
    pattern = r'(?=^#{1,6}\s+.+$)'
    parts = re.split(pattern, text, flags=re.MULTILINE)
    return [p.strip() for p in parts if p.strip()]


def split_on_paragraphs(text: str) -> list[str]:
    """Split text on double newlines (paragraph breaks)."""
    parts = re.split(r'\n\s*\n', text)
    return [p.strip() for p in parts if p.strip()]


def split_on_sentences(text: str) -> list[str]:
    """Split text into sentences (approximate)."""
    # Handle common abbreviations to avoid false splits
    text = re.sub(r'\b(Mr|Mrs|Ms|Dr|Prof|Sr|Jr|vs|etc|e\.g|i\.e)\.\s', r'\1<PERIOD> ', text)
    
    # Split on sentence-ending punctuation followed by space and capital
    parts = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
    
    # Restore periods
    parts = [p.replace('<PERIOD>', '.') for p in parts]
    return [p.strip() for p in parts if p.strip()]


def chunk_message(msg: dict, source_file: str, msg_index: int,
                  min_chunk_len: int = 50, chunk_method: str = 'section') -> list[Chunk]:
    """
    Convert a message to one or more chunks.
    
    Args:
        msg: Message dict with 'mes' and 'is_user' fields
        source_file: Path to source file
        msg_index: Index of message in file
        min_chunk_len: Minimum chunk length in characters
        chunk_method: How to split messages:
            - 'message': Keep whole message as one chunk
            - 'section': Split on markdown headers (default)
            - 'paragraph': Split on double newlines
            - 'sentence': Split into sentences
    """
    text = msg.get('mes', '')
    is_user = msg.get('is_user', False)

    if not text.strip():
        return []

    # Choose splitting method
    if chunk_method == 'message':
        parts = [text]
    elif chunk_method == 'paragraph':
        parts = split_on_paragraphs(text)
    elif chunk_method == 'sentence':
        parts = split_on_sentences(text)
    else:  # 'section' (default)
        parts = split_on_markdown_headers(text)
        if len(parts) <= 1:
            parts = [text]

    chunks = []
    for i, part in enumerate(parts):
        if len(part) >= min_chunk_len:
            chunks.append(Chunk(
                text=part,
                source_file=source_file,
                message_index=msg_index,
                is_user=is_user,
                chunk_index=i
            ))

    return chunks


def load_and_chunk_files(filepaths: list[Path], min_chunk_len: int = 50,
                         chunk_method: str = 'section') -> list[Chunk]:
    """Load all files and return list of chunks."""
    all_chunks = []

    for filepath in filepaths:
        messages = parse_sillytavern_jsonl(filepath)
        for msg_idx, msg in enumerate(messages):
            chunks = chunk_message(msg, str(filepath), msg_idx, min_chunk_len, chunk_method)
            all_chunks.extend(chunks)

    return all_chunks


def deduplicate_chunks(chunks: list[Chunk], normalize_text: bool = False) -> tuple[list[Chunk], int]:
    """
    Remove duplicate chunks based on text content.
    
    Args:
        chunks: List of chunks to deduplicate
        normalize_text: If True, normalize whitespace/case before comparing
        
    Returns:
        (deduplicated_chunks, num_duplicates_removed)
    """
    seen_hashes = set()
    unique_chunks = []
    duplicates = 0
    
    for chunk in chunks:
        text = chunk.text
        if normalize_text:
            # Normalize: lowercase, collapse whitespace
            text = ' '.join(text.lower().split())
        
        text_hash = hashlib.sha256(text.encode('utf-8')).hexdigest()
        
        if text_hash not in seen_hashes:
            seen_hashes.add(text_hash)
            unique_chunks.append(chunk)
        else:
            duplicates += 1
    
    return unique_chunks, duplicates


def save_embeddings(filepath: Path, chunks: list[Chunk], embeddings: np.ndarray):
    """
    Save embeddings and chunk metadata to disk for reuse.
    
    Creates two files:
    - filepath.npy: numpy array of embeddings
    - filepath.json: chunk metadata
    """
    # Save embeddings
    np.save(str(filepath) + '.npy', embeddings)
    
    # Save chunk metadata
    chunk_data = [
        {
            'text': c.text,
            'source_file': c.source_file,
            'message_index': c.message_index,
            'is_user': c.is_user,
            'chunk_index': c.chunk_index
        }
        for c in chunks
    ]
    
    with open(str(filepath) + '.json', 'w', encoding='utf-8') as f:
        json.dump(chunk_data, f)
    
    print(f"Saved {len(chunks)} embeddings to {filepath}.npy/.json")


def load_embeddings(filepath: Path) -> tuple[list[Chunk], np.ndarray]:
    """
    Load embeddings and chunk metadata from disk.
    
    Returns:
        (chunks, embeddings)
    """
    # Load embeddings
    embeddings = np.load(str(filepath) + '.npy')
    
    # Load chunk metadata
    with open(str(filepath) + '.json', 'r', encoding='utf-8') as f:
        chunk_data = json.load(f)
    
    chunks = [
        Chunk(
            text=c['text'],
            source_file=c['source_file'],
            message_index=c['message_index'],
            is_user=c['is_user'],
            chunk_index=c['chunk_index']
        )
        for c in chunk_data
    ]
    
    print(f"Loaded {len(chunks)} embeddings from {filepath}.npy/.json")
    return chunks, embeddings


def print_stats(chunks: list[Chunk], target_tokens: int = 50000):
    """
    Print statistics about chunks and estimate optimal cluster count.
    
    Args:
        chunks: List of chunks
        target_tokens: Target tokens per cluster for summarization
    """
    CHARS_PER_TOKEN = 4
    
    total_chars = sum(len(c.text) for c in chunks)
    total_tokens_est = total_chars // CHARS_PER_TOKEN
    
    chunk_sizes = [len(c.text) for c in chunks]
    avg_chunk_chars = total_chars // len(chunks) if chunks else 0
    avg_chunk_tokens = avg_chunk_chars // CHARS_PER_TOKEN
    
    min_chunk = min(chunk_sizes) if chunk_sizes else 0
    max_chunk = max(chunk_sizes) if chunk_sizes else 0
    median_chunk = sorted(chunk_sizes)[len(chunk_sizes)//2] if chunk_sizes else 0
    
    user_chunks = sum(1 for c in chunks if c.is_user)
    asst_chunks = len(chunks) - user_chunks
    
    # Estimate clusters needed for target token budget
    target_chars = target_tokens * CHARS_PER_TOKEN
    estimated_clusters = max(1, total_chars // target_chars)
    avg_chunks_per_cluster = len(chunks) // estimated_clusters if estimated_clusters else len(chunks)
    
    print("\n" + "=" * 60)
    print("CHUNK STATISTICS")
    print("=" * 60)
    print(f"Total chunks: {len(chunks):,}")
    print(f"  User: {user_chunks:,}")
    print(f"  Assistant: {asst_chunks:,}")
    print()
    print(f"Total content: ~{total_tokens_est:,} tokens ({total_chars:,} chars)")
    print()
    print(f"Chunk sizes (chars):")
    print(f"  Min: {min_chunk:,}")
    print(f"  Max: {max_chunk:,}")
    print(f"  Median: {median_chunk:,}")
    print(f"  Average: {avg_chunk_chars:,} (~{avg_chunk_tokens} tokens)")
    print()
    print(f"For ~{target_tokens:,} tokens per cluster:")
    print(f"  Suggested --num-clusters: {estimated_clusters}")
    print(f"  Avg chunks per cluster: ~{avg_chunks_per_cluster}")
    print("=" * 60)


def embed_chunks_tfidf(chunks: list[Chunk], n_components: int = 100) -> np.ndarray:
    """
    Generate embeddings using TF-IDF + SVD (Latent Semantic Analysis).
    
    Lightweight alternative to neural embeddings. Works surprisingly well
    for topic/concept clustering.
    """
    texts = [c.text for c in chunks]
    print(f"Vectorizing {len(texts)} chunks with TF-IDF...")

    vectorizer = TfidfVectorizer(
        max_features=10000,
        stop_words='english',
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95
    )

    tfidf_matrix = vectorizer.fit_transform(texts)

    n_components = min(n_components, tfidf_matrix.shape[1] - 1, len(texts) - 1)
    if n_components < 2:
        print("Warning: Too few documents/features for SVD, using raw TF-IDF", file=sys.stderr)
        return normalize(tfidf_matrix.toarray())

    print(f"Reducing to {n_components} dimensions with SVD...")
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    embeddings = svd.fit_transform(tfidf_matrix)
    embeddings = normalize(embeddings)

    return embeddings


def embed_chunks_transformers(chunks: list[Chunk], model_name: str = 'all-MiniLM-L6-v2') -> np.ndarray:
    """Generate embeddings using sentence-transformers (better quality, needs more deps)."""
    from sentence_transformers import SentenceTransformer

    print(f"Loading model: {model_name}")
    model = SentenceTransformer(model_name)

    texts = [c.text for c in chunks]
    print(f"Embedding {len(texts)} chunks...")
    embeddings = model.encode(texts, show_progress_bar=True)

    return embeddings


def embed_chunks_openai_compat(chunks: list[Chunk], 
                                base_url: str,
                                model_name: str = None,
                                batch_size: int = 10,
                                retry_delay: float = 1.0,
                                max_retries: int = 3) -> np.ndarray:
    """
    Generate embeddings using an OpenAI-compatible API endpoint.
    
    Works with:
    - llama.cpp server (with --embedding flag)
    - Ollama (ollama serve)
    - LM Studio
    - LocalAI
    - vLLM
    - Any OpenAI-compatible server
    
    Args:
        chunks: List of text chunks to embed
        base_url: API base URL (e.g., "http://localhost:8080/v1/embeddings")
        model_name: Model name to request (some servers ignore this)
        batch_size: How many texts to embed per request
        retry_delay: Seconds to wait between retries
        max_retries: Maximum retry attempts per batch
    """
    texts = [c.text for c in chunks]
    all_embeddings = []
    
    # Ensure URL ends correctly
    if not base_url.endswith('/embeddings'):
        base_url = base_url.rstrip('/') + '/v1/embeddings'
    
    print(f"Embedding {len(texts)} chunks via {base_url}")
    if model_name:
        print(f"  Model: {model_name}")
    print(f"  Batch size: {batch_size}")
    
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        batch_num = i // batch_size + 1
        total_batches = (len(texts) + batch_size - 1) // batch_size
        
        print(f"  Batch {batch_num}/{total_batches}...", end=" ", flush=True)
        
        # Build request payload
        payload = {"input": batch}
        if model_name:
            payload["model"] = model_name
        
        data = json.dumps(payload).encode('utf-8')
        
        # Retry loop
        for attempt in range(max_retries):
            try:
                req = Request(
                    base_url,
                    data=data,
                    headers={"Content-Type": "application/json"}
                )
                
                with urlopen(req, timeout=120) as response:
                    result = json.loads(response.read().decode('utf-8'))
                
                # Extract embeddings (OpenAI format)
                batch_embeddings = [item["embedding"] for item in result["data"]]
                all_embeddings.extend(batch_embeddings)
                print("done")
                break
                
            except HTTPError as e:
                print(f"HTTP {e.code}", end=" ")
                if attempt < max_retries - 1:
                    print(f"retrying in {retry_delay}s...")
                    time.sleep(retry_delay)
                else:
                    print("failed!")
                    raise RuntimeError(f"Failed to embed batch {batch_num}: {e}")
                    
            except URLError as e:
                print(f"Connection error: {e.reason}", end=" ")
                if attempt < max_retries - 1:
                    print(f"retrying in {retry_delay}s...")
                    time.sleep(retry_delay)
                else:
                    print("failed!")
                    raise RuntimeError(f"Failed to connect to {base_url}: {e}")
                    
            except (json.JSONDecodeError, KeyError) as e:
                print(f"Parse error: {e}")
                raise RuntimeError(f"Unexpected response format from {base_url}")
    
    embeddings = np.array(all_embeddings)
    
    # Normalize for cosine similarity
    embeddings = normalize(embeddings)
    
    print(f"  Embedding dimension: {embeddings.shape[1]}")
    return embeddings


def cluster_embeddings(embeddings: np.ndarray,
                       method: str = 'hdbscan',
                       min_cluster_size: int = 3,
                       min_samples: int = 2,
                       num_clusters: int = 10) -> np.ndarray:
    """
    Cluster embeddings using specified method.
    
    Args:
        embeddings: numpy array of embeddings
        method: 'hdbscan' (density-based), 'kmeans' (equal partitions), or 'gmm' (variable sizes)
        min_cluster_size: HDBSCAN param - minimum points per cluster
        min_samples: HDBSCAN param - density threshold
        num_clusters: KMeans/GMM param - number of clusters to create
        
    Returns:
        Array of cluster labels
    """
    print(f"Clustering {len(embeddings)} embeddings with {method}...")

    if method == 'kmeans':
        clusterer = KMeans(
            n_clusters=num_clusters,
            random_state=42,
            n_init=10
        )
        labels = clusterer.fit_predict(embeddings)
        print(f"  Created {num_clusters} clusters")
    
    elif method == 'gmm':
        clusterer = GaussianMixture(
            n_components=num_clusters,
            random_state=42,
            covariance_type='full',  # Allows different shapes/sizes
            n_init=3
        )
        labels = clusterer.fit_predict(embeddings)
        
        # Report cluster sizes
        unique, counts = np.unique(labels, return_counts=True)
        sizes = sorted(counts, reverse=True)
        print(f"  Created {num_clusters} clusters, sizes: {sizes[:10]}{'...' if len(sizes) > 10 else ''}")
        
    else:  # hdbscan
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric='euclidean',
            cluster_selection_method='eom'
        )
        labels = clusterer.fit_predict(embeddings)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = (labels == -1).sum()
        print(f"  Found {n_clusters} clusters, {n_noise} noise points")
    
    return labels


def extract_cluster_keywords(chunks: list[Chunk], top_n: int = 10) -> list[str]:
    """
    Extract distinguishing keywords from a set of chunks.
    
    Uses TF-IDF to find terms that are common in this cluster
    but would be relatively distinctive.
    """
    if not chunks:
        return []
    
    texts = [c.text for c in chunks]
    
    # Simple tokenization: lowercase, split on non-alpha, filter short/stopwords
    all_words = []
    for text in texts:
        words = re.findall(r'[a-zA-Z]{3,}', text.lower())
        words = [w for w in words if w not in ENGLISH_STOP_WORDS and len(w) > 3]
        all_words.extend(words)
    
    # Count and return top terms
    word_counts = Counter(all_words)
    return [word for word, count in word_counts.most_common(top_n)]


def summarize_cluster_llm(chunks: list[Chunk], 
                          base_url: str,
                          model_name: str = None,
                          num_samples: int = 10,
                          token_budget: int = None) -> str:
    """
    Use an LLM to summarize what a cluster of chunks have in common.
    
    Args:
        chunks: All chunks in the cluster
        base_url: OpenAI-compatible chat API base URL
        model_name: Model to request (optional)
        num_samples: Max number of sample chunks (used if token_budget not set)
        token_budget: Max tokens for samples (overrides num_samples if set)
    
    Returns:
        A short theme/topic description
    """
    # Estimate tokens as chars / 4 (rough approximation)
    CHARS_PER_TOKEN = 4
    
    # Base prompt template (without samples)
    prompt_template = """Below are text samples that have been clustered together based on semantic similarity. 
Your task is to identify the common theme or topic that connects them.

Respond with ONLY a short phrase (3-8 words) that describes the shared theme. 
Do not explain your reasoning. Just the theme.

SAMPLES:
{samples}

THEME:"""
    
    # Calculate budget for samples
    if token_budget:
        # Reserve ~200 tokens for prompt template and response
        sample_budget_chars = (token_budget - 200) * CHARS_PER_TOKEN
    else:
        # Use num_samples with 1500 chars each as default
        sample_budget_chars = num_samples * 1500
    
    # Build samples until we hit budget
    sample_texts = []
    total_chars = 0
    
    for chunk in chunks:
        sample_text = f"[{'User' if chunk.is_user else 'Assistant'}]: {chunk.text}"
        
        # Check if adding this would exceed budget
        if total_chars + len(sample_text) + 10 > sample_budget_chars:  # +10 for separator
            break
            
        sample_texts.append(sample_text)
        total_chars += len(sample_text) + 10
    
    if not sample_texts:
        # At minimum, include one truncated sample
        sample_texts = [f"[{'User' if chunks[0].is_user else 'Assistant'}]: {chunks[0].text[:1000]}"]
    
    sample_text = "\n\n---\n\n".join(sample_texts)
    prompt = prompt_template.format(samples=sample_text)
    
    # Report what we're sending
    est_tokens = len(prompt) // CHARS_PER_TOKEN
    print(f"({len(sample_texts)} samples, ~{est_tokens} tokens)", end=" ", flush=True)

    # Ensure URL ends correctly for chat completions
    chat_url = base_url.rstrip('/')
    if '/v1/embeddings' in chat_url:
        chat_url = chat_url.replace('/v1/embeddings', '/v1/chat/completions')
    elif not chat_url.endswith('/v1/chat/completions'):
        chat_url = chat_url.rstrip('/') + '/v1/chat/completions'
    
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 50,
        "temperature": 0.3
    }
    if model_name:
        payload["model"] = model_name
    
    try:
        req = Request(
            chat_url,
            data=json.dumps(payload).encode('utf-8'),
            headers={"Content-Type": "application/json"}
        )
        
        with urlopen(req, timeout=300) as response:
            result = json.loads(response.read().decode('utf-8'))
        
        # Extract response text
        return result["choices"][0]["message"]["content"].strip()
        
    except Exception as e:
        return f"(summarization failed: {e})"


def analyze_clusters(chunks: list[Chunk], labels: np.ndarray,
                     sample_size: int = 3, num_keywords: int = 10,
                     summarize_url: str = None, summarize_model: str = None,
                     summarize_samples: int = 10, summarize_budget: int = None) -> dict:
    """Analyze clusters and return summary info."""
    cluster_members = defaultdict(list)

    for chunk, label in zip(chunks, labels):
        cluster_members[label].append(chunk)

    results = {
        'total_chunks': len(chunks),
        'num_clusters': len([k for k in cluster_members.keys() if k != -1]),
        'noise_count': len(cluster_members.get(-1, [])),
        'clusters': []
    }

    sorted_clusters = sorted(
        [(k, v) for k, v in cluster_members.items() if k != -1],
        key=lambda x: len(x[1]),
        reverse=True
    )

    for idx, (cluster_id, members) in enumerate(sorted_clusters):
        samples = members[:sample_size]
        user_count = sum(1 for m in members if m.is_user)
        assistant_count = len(members) - user_count
        
        # Extract keywords for this cluster
        keywords = extract_cluster_keywords(members, num_keywords)
        
        # LLM summarization if requested
        llm_summary = None
        if summarize_url:
            print(f"  Summarizing cluster {idx + 1}/{len(sorted_clusters)}...", end=" ", flush=True)
            llm_summary = summarize_cluster_llm(members, summarize_url, summarize_model, 
                                                summarize_samples, summarize_budget)
            print(llm_summary)

        cluster_info = {
            'cluster_id': cluster_id,
            'size': len(members),
            'user_messages': user_count,
            'assistant_messages': assistant_count,
            'keywords': keywords,
            'llm_summary': llm_summary,
            'samples': [
                {
                    'text': s.text[:500] + ('...' if len(s.text) > 500 else ''),
                    'source': s.source_file,
                    'is_user': s.is_user
                }
                for s in samples
            ]
        }
        results['clusters'].append(cluster_info)

    return results


def print_results(results: dict):
    """Pretty-print cluster analysis results."""
    print("\n" + "=" * 60)
    print("CONCEPT CLUSTER ANALYSIS")
    print("=" * 60)
    print(f"Total chunks analyzed: {results['total_chunks']}")
    print(f"Clusters found: {results['num_clusters']}")
    print(f"Noise/outliers: {results['noise_count']}")
    print()

    for cluster in results['clusters']:
        print("-" * 60)
        print(f"CLUSTER {cluster['cluster_id']} — {cluster['size']} chunks")
        print(f"  (User: {cluster['user_messages']}, Assistant: {cluster['assistant_messages']})")
        
        if cluster.get('llm_summary'):
            print(f"  Theme: {cluster['llm_summary']}")
        
        if cluster.get('keywords'):
            print(f"  Keywords: {', '.join(cluster['keywords'])}")
        
        print()
        for i, sample in enumerate(cluster['samples'], 1):
            speaker = "USER" if sample['is_user'] else "ASST"
            print(f"  Sample {i} [{speaker}]:")
            for line in sample['text'].split('\n')[:5]:
                print(f"    {line[:80]}")
            print()

    print("=" * 60)


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description='Discover concept clusters in chat logs',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # TF-IDF (fast, no external deps)
  python cluster.py chats/*.jsonl

  # KMeans with 20 clusters (equal-sized partitions)
  python cluster.py chats/*.jsonl --method kmeans --num-clusters 20

  # GMM with 20 clusters (allows different cluster sizes)
  python cluster.py chats/*.jsonl --method gmm --num-clusters 20

  # Load cached embeddings and try different cluster counts
  python cluster.py --load-embeddings cache --method gmm --num-clusters 15

  # Local llama.cpp server with embeddings enabled
  python cluster.py chats/*.jsonl --model openai --embed-url http://localhost:8080

  # Ollama with dedicated embedding model  
  python cluster.py chats/*.jsonl --model openai --embed-url http://localhost:11434 --embed-model nomic-embed-text

  # sentence-transformers (needs pip install sentence-transformers)
  python cluster.py chats/*.jsonl --model all-MiniLM-L6-v2
        """
    )
    parser.add_argument('files', nargs='*', type=Path, help='JSONL chat files to analyze')
    parser.add_argument('--model', default='tfidf',
                        help='"tfidf" (fast), "openai" (API), or sentence-transformer model name')
    parser.add_argument('--embed-url', default='http://localhost:8080',
                        help='Base URL for OpenAI-compatible embedding API')
    parser.add_argument('--embed-model', default=None,
                        help='Model name to request from API (optional, some servers ignore)')
    parser.add_argument('--batch-size', type=int, default=10,
                        help='Batch size for API embedding requests')
    parser.add_argument('--dedupe', action='store_true',
                        help='Remove duplicate chunks (useful for branched chats)')
    parser.add_argument('--dedupe-normalize', action='store_true',
                        help='Normalize whitespace/case when deduplicating')
    parser.add_argument('--summarize', action='store_true',
                        help='Use LLM to generate theme summary for each cluster')
    parser.add_argument('--summarize-url', default=None,
                        help='URL for chat completions API (defaults to --embed-url)')
    parser.add_argument('--summarize-model', default=None,
                        help='Model for summarization (defaults to --embed-model)')
    parser.add_argument('--summarize-samples', type=int, default=10,
                        help='Max sample chunks for summarization (ignored if --summarize-budget set)')
    parser.add_argument('--summarize-budget', type=int, default=None,
                        help='Max tokens for summarization context (stuffs until full)')
    parser.add_argument('--save-embeddings', type=Path, default=None,
                        help='Save embeddings to this path (creates .npy and .json files)')
    parser.add_argument('--load-embeddings', type=Path, default=None,
                        help='Load embeddings from this path (skips file loading and embedding)')
    parser.add_argument('--sample', type=int, default=None,
                        help='Randomly sample N chunks (for quick experimental runs)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for sampling (for reproducibility)')
    parser.add_argument('--max-chunk-chars', type=int, default=None,
                        help='Truncate chunks to N characters (useful for models with small context)')
    parser.add_argument('--min-cluster', type=int, default=3, help='HDBSCAN: minimum cluster size')
    parser.add_argument('--min-samples', type=int, default=2, help='HDBSCAN: min_samples (density threshold)')
    parser.add_argument('--method', choices=['hdbscan', 'kmeans', 'gmm'], default='hdbscan',
                        help='Clustering: hdbscan (density), kmeans (equal partitions), gmm (variable sizes)')
    parser.add_argument('--num-clusters', type=int, default=10, help='KMeans: number of clusters to create')
    parser.add_argument('--min-chunk-len', type=int, default=50, help='Minimum chunk length in chars')
    parser.add_argument('--chunk-method', choices=['message', 'section', 'paragraph', 'sentence'],
                        default='section',
                        help='How to split messages: message (whole), section (markdown headers), paragraph (double newlines), sentence')
    parser.add_argument('--svd-components', type=int, default=100, help='SVD dimensions (for tfidf)')
    parser.add_argument('--samples', type=int, default=3, help='Number of sample chunks to show per cluster')
    parser.add_argument('--keywords', type=int, default=10, help='Number of keywords to extract per cluster')
    parser.add_argument('--stats', action='store_true', help='Print chunk statistics and exit (no clustering)')
    parser.add_argument('--target-tokens', type=int, default=50000,
                        help='Target tokens per cluster (used with --stats to estimate cluster count)')
    parser.add_argument('--json', action='store_true', help='Output as JSON')

    args = parser.parse_args()

    # Validate args
    if not args.load_embeddings and not args.files:
        parser.error("Either provide input files or use --load-embeddings")

    # If loading from cache, skip all the file loading/processing
    if args.load_embeddings:
        npy_path = Path(str(args.load_embeddings) + '.npy')
        json_path = Path(str(args.load_embeddings) + '.json')
        if not npy_path.exists() or not json_path.exists():
            print(f"Error: Cache files not found: {npy_path} and {json_path}", file=sys.stderr)
            sys.exit(1)
        chunks, embeddings = load_embeddings(args.load_embeddings)
    else:
        for f in args.files:
            if not f.exists():
                print(f"Error: File not found: {f}", file=sys.stderr)
                sys.exit(1)

        chunks = load_and_chunk_files(args.files, args.min_chunk_len, args.chunk_method)
        
        print(f"Loaded {len(chunks)} chunks from {len(args.files)} file(s) (method: {args.chunk_method})")

        # Deduplicate if requested
        if args.dedupe:
            chunks, num_dupes = deduplicate_chunks(chunks, args.dedupe_normalize)
            print(f"Removed {num_dupes} duplicate chunks, {len(chunks)} remaining")

        # Sample if requested
        if args.sample and args.sample < len(chunks):
            rng = np.random.default_rng(args.seed)
            indices = rng.choice(len(chunks), size=args.sample, replace=False)
            chunks = [chunks[i] for i in sorted(indices)]
            print(f"Sampled down to {len(chunks)} chunks (seed={args.seed})")

        # Truncate chunks if requested (useful for small-context embedding models)
        if args.max_chunk_chars:
            truncated = 0
            for chunk in chunks:
                if len(chunk.text) > args.max_chunk_chars:
                    chunk.text = chunk.text[:args.max_chunk_chars]
                    truncated += 1
            if truncated:
                print(f"Truncated {truncated} chunks to {args.max_chunk_chars} chars")

        if len(chunks) < args.min_cluster:
            print(f"Error: Only {len(chunks)} chunks found, need at least {args.min_cluster}",
                  file=sys.stderr)
            sys.exit(1)

        if args.model == 'tfidf':
            embeddings = embed_chunks_tfidf(chunks, args.svd_components)
        elif args.model == 'openai':
            embeddings = embed_chunks_openai_compat(
                chunks, 
                args.embed_url, 
                args.embed_model,
                args.batch_size
            )
        else:
            # Assume it's a sentence-transformer model name
            embeddings = embed_chunks_transformers(chunks, args.model)

        # Save embeddings if requested
        if args.save_embeddings:
            save_embeddings(args.save_embeddings, chunks, embeddings)

    # Stats mode - print stats and exit
    if args.stats:
        print_stats(chunks, args.target_tokens)
        sys.exit(0)

    labels = cluster_embeddings(
        embeddings, 
        method=args.method,
        min_cluster_size=args.min_cluster, 
        min_samples=args.min_samples,
        num_clusters=args.num_clusters
    )
    
    # Determine summarization URL/model
    summarize_url = None
    summarize_model = None
    if args.summarize:
        summarize_url = args.summarize_url or args.embed_url
        summarize_model = args.summarize_model or args.embed_model
        print(f"Will summarize clusters via {summarize_url}")
    
    results = analyze_clusters(chunks, labels, args.samples, args.keywords,
                               summarize_url, summarize_model, args.summarize_samples,
                               args.summarize_budget)

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print_results(results)


if __name__ == '__main__':
    main()
