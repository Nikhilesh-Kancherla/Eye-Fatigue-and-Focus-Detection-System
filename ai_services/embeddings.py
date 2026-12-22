"""Embedding generation and FAISS + fast lexical search management."""
import os
import json
import re
import numpy as np
from typing import List, Dict, Optional
from .config import EMBEDDING_MODEL, FAISS_INDEX_DIR, TOP_K_RESULTS

# Lazy-load state to avoid import overhead or repeated DLL failures under tight memory
_embedding_model = None
_embedding_unavailable = False

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "to", "of", "in", "on", "at", "by",
    "for", "with", "about", "from", "as", "into", "or", "and", "but", "if",
    "then", "than", "that", "this", "these", "those", "it", "its", "what",
    "which", "who", "whom", "where", "when", "why", "how", "me", "my", "you",
    "your", "yourself", "myself", "tell", "give", "show", "please", "explain",
    "define", "describe", "hi", "hello", "hey"
}


def get_embedding_model():
    """Lazy-load the sentence-transformers model on CPU, caching DLL/OOM failures cleanly."""
    global _embedding_model, _embedding_unavailable
    if _embedding_unavailable:
        return None
    if _embedding_model is None:
        try:
            from sentence_transformers import SentenceTransformer
            try:
                _embedding_model = SentenceTransformer(EMBEDDING_MODEL, device='cpu', local_files_only=True)
            except Exception:
                _embedding_model = SentenceTransformer(EMBEDDING_MODEL, device='cpu')
        except Exception as exc:
            print(f"[Embeddings] Dense model unavailable, using fast lexical index: {exc}")
            _embedding_unavailable = True
            return None
    return _embedding_model


def generate_embeddings(texts: List[str]) -> Optional[np.ndarray]:
    """Generate embeddings for a list of texts using CPU, or return None if unavailable."""
    model = get_embedding_model()
    if model is None:
        return None
    embeddings = model.encode(texts, device='cpu', show_progress_bar=False, convert_to_numpy=True)
    return embeddings.astype('float32')


def create_faiss_index(embeddings: np.ndarray):
    """Create a FAISS index from embeddings.
    
    Args:
        embeddings: numpy array of shape (n, dim)
    
    Returns:
        FAISS index
    """
    import faiss
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # Inner product (cosine sim with normalized vectors)
    # Normalize for cosine similarity
    faiss.normalize_L2(embeddings)
    index.add(embeddings)
    return index


def save_index(user_id: int, doc_id: int, index, chunks_metadata: List[Dict]):
    """Save a FAISS index and its metadata to disk.
    
    Args:
        user_id: The user's ID
        doc_id: The document's ID
        index: FAISS index object
        chunks_metadata: List of chunk metadata dicts
    """
    import faiss
    
    index_dir = os.path.join(FAISS_INDEX_DIR, str(user_id))
    os.makedirs(index_dir, exist_ok=True)
    
    index_path = os.path.join(index_dir, f"doc_{doc_id}.index")
    meta_path = os.path.join(index_dir, f"doc_{doc_id}.meta.json")
    
    faiss.write_index(index, index_path)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(chunks_metadata, f, ensure_ascii=False)


def save_metadata_only(user_id: int, doc_id: int, chunks_metadata: List[Dict]):
    """Save chunk metadata JSON directly so lexical search always works without FAISS/Torch."""
    index_dir = os.path.join(FAISS_INDEX_DIR, str(user_id))
    os.makedirs(index_dir, exist_ok=True)
    meta_path = os.path.join(index_dir, f"doc_{doc_id}.meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(chunks_metadata, f, ensure_ascii=False)


def _resolve_doc_paths(user_id: int, doc_id: int):
    index_dir = os.path.join(FAISS_INDEX_DIR, str(user_id))
    index_path = os.path.join(index_dir, f"doc_{doc_id}.index")
    meta_path = os.path.join(index_dir, f"doc_{doc_id}.meta.json")
    if os.path.exists(meta_path):
        return (index_path if os.path.exists(index_path) else None), meta_path

    t_dir = os.path.join(FAISS_INDEX_DIR, "1000")
    t_idx = os.path.join(t_dir, f"doc_{doc_id}.index")
    t_meta = os.path.join(t_dir, f"doc_{doc_id}.meta.json")
    if os.path.exists(t_meta):
        return (t_idx if os.path.exists(t_idx) else None), t_meta

    if os.path.exists(FAISS_INDEX_DIR):
        for sub in os.listdir(FAISS_INDEX_DIR):
            sub_dir = os.path.join(FAISS_INDEX_DIR, sub)
            if os.path.isdir(sub_dir):
                s_idx = os.path.join(sub_dir, f"doc_{doc_id}.index")
                s_meta = os.path.join(sub_dir, f"doc_{doc_id}.meta.json")
                if os.path.exists(s_meta):
                    return (s_idx if os.path.exists(s_idx) else None), s_meta
    return None, None


def load_metadata(user_id: int, doc_id: int) -> Optional[List[Dict]]:
    """Fast pure-JSON metadata loader (zero native DLL overhead)."""
    _, meta_path = _resolve_doc_paths(user_id, doc_id)
    if not meta_path:
        return None
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_index(user_id: int, doc_id: int):
    """Load a FAISS index and metadata from disk."""
    index_path, meta_path = _resolve_doc_paths(user_id, doc_id)
    if not meta_path:
        return None, None
    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    if not index_path:
        return None, metadata
    import faiss
    index = faiss.read_index(index_path)
    return index, metadata


def delete_index(user_id: int, doc_id: int):
    """Delete a FAISS index and its metadata."""
    index_dir = os.path.join(FAISS_INDEX_DIR, str(user_id))
    index_path = os.path.join(index_dir, f"doc_{doc_id}.index")
    meta_path = os.path.join(index_dir, f"doc_{doc_id}.meta.json")
    
    for path in [index_path, meta_path]:
        if os.path.exists(path):
            os.remove(path)


_GENERIC_TERMS = {
    "model", "models", "system", "systems", "method", "methods", "type", "types",
    "data", "process", "processes", "pdf", "file", "files", "document", "documents",
    "slide", "slides", "page", "pages", "note", "notes", "concept", "concepts",
    "topic", "topics", "example", "examples", "overview", "summary", "introduction",
    "unit", "chapter", "section", "part", "use", "using", "used", "work", "works",
}


def _stem_variants(token: str) -> set:
    """Generate light singular/plural/stem forms for matching short & inflected terms."""
    t = token.lower()
    variants = {t}
    if len(t) >= 4:
        if t.endswith("ies") and len(t) >= 5:
            variants.add(t[:-3] + "y")
        elif t.endswith("es") and len(t) >= 5:
            variants.add(t[:-2])
            variants.add(t[:-1])
        elif t.endswith("s"):
            variants.add(t[:-1])
        if t.endswith("ing") and len(t) >= 6:
            variants.add(t[:-3])
            variants.add(t[:-3] + "e")
        elif t.endswith("ed") and len(t) >= 5:
            variants.add(t[:-2])
            variants.add(t[:-1])
    if len(t) >= 3 and not t.endswith("s"):
        variants.add(t + "s")
        variants.add(t + "es")
    return variants


def extract_query_terms(query: str) -> List[str]:
    tokens = re.findall(r"[a-zA-Z0-9]+", (query or "").lower())
    return [t for t in tokens if len(t) >= 2 and t not in _STOPWORDS]


def extract_specific_terms(terms: List[str]) -> List[str]:
    return [t for t in terms if t not in _GENERIC_TERMS]


def lexical_search_documents(user_id: int, doc_ids: List[int], query: str, top_k: int = None) -> List[Dict]:
    """Ultra-fast (<5ms) keyword, plural-stem & bigram search over chunk metadata."""
    top_k = top_k or TOP_K_RESULTS
    terms = extract_query_terms(query)
    if not terms or not doc_ids:
        return []

    specific_terms = extract_specific_terms(terms)
    query_clean = " ".join(terms)
    bigrams = [f"{terms[i]} {terms[i+1]}" for i in range(len(terms) - 1)]
    scored_results: List[Dict] = []

    for doc_id in doc_ids:
        metadata = load_metadata(user_id, doc_id)
        if not metadata:
            continue
        for idx, chunk in enumerate(metadata):
            text = chunk.get("text", "")
            text_lower = text.lower()
            words_in_chunk = set(re.findall(r"[a-zA-Z0-9]+", text_lower))

            matched_terms = 0
            matched_specific = 0
            freq_hits = 0
            for t in terms:
                variants = _stem_variants(t)
                is_match = any(v in words_in_chunk for v in variants)
                if not is_match and len(t) >= 5:
                    is_match = any(w.startswith(t) for w in words_in_chunk)
                if is_match:
                    matched_terms += 1
                    if t in specific_terms:
                        matched_specific += 1
                    freq_hits += min(3, sum(text_lower.count(v) for v in variants if len(v) >= 3))

            # If query has domain-specific terms, require at least one specific term match
            # so generic words like "models" or "pdf" alone never hijack unrelated queries
            if matched_terms == 0 or (specific_terms and matched_specific == 0):
                continue

            coverage = matched_terms / len(terms)
            specific_coverage = (matched_specific / len(specific_terms)) if specific_terms else coverage
            freq_bonus = freq_hits / (3.0 * len(terms))
            phrase_hits = sum(1 for bg in bigrams if bg in text_lower)
            phrase_bonus = 0.25 if (len(terms) >= 2 and (query_clean in text_lower or phrase_hits > 0)) else 0.0
            score = round(0.45 * specific_coverage + 0.30 * coverage + 0.25 * freq_bonus + phrase_bonus, 4)

            scored_results.append({
                "text": text,
                "page_number": chunk.get("page_number", 1),
                "doc_id": doc_id,
                "score": score,
                "matched_terms": matched_terms,
                "matched_specific": matched_specific,
                "specific_coverage": round(specific_coverage, 3),
                "phrase_hits": phrase_hits,
                "chunk_index": chunk.get("chunk_index", idx),
            })

    scored_results.sort(
        key=lambda x: (x["phrase_hits"], x["matched_specific"], x["specific_coverage"], x["score"]),
        reverse=True,
    )
    return scored_results[:top_k]


def search_documents(user_id: int, doc_ids: List[int], query: str, top_k: int = None,
                     prefer_fast: bool = False) -> List[Dict]:
    """Search across documents using lexical ranking first (if fast or dense model unavailable) or FAISS."""
    top_k = top_k or TOP_K_RESULTS
    lex_results = lexical_search_documents(user_id, doc_ids, query, top_k)

    if prefer_fast and (lex_results or _embedding_model is None):
        return lex_results

    model = get_embedding_model()
    if model is None:
        return lex_results

    import faiss
    query_embedding = model.encode([query], device='cpu', show_progress_bar=False, convert_to_numpy=True).astype('float32')
    faiss.normalize_L2(query_embedding)

    all_results = []
    for doc_id in doc_ids:
        index, metadata = load_index(user_id, doc_id)
        if index is None or not metadata:
            continue
        k = min(top_k, index.ntotal)
        if k == 0:
            continue
        scores, indices = index.search(query_embedding, k)
        for score, idx in zip(scores[0], indices[0]):
            if 0 <= idx < len(metadata):
                all_results.append({
                    "text": metadata[idx]["text"],
                    "page_number": metadata[idx].get("page_number", 1),
                    "doc_id": doc_id,
                    "score": float(score),
                    "chunk_index": metadata[idx].get("chunk_index", idx)
                })

    all_results.sort(key=lambda x: x["score"], reverse=True)
    return all_results[:top_k] if all_results else lex_results


def get_document_coverage_chunks(user_id: int, doc_ids: List[int], max_chunks: int = 12) -> List[Dict]:
    """Retrieve chunks distributed evenly across the full page range of document(s)."""
    coverage_chunks = []
    if not doc_ids:
        return coverage_chunks
        
    per_doc_limit = max(1, max_chunks // max(1, len(doc_ids)))
    
    for doc_id in doc_ids:
        metadata = load_metadata(user_id, doc_id)
        if not metadata:
            continue
            
        n_chunks = len(metadata)
        if n_chunks <= per_doc_limit:
            selected_indices = list(range(n_chunks))
        else:
            step = n_chunks / per_doc_limit
            selected_indices = [int(i * step) for i in range(per_doc_limit)]
            # Ensure the last chunk or near-last chunk is covered
            if (n_chunks - 1) not in selected_indices and len(selected_indices) > 0:
                selected_indices[-1] = n_chunks - 1
                
        for idx in selected_indices:
            if 0 <= idx < n_chunks:
                coverage_chunks.append({
                    "text": metadata[idx]["text"],
                    "page_number": metadata[idx].get("page_number", 1),
                    "doc_id": doc_id,
                    "chunk_index": metadata[idx].get("chunk_index", idx)
                })
                
    return coverage_chunks

