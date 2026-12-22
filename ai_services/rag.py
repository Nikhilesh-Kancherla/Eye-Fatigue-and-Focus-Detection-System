"""RAG (Retrieval-Augmented Generation) pipeline."""
from typing import List, Dict, Optional
from .embeddings import search_documents
from .llm_client import generate_response


RAG_SYSTEM_PROMPT = """You are an intelligent academic assistant. Answer questions based ONLY on the provided context from study materials. 

Rules:
- Base your answer strictly on the provided context
- If the context does not contain enough information to answer the question, clearly state: "The uploaded materials do not contain sufficient information to answer this question."
- Do not make up or invent information
- Reference the source document and page number when possible
- Provide clear, well-structured answers
- Use bullet points and formatting for clarity"""


def query_with_rag(
    user_id: int,
    doc_ids: List[int],
    question: str,
    doc_names: Optional[Dict[int, str]] = None,
    top_k: int = 5
) -> Dict:
    """Answer a question using RAG pipeline.
    
    Args:
        user_id: The user's ID
        doc_ids: Document IDs to search
        question: The user's question
        doc_names: Optional mapping of doc_id -> document name
        top_k: Number of chunks to retrieve
    
    Returns:
        Dict with 'answer', 'sources' (list of source info dicts)
    """
    if not doc_ids:
        return {
            "answer": "No documents uploaded yet. Please upload study materials first.",
            "sources": []
        }
    
    # Retrieve relevant chunks quickly
    results = search_documents(user_id, doc_ids, question, top_k=top_k, prefer_fast=True)
    
    if not results:
        return {
            "answer": "No relevant information found in the uploaded documents for this question.",
            "sources": []
        }
    
    # Build context from retrieved chunks
    sources = []
    for result in results:
        doc_name = doc_names.get(result["doc_id"], f"Document {result['doc_id']}") if doc_names else f"Document {result['doc_id']}"
        sources.append({
            "doc_id": result["doc_id"],
            "doc_name": doc_name,
            "page_number": result["page_number"],
            "relevance_score": round(result["score"], 3)
        })

    # Clean and reassemble page-level text for retrieved results to avoid mid-word chunk fragments
    from .knowledge_extractor import load_all_document_chunks, _clean_chunk_to_lines
    matched_doc_ids = list({r["doc_id"] for r in results})
    full_pages = {
        (p["doc_id"], p["page_number"]): "\n".join(_clean_chunk_to_lines(p.get("text", "")))
        for p in load_all_document_chunks(user_id, matched_doc_ids)
    }
    cleaned_results = []
    seen_pages = set()
    for r in results:
        key = (r["doc_id"], r["page_number"])
        if key in seen_pages:
            continue
        seen_pages.add(key)
        c_copy = dict(r)
        if key in full_pages and full_pages[key]:
            c_copy["text"] = full_pages[key]
        else:
            c_copy["text"] = "\n".join(_clean_chunk_to_lines(r.get("text", "")))
        cleaned_results.append(c_copy)

    from .chat_assistant import _synthesize_general_document_response
    answer = _synthesize_general_document_response(question, doc_names or {}, cleaned_results)

    # Deduplicate sources
    seen = set()
    unique_sources = []
    for s in sources:
        key = (s["doc_id"], s["page_number"])
        if key not in seen:
            seen.add(key)
            unique_sources.append(s)
    
    return {
        "answer": answer,
        "sources": unique_sources
    }

