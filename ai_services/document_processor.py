"""Document text extraction for PDF, DOCX, and TXT files."""
import os
from typing import List, Dict, Optional


def extract_text_from_pdf(file_path: str) -> List[Dict]:
    """Extract text from a PDF file, page by page.
    
    Returns:
        List of dicts with 'page_number' and 'text' keys
    """
    import fitz  # PyMuPDF
    
    pages = []
    doc = fitz.open(file_path)
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text").strip()
        if text:
            pages.append({
                "page_number": page_num + 1,
                "text": text
            })
    doc.close()
    return pages


def extract_text_from_docx(file_path: str) -> List[Dict]:
    """Extract text from a DOCX file.
    
    Returns:
        List of dicts with 'page_number' (always 1 for docx) and 'text' keys
    """
    from docx import Document
    
    doc = Document(file_path)
    full_text = []
    for para in doc.paragraphs:
        if para.text.strip():
            full_text.append(para.text.strip())
    
    # DOCX doesn't have real pages, treat as single page
    return [{
        "page_number": 1,
        "text": "\n".join(full_text)
    }]


def extract_text_from_txt(file_path: str) -> List[Dict]:
    """Extract text from a TXT file.
    
    Returns:
        List of dicts with 'page_number' (always 1) and 'text' keys
    """
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read().strip()
    
    return [{
        "page_number": 1,
        "text": text
    }]


def extract_text(file_path: str) -> List[Dict]:
    """Extract text from a file based on its extension.
    
    Args:
        file_path: Path to the file
    
    Returns:
        List of page dicts with 'page_number' and 'text'
    
    Raises:
        ValueError: If file type is unsupported
    """
    ext = os.path.splitext(file_path)[1].lower()
    
    if ext == ".pdf":
        return extract_text_from_pdf(file_path)
    elif ext == ".docx":
        return extract_text_from_docx(file_path)
    elif ext == ".txt":
        return extract_text_from_txt(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")


def chunk_text(pages: List[Dict], chunk_size: int = 500, overlap: int = 50) -> List[Dict]:
    """Split extracted pages into overlapping chunks for embedding.
    
    Args:
        pages: List of page dicts from extract_text
        chunk_size: Maximum characters per chunk
        overlap: Character overlap between chunks
    
    Returns:
        List of chunk dicts with 'text', 'chunk_index', 'page_number'
    """
    chunks = []
    chunk_index = 0
    
    for page in pages:
        text = page["text"]
        page_num = page["page_number"]
        
        if len(text) <= chunk_size:
            chunks.append({
                "text": text,
                "chunk_index": chunk_index,
                "page_number": page_num
            })
            chunk_index += 1
        else:
            # Split into overlapping chunks
            start = 0
            while start < len(text):
                end = start + chunk_size
                chunk_text_str = text[start:end]
                
                # Try to break at sentence boundary
                if end < len(text):
                    last_period = chunk_text_str.rfind('. ')
                    last_newline = chunk_text_str.rfind('\n')
                    break_point = max(last_period, last_newline)
                    if break_point > chunk_size * 0.3:
                        chunk_text_str = chunk_text_str[:break_point + 1]
                        end = start + break_point + 1
                
                chunks.append({
                    "text": chunk_text_str.strip(),
                    "chunk_index": chunk_index,
                    "page_number": page_num
                })
                chunk_index += 1
                start = end - overlap
    
    return chunks

