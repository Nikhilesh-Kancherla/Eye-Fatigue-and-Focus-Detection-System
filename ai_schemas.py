"""Extended Pydantic schemas for AI features."""
from pydantic import BaseModel
from datetime import datetime
from typing import List, Optional, Dict, Any


# --- AI Chat Schemas ---

class ChatRequest(BaseModel):
    user_id: int
    message: str
    conversation_id: Optional[int] = None
    doc_ids: Optional[List[int]] = None
    attachment_name: Optional[str] = None

class ChatResponse(BaseModel):
    conversation_id: int
    response: str
    timestamp: str

class ConversationListItem(BaseModel):
    id: int
    title: str
    created_at: str
    updated_at: str
    message_count: int

class MessageItem(BaseModel):
    id: int
    role: str
    content: str
    timestamp: str


# --- Document Schemas ---

class DocumentResponse(BaseModel):
    id: int
    original_name: str
    file_type: str
    file_size: int
    page_count: int
    chunk_count: int
    is_indexed: bool
    folder: str = "General"
    uploaded_at: str

class DocumentUpdateFolder(BaseModel):
    folder: str


# --- RAG Schemas ---

class RAGQueryRequest(BaseModel):
    user_id: int
    question: str
    doc_ids: Optional[List[int]] = None  # If None, search all user's docs

class RAGQueryResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]]


# --- Summary & Notes Schemas ---

class SummaryRequest(BaseModel):
    user_id: int
    doc_ids: List[int]
    summary_type: str = "concise"  # concise, detailed, key_concepts, key_points

class SummaryResponse(BaseModel):
    id: int
    summary_type: str
    content: str
    doc_names: List[str]
    created_at: str

class NotesRequest(BaseModel):
    user_id: int
    doc_ids: List[int]
    note_type: str = "structured"  # structured, topic_wise, exam_oriented, revision

class NotesResponse(BaseModel):
    id: int
    note_type: str
    content: str
    doc_names: List[str]
    created_at: str


# --- Quiz Schemas ---

class QuizGenerateRequest(BaseModel):
    user_id: int
    doc_ids: List[int]
    num_questions: int = 5
    difficulty: str = "medium"
    question_types: Optional[List[str]] = None

class QuizQuestionItem(BaseModel):
    id: int
    question_type: str
    question: str
    options: List[str]

class QuizResponse(BaseModel):
    id: int
    title: str
    difficulty: str
    question_count: int
    source_docs: List[str]
    questions: List[QuizQuestionItem]
    created_at: str

class QuizSubmitRequest(BaseModel):
    user_id: int
    answers: Dict[str, str]  # question_id -> user_answer

class QuizResultItem(BaseModel):
    question_id: int
    question: str
    user_answer: str
    correct_answer: str
    is_correct: bool
    explanation: str

class QuizSubmitResponse(BaseModel):
    quiz_id: int
    score: int
    total: int
    percentage: float
    results: List[QuizResultItem]

class QuizAttemptItem(BaseModel):
    id: int
    quiz_id: int
    quiz_title: str
    score: int
    total: int
    percentage: float
    completed_at: str


# --- Flashcard Schemas ---

class FlashcardGenerateRequest(BaseModel):
    user_id: int
    doc_ids: List[int]
    num_cards: int = 10

class FlashcardItem(BaseModel):
    id: int
    front: str
    back: str
    topic: str
    status: str = "unseen"  # unseen, know, need_revision

class FlashcardDeckResponse(BaseModel):
    id: int
    title: str
    card_count: int
    source_docs: List[str]
    created_at: str
    cards: Optional[List[FlashcardItem]] = []

class FlashcardDeckDetailResponse(BaseModel):
    id: int
    title: str
    source_docs: List[str]
    cards: List[FlashcardItem]
    created_at: str

class FlashcardProgressUpdate(BaseModel):
    user_id: int
    status: str  # know, need_revision


# --- Model Status ---

class ModelStatusResponse(BaseModel):
    available: bool
    model: str
    details: Any

