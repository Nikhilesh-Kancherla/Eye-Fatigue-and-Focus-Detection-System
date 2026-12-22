"""Extended database models for AI features."""
from sqlalchemy import Column, Integer, String, DateTime, ForeignKey, Float, Boolean, Text, JSON
from sqlalchemy.orm import relationship
import datetime
from database import Base
import models  # Ensure User model is registered in SQLAlchemy registry


# --- AI Learning Assistant Models ---

class Conversation(Base):
    """Chat conversation with the AI assistant."""
    __tablename__ = "conversations"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), index=True)
    title = Column(String, default="New Conversation")
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.datetime.utcnow, onupdate=datetime.datetime.utcnow)
    
    user = relationship("User")
    messages = relationship("ChatMessage", back_populates="conversation", cascade="all, delete-orphan")


class ChatMessage(Base):
    """Individual chat message in a conversation."""
    __tablename__ = "chat_messages"
    
    id = Column(Integer, primary_key=True, index=True)
    conversation_id = Column(Integer, ForeignKey("conversations.id", ondelete="CASCADE"), index=True)
    role = Column(String)  # 'user' or 'assistant'
    content = Column(Text)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    
    conversation = relationship("Conversation", back_populates="messages")


# --- Document Management Models ---

class Document(Base):
    """Uploaded study document."""
    __tablename__ = "documents"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), index=True)
    filename = Column(String)  # stored filename (UUID-based)
    original_name = Column(String)  # original upload name
    file_type = Column(String)  # pdf, docx, txt
    file_size = Column(Integer)  # bytes
    page_count = Column(Integer, default=0)
    chunk_count = Column(Integer, default=0)
    is_indexed = Column(Boolean, default=False)
    folder = Column(String, default="General", index=True)
    uploaded_at = Column(DateTime, default=datetime.datetime.utcnow)
    
    user = relationship("User")


# --- Summary & Notes Models ---

class GeneratedSummary(Base):
    """AI-generated summary from documents."""
    __tablename__ = "generated_summaries"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), index=True)
    document_ids = Column(String)  # Comma-separated doc IDs
    summary_type = Column(String)  # concise, detailed, key_concepts, key_points
    content = Column(Text)
    doc_names = Column(String)  # Comma-separated document names
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    
    user = relationship("User")


class GeneratedNote(Base):
    """AI-generated study notes from documents."""
    __tablename__ = "generated_notes"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), index=True)
    document_ids = Column(String)
    note_type = Column(String)  # structured, topic_wise, exam_oriented, revision
    content = Column(Text)
    doc_names = Column(String)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    
    user = relationship("User")


# --- Quiz Models ---

class Quiz(Base):
    """Generated quiz."""
    __tablename__ = "quizzes"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), index=True)
    title = Column(String)
    difficulty = Column(String)  # easy, medium, hard
    question_count = Column(Integer)
    document_ids = Column(String)
    source_docs = Column(String)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    
    user = relationship("User")
    questions = relationship("QuizQuestion", back_populates="quiz", cascade="all, delete-orphan")
    attempts = relationship("QuizAttempt", back_populates="quiz", cascade="all, delete-orphan")


class QuizQuestion(Base):
    """Individual quiz question."""
    __tablename__ = "quiz_questions"
    
    id = Column(Integer, primary_key=True, index=True)
    quiz_id = Column(Integer, ForeignKey("quizzes.id", ondelete="CASCADE"), index=True)
    question_type = Column(String)  # mcq, true_false, short_answer
    question_text = Column(Text)
    options_json = Column(Text)  # JSON string of options
    correct_answer = Column(Text)
    explanation = Column(Text)
    
    quiz = relationship("Quiz", back_populates="questions")


class QuizAttempt(Base):
    """Student quiz attempt."""
    __tablename__ = "quiz_attempts"
    
    id = Column(Integer, primary_key=True, index=True)
    quiz_id = Column(Integer, ForeignKey("quizzes.id", ondelete="CASCADE"), index=True)
    user_id = Column(Integer, ForeignKey("users.id"), index=True)
    score = Column(Integer, default=0)
    total = Column(Integer, default=0)
    percentage = Column(Float, default=0.0)
    answers_json = Column(Text)  # JSON string of user answers
    completed_at = Column(DateTime, default=datetime.datetime.utcnow)
    
    quiz = relationship("Quiz", back_populates="attempts")
    user = relationship("User")


# --- Flashcard Models ---

class FlashcardDeck(Base):
    """Collection of flashcards."""
    __tablename__ = "flashcard_decks"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), index=True)
    title = Column(String)
    card_count = Column(Integer, default=0)
    document_ids = Column(String)
    source_docs = Column(String)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    
    user = relationship("User")
    cards = relationship("Flashcard", back_populates="deck", cascade="all, delete-orphan")


class Flashcard(Base):
    """Individual flashcard."""
    __tablename__ = "flashcards"
    
    id = Column(Integer, primary_key=True, index=True)
    deck_id = Column(Integer, ForeignKey("flashcard_decks.id", ondelete="CASCADE"), index=True)
    front = Column(Text)  # Question side
    back = Column(Text)   # Answer side
    topic = Column(String, default="General")
    
    deck = relationship("FlashcardDeck", back_populates="cards")
    progress = relationship("FlashcardProgress", back_populates="card", cascade="all, delete-orphan")


class FlashcardProgress(Base):
    """Student's flashcard revision progress."""
    __tablename__ = "flashcard_progress"
    
    id = Column(Integer, primary_key=True, index=True)
    flashcard_id = Column(Integer, ForeignKey("flashcards.id", ondelete="CASCADE"), index=True)
    user_id = Column(Integer, ForeignKey("users.id"), index=True)
    status = Column(String, default="unseen")  # unseen, know, need_revision
    last_reviewed = Column(DateTime, default=datetime.datetime.utcnow)
    
    card = relationship("Flashcard", back_populates="progress")
    user = relationship("User")

