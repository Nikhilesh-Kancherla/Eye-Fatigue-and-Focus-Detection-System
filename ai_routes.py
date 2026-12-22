"""AI Feature API Routes for FocusAI."""
import os
import uuid
import json
from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from sqlalchemy.orm import Session

from database import get_db
import ai_models as aim
from ai_schemas import (
    ChatRequest, ChatResponse, ConversationListItem, MessageItem,
    DocumentResponse, DocumentUpdateFolder, RAGQueryRequest, RAGQueryResponse,
    SummaryRequest, SummaryResponse, NotesRequest, NotesResponse,
    QuizGenerateRequest, QuizResponse, QuizQuestionItem,
    QuizSubmitRequest, QuizSubmitResponse, QuizResultItem, QuizAttemptItem,
    FlashcardGenerateRequest, FlashcardDeckResponse, FlashcardDeckDetailResponse,
    FlashcardItem, FlashcardProgressUpdate, ModelStatusResponse
)
from ai_services.config import ALLOWED_FILE_TYPES, MAX_UPLOAD_SIZE_BYTES, UPLOAD_DIR

router = APIRouter(prefix="/api/ai", tags=["AI Features"])


# ============================================================
# Model Health Check
# ============================================================

@router.get("/status", response_model=ModelStatusResponse)
def check_model_status():
    """Check if the AI model is available."""
    from ai_services.llm_client import check_model_available
    result = check_model_available()
    return ModelStatusResponse(**result)


# ============================================================
# AI Learning Assistant (Chat)
# ============================================================

ASSISTANT_SYSTEM_PROMPT = """You are FocusAI Learning Assistant, a helpful and friendly academic tutor.
You help students understand difficult concepts through clear explanations, examples, and step-by-step reasoning.

Guidelines:
- Provide clear, accurate, and educational responses
- Use examples and analogies to explain complex topics
- Break down complex concepts into simpler parts
- Encourage learning by guiding rather than just giving answers
- Use proper formatting (bullet points, numbered lists) for clarity
- If you're unsure about something, say so honestly
- Keep responses focused and relevant to the student's question"""


@router.post("/chat", response_model=ChatResponse)
def chat_with_assistant(req: ChatRequest, db: Session = Depends(get_db)):
    """Send a message to the AI learning assistant with document grounding & attachment support."""
    from ai_services.chat_assistant import generate_assistant_reply
    
    # Get or create conversation
    if req.conversation_id:
        conversation = db.query(aim.Conversation).filter(
            aim.Conversation.id == req.conversation_id,
            aim.Conversation.user_id == req.user_id
        ).first()
        if not conversation:
            conversation = db.query(aim.Conversation).filter(
                aim.Conversation.id == req.conversation_id
            ).first()
        if not conversation:
            conversation = aim.Conversation(
                user_id=req.user_id,
                title=req.message[:50] + ("..." if len(req.message) > 50 else "")
            )
            db.add(conversation)
            db.commit()
            db.refresh(conversation)
    else:
        conversation = aim.Conversation(
            user_id=req.user_id,
            title=req.message[:50] + ("..." if len(req.message) > 50 else "")
        )
        db.add(conversation)
        db.commit()
        db.refresh(conversation)
    
    # Save user message (record attachment name if provided)
    saved_msg_content = req.message
    if req.attachment_name and not req.message.startswith("[📎"):
        saved_msg_content = f"[📎 Attached: {req.attachment_name}]\n{req.message}"

    user_msg = aim.ChatMessage(
        conversation_id=conversation.id,
        role="user",
        content=saved_msg_content
    )
    db.add(user_msg)
    db.commit()
    
    # Build message history
    past_messages = db.query(aim.ChatMessage).filter(
        aim.ChatMessage.conversation_id == conversation.id
    ).order_by(aim.ChatMessage.timestamp.asc()).all()
    
    history = [{"role": m.role, "content": m.content} for m in past_messages[-20:]]
    
    # Resolve documents to search
    doc_ids = req.doc_ids
    if not doc_ids:
        docs = db.query(aim.Document).filter(
            ((aim.Document.user_id == req.user_id) | (aim.Document.user_id == 1000)),
            aim.Document.is_indexed == True
        ).all()
        doc_ids = [d.id for d in docs]
    else:
        docs = db.query(aim.Document).filter(aim.Document.id.in_(doc_ids)).all()
    
    doc_names = {d.id: d.original_name for d in docs}
    attachment_name = req.attachment_name
    if not attachment_name and req.doc_ids and req.doc_ids[0] in doc_names:
        attachment_name = doc_names[req.doc_ids[0]]
    
    # Generate instant, document-grounded response
    response_text = generate_assistant_reply(
        user_id=req.user_id,
        message=req.message,
        history=history,
        doc_ids=doc_ids,
        attachment_name=attachment_name,
        doc_names=doc_names
    )
    
    # Save assistant response
    assistant_msg = aim.ChatMessage(
        conversation_id=conversation.id,
        role="assistant",
        content=response_text
    )
    db.add(assistant_msg)
    
    # Update conversation timestamp
    conversation.updated_at = datetime.utcnow()
    db.commit()
    
    return ChatResponse(
        conversation_id=conversation.id,
        response=response_text,
        timestamp=datetime.utcnow().isoformat()
    )


@router.get("/conversations/{user_id}", response_model=List[ConversationListItem])
def list_conversations(user_id: int, db: Session = Depends(get_db)):
    """List all conversations for a user."""
    conversations = db.query(aim.Conversation).filter(
        aim.Conversation.user_id == user_id
    ).order_by(aim.Conversation.updated_at.desc()).all()
    
    result = []
    for conv in conversations:
        msg_count = db.query(aim.ChatMessage).filter(
            aim.ChatMessage.conversation_id == conv.id
        ).count()
        result.append(ConversationListItem(
            id=conv.id,
            title=conv.title,
            created_at=conv.created_at.isoformat(),
            updated_at=conv.updated_at.isoformat(),
            message_count=msg_count
        ))
    return result


@router.get("/conversations/{conv_id}/messages", response_model=List[MessageItem])
def get_conversation_messages(conv_id: int, db: Session = Depends(get_db)):
    """Get all messages in a conversation."""
    messages = db.query(aim.ChatMessage).filter(
        aim.ChatMessage.conversation_id == conv_id
    ).order_by(aim.ChatMessage.timestamp.asc()).all()
    
    return [MessageItem(
        id=m.id, role=m.role, content=m.content,
        timestamp=m.timestamp.isoformat()
    ) for m in messages]


@router.delete("/conversations/{conv_id}")
def delete_conversation(conv_id: int, db: Session = Depends(get_db)):
    """Delete a conversation."""
    conv = db.query(aim.Conversation).filter(aim.Conversation.id == conv_id).first()
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    db.delete(conv)
    db.commit()
    return {"status": "deleted"}


# ============================================================
# Document Management
# ============================================================

@router.post("/documents/upload", response_model=DocumentResponse)
async def upload_document(
    user_id: int = Form(...),
    file: UploadFile = File(...),
    folder: str = Form("General")
):
    """Upload and process a document."""
    from ai_services.document_processor import extract_text, chunk_text
    from ai_services.embeddings import generate_embeddings, create_faiss_index, save_index, save_metadata_only
    
    # Validate file type
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_FILE_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {ext}. Allowed: {', '.join(ALLOWED_FILE_TYPES)}"
        )
    
    # Read and validate size
    content = await file.read()
    if len(content) > MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Maximum size: {MAX_UPLOAD_SIZE_BYTES // (1024*1024)}MB"
        )
    
    # Save file
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    stored_name = f"{uuid.uuid4().hex}{ext}"
    file_path = os.path.join(UPLOAD_DIR, stored_name)
    with open(file_path, "wb") as f:
        f.write(content)
    
    # Extract text
    try:
        pages = extract_text(file_path)
    except Exception as e:
        os.remove(file_path)
        raise HTTPException(status_code=400, detail=f"Failed to extract text: {str(e)}")
    
    # Chunk text
    chunks = chunk_text(pages)
    
    # Save to database
    db = next(get_db())
    try:
        doc = aim.Document(
            user_id=user_id,
            filename=stored_name,
            original_name=file.filename,
            file_type=ext.lstrip("."),
            file_size=len(content),
            page_count=len(pages),
            chunk_count=len(chunks),
            folder=folder.strip() or "General",
            is_indexed=False
        )
        db.add(doc)
        db.commit()
        db.refresh(doc)
        
        # Generate embeddings + FAISS index, or fallback to instant lexical metadata index
        if chunks:
            metadata = [{"text": c["text"], "page_number": c["page_number"], "chunk_index": c["chunk_index"]} for c in chunks]
            texts = [c["text"] for c in chunks]
            embeddings = generate_embeddings(texts)
            if embeddings is not None:
                index = create_faiss_index(embeddings)
                save_index(user_id, doc.id, index, metadata)
            else:
                save_metadata_only(user_id, doc.id, metadata)

            doc.is_indexed = True
            db.commit()
        
        return DocumentResponse(
            id=doc.id,
            original_name=doc.original_name,
            file_type=doc.file_type,
            file_size=doc.file_size,
            page_count=doc.page_count,
            chunk_count=doc.chunk_count,
            is_indexed=doc.is_indexed,
            folder=doc.folder or "General",
            uploaded_at=doc.uploaded_at.isoformat()
        )
    except Exception as e:
        db.rollback()
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")
    finally:
        db.close()


@router.get("/documents/{user_id}", response_model=List[DocumentResponse])
def list_documents(user_id: int, folder: Optional[str] = None, db: Session = Depends(get_db)):
    """List all documents for a user, plus class teaching materials (user_id=1000)."""
    query = db.query(aim.Document).filter(
        (aim.Document.user_id == user_id) | (aim.Document.user_id == 1000)
    )
    if folder and folder != "All":
        query = query.filter(aim.Document.folder == folder)
    docs = query.order_by(aim.Document.uploaded_at.desc()).all()
    
    seen = set()
    result = []
    for d in docs:
        if d.id not in seen:
            seen.add(d.id)
            result.append(DocumentResponse(
                id=d.id, original_name=d.original_name, file_type=d.file_type,
                file_size=d.file_size, page_count=d.page_count, chunk_count=d.chunk_count,
                is_indexed=d.is_indexed, folder=d.folder or "General", uploaded_at=d.uploaded_at.isoformat()
            ))
    return result


@router.patch("/documents/{doc_id}/folder")
def update_document_folder(doc_id: int, payload: DocumentUpdateFolder, db: Session = Depends(get_db)):
    """Update or move document to a folder."""
    doc = db.query(aim.Document).filter(aim.Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    doc.folder = payload.folder.strip() or "General"
    db.commit()
    return {"success": True, "id": doc.id, "folder": doc.folder}


@router.get("/documents/{user_id}/folders")
def list_user_folders(user_id: int, db: Session = Depends(get_db)):
    """List distinct folder names for a user + teacher folders."""
    results = db.query(aim.Document.folder).filter(
        (aim.Document.user_id == user_id) | (aim.Document.user_id == 1000)
    ).distinct().all()
    folders = set(["General"])
    for r in results:
        if r[0]:
            folders.add(r[0])
    return sorted(list(folders))


@router.delete("/documents/{doc_id}")
def delete_document(doc_id: int, db: Session = Depends(get_db)):
    """Delete a document and its index."""
    from ai_services.embeddings import delete_index
    
    doc = db.query(aim.Document).filter(aim.Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    
    # Delete FAISS index
    delete_index(doc.user_id, doc.id)
    
    # Delete file
    file_path = os.path.join(UPLOAD_DIR, doc.filename)
    if os.path.exists(file_path):
        os.remove(file_path)
    
    db.delete(doc)
    db.commit()
    return {"status": "deleted"}


@router.get("/documents/{doc_id}/download")
def download_document(doc_id: int, db: Session = Depends(get_db)):
    """Download the original uploaded document."""
    from fastapi.responses import FileResponse
    doc = db.query(aim.Document).filter(aim.Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    
    file_path = os.path.join(UPLOAD_DIR, doc.filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Document file not found on disk")
    
    media_type = "application/pdf" if doc.file_type.lower() == "pdf" else "application/octet-stream"
    return FileResponse(
        path=file_path,
        filename=doc.original_name,
        media_type=media_type
    )


# ============================================================
# RAG - Document Q&A
# ============================================================

@router.post("/rag/query", response_model=RAGQueryResponse)
def rag_query(req: RAGQueryRequest, db: Session = Depends(get_db)):
    """Answer a question using uploaded documents."""
    from ai_services.rag import query_with_rag
    
    # Get user's documents (including teacher's materials user_id=1000)
    if req.doc_ids:
        docs = db.query(aim.Document).filter(
            aim.Document.id.in_(req.doc_ids),
            (aim.Document.user_id == req.user_id) | (aim.Document.user_id == 1000),
            aim.Document.is_indexed == True
        ).all()
    else:
        docs = db.query(aim.Document).filter(
            (aim.Document.user_id == req.user_id) | (aim.Document.user_id == 1000),
            aim.Document.is_indexed == True
        ).all()
    
    doc_ids = [d.id for d in docs]
    doc_names = {d.id: d.original_name for d in docs}
    
    try:
        result = query_with_rag(req.user_id, doc_ids, req.question, doc_names)
    except ConnectionError as e:
        raise HTTPException(status_code=503, detail=str(e))
    
    return RAGQueryResponse(answer=result["answer"], sources=result["sources"])


# ============================================================
# AI Summarization & Notes
# ============================================================

@router.post("/summarize", response_model=SummaryResponse)
def generate_summary(req: SummaryRequest, db: Session = Depends(get_db)):
    """Generate a summary from documents."""
    from ai_services.summarizer import summarize_from_documents
    
    docs = db.query(aim.Document).filter(
        aim.Document.id.in_(req.doc_ids),
        (aim.Document.user_id == req.user_id) | (aim.Document.user_id == 1000),
        aim.Document.is_indexed == True
    ).all()
    
    if not docs:
        raise HTTPException(status_code=404, detail="No indexed documents found")
    
    doc_names = {d.id: d.original_name for d in docs}
    
    try:
        result = summarize_from_documents(
            req.user_id, [d.id for d in docs], req.summary_type, doc_names
        )
    except ConnectionError as e:
        raise HTTPException(status_code=503, detail=str(e))
    
    # Save to database
    summary_record = aim.GeneratedSummary(
        user_id=req.user_id,
        document_ids=",".join(str(d.id) for d in docs),
        summary_type=req.summary_type,
        content=result["summary"],
        doc_names=",".join(result["doc_names"])
    )
    db.add(summary_record)
    db.commit()
    db.refresh(summary_record)
    
    return SummaryResponse(
        id=summary_record.id,
        summary_type=summary_record.summary_type,
        content=summary_record.content,
        doc_names=result["doc_names"],
        created_at=summary_record.created_at.isoformat()
    )


@router.get("/summaries/{user_id}", response_model=List[SummaryResponse])
def list_summaries(user_id: int, db: Session = Depends(get_db)):
    """List all summaries for a user."""
    summaries = db.query(aim.GeneratedSummary).filter(
        aim.GeneratedSummary.user_id == user_id
    ).order_by(aim.GeneratedSummary.created_at.desc()).all()
    
    return [SummaryResponse(
        id=s.id, summary_type=s.summary_type, content=s.content,
        doc_names=s.doc_names.split(",") if s.doc_names else [],
        created_at=s.created_at.isoformat()
    ) for s in summaries]


@router.post("/generate-notes", response_model=NotesResponse)
def gen_notes(req: NotesRequest, db: Session = Depends(get_db)):
    """Generate study notes from documents."""
    from ai_services.summarizer import generate_notes_from_documents
    
    docs = db.query(aim.Document).filter(
        aim.Document.id.in_(req.doc_ids),
        (aim.Document.user_id == req.user_id) | (aim.Document.user_id == 1000),
        aim.Document.is_indexed == True
    ).all()
    
    if not docs:
        raise HTTPException(status_code=404, detail="No indexed documents found")
    
    doc_names = {d.id: d.original_name for d in docs}
    
    try:
        result = generate_notes_from_documents(
            req.user_id, [d.id for d in docs], req.note_type, doc_names
        )
    except ConnectionError as e:
        raise HTTPException(status_code=503, detail=str(e))
    
    note_record = aim.GeneratedNote(
        user_id=req.user_id,
        document_ids=",".join(str(d.id) for d in docs),
        note_type=req.note_type,
        content=result["notes"],
        doc_names=",".join(result["doc_names"])
    )
    db.add(note_record)
    db.commit()
    db.refresh(note_record)
    
    return NotesResponse(
        id=note_record.id,
        note_type=note_record.note_type,
        content=note_record.content,
        doc_names=result["doc_names"],
        created_at=note_record.created_at.isoformat()
    )


@router.get("/notes/{user_id}", response_model=List[NotesResponse])
def list_notes(user_id: int, db: Session = Depends(get_db)):
    """List all notes for a user."""
    notes = db.query(aim.GeneratedNote).filter(
        aim.GeneratedNote.user_id == user_id
    ).order_by(aim.GeneratedNote.created_at.desc()).all()
    
    return [NotesResponse(
        id=n.id, note_type=n.note_type, content=n.content,
        doc_names=n.doc_names.split(",") if n.doc_names else [],
        created_at=n.created_at.isoformat()
    ) for n in notes]


# ============================================================
# Quiz Generation
# ============================================================

@router.post("/quiz/generate", response_model=QuizResponse)
def gen_quiz(req: QuizGenerateRequest, db: Session = Depends(get_db)):
    """Generate a quiz from documents."""
    from ai_services.quiz_generator import generate_quiz
    
    docs = db.query(aim.Document).filter(
        aim.Document.id.in_(req.doc_ids),
        (aim.Document.user_id == req.user_id) | (aim.Document.user_id == 1000),
        aim.Document.is_indexed == True
    ).all()
    
    if not docs:
        raise HTTPException(status_code=404, detail="No indexed documents found")
    
    doc_names = {d.id: d.original_name for d in docs}
    
    try:
        result = generate_quiz(
            req.user_id, [d.id for d in docs],
            req.num_questions, req.difficulty, req.question_types, doc_names
        )
    except ConnectionError as e:
        raise HTTPException(status_code=503, detail=str(e))
    
    if not result["questions"]:
        raise HTTPException(status_code=500, detail="Failed to generate quiz questions. Please try again.")
    
    # Save quiz to database
    quiz = aim.Quiz(
        user_id=req.user_id,
        title=result["title"],
        difficulty=result["difficulty"],
        question_count=len(result["questions"]),
        document_ids=",".join(str(d.id) for d in docs),
        source_docs=",".join(result["source_docs"])
    )
    db.add(quiz)
    db.commit()
    db.refresh(quiz)
    
    # Save questions
    db_questions = []
    for q in result["questions"]:
        dbq = aim.QuizQuestion(
            quiz_id=quiz.id,
            question_type=q["question_type"],
            question_text=q["question"],
            options_json=json.dumps(q["options"]),
            correct_answer=q["correct_answer"],
            explanation=q.get("explanation", "")
        )
        db.add(dbq)
        db_questions.append(dbq)
    db.commit()
    
    # Refresh to get IDs
    for q in db_questions:
        db.refresh(q)
    
    return QuizResponse(
        id=quiz.id,
        title=quiz.title,
        difficulty=quiz.difficulty,
        question_count=quiz.question_count,
        source_docs=result["source_docs"],
        questions=[QuizQuestionItem(
            id=q.id, question_type=q.question_type,
            question=q.question_text,
            options=json.loads(q.options_json)
        ) for q in db_questions],
        created_at=quiz.created_at.isoformat()
    )


@router.get("/quiz/{quiz_id}", response_model=QuizResponse)
def get_quiz(quiz_id: int, db: Session = Depends(get_db)):
    """Get a quiz by ID."""
    quiz = db.query(aim.Quiz).filter(aim.Quiz.id == quiz_id).first()
    if not quiz:
        raise HTTPException(status_code=404, detail="Quiz not found")
    
    questions = db.query(aim.QuizQuestion).filter(
        aim.QuizQuestion.quiz_id == quiz_id
    ).all()
    
    return QuizResponse(
        id=quiz.id,
        title=quiz.title,
        difficulty=quiz.difficulty,
        question_count=quiz.question_count,
        source_docs=quiz.source_docs.split(",") if quiz.source_docs else [],
        questions=[QuizQuestionItem(
            id=q.id, question_type=q.question_type,
            question=q.question_text,
            options=json.loads(q.options_json) if q.options_json else []
        ) for q in questions],
        created_at=quiz.created_at.isoformat()
    )


@router.post("/quiz/{quiz_id}/submit", response_model=QuizSubmitResponse)
def submit_quiz(quiz_id: int, req: QuizSubmitRequest, db: Session = Depends(get_db)):
    """Submit quiz answers and get results."""
    from ai_services.quiz_generator import evaluate_answer
    
    quiz = db.query(aim.Quiz).filter(aim.Quiz.id == quiz_id).first()
    if not quiz:
        raise HTTPException(status_code=404, detail="Quiz not found")
    
    questions = db.query(aim.QuizQuestion).filter(
        aim.QuizQuestion.quiz_id == quiz_id
    ).all()
    
    results = []
    score = 0
    for q in questions:
        q_id_str = str(q.id)
        user_answer = req.answers.get(q_id_str, "")
        
        evaluation = evaluate_answer({
            "correct_answer": q.correct_answer,
            "question_type": q.question_type,
            "explanation": q.explanation
        }, user_answer)
        
        if evaluation["is_correct"]:
            score += 1
        
        results.append(QuizResultItem(
            question_id=q.id,
            question=q.question_text,
            user_answer=user_answer,
            correct_answer=q.correct_answer,
            is_correct=evaluation["is_correct"],
            explanation=evaluation["explanation"]
        ))
    
    total = len(questions)
    percentage = round((score / total * 100), 1) if total > 0 else 0
    
    # Save attempt
    attempt = aim.QuizAttempt(
        quiz_id=quiz_id,
        user_id=req.user_id,
        score=score,
        total=total,
        percentage=percentage,
        answers_json=json.dumps(req.answers)
    )
    db.add(attempt)
    db.commit()
    
    return QuizSubmitResponse(
        quiz_id=quiz_id, score=score, total=total,
        percentage=percentage, results=results
    )


@router.get("/quiz/attempts/{user_id}", response_model=List[QuizAttemptItem])
@router.get("/quiz/history/{user_id}", response_model=List[QuizAttemptItem])
def list_quiz_attempts(user_id: int, db: Session = Depends(get_db)):
    """List quiz attempts for a user."""
    attempts = db.query(aim.QuizAttempt).filter(
        aim.QuizAttempt.user_id == user_id
    ).order_by(aim.QuizAttempt.completed_at.desc()).all()
    
    result = []
    for a in attempts:
        quiz = db.query(aim.Quiz).filter(aim.Quiz.id == a.quiz_id).first()
        result.append(QuizAttemptItem(
            id=a.id, quiz_id=a.quiz_id,
            quiz_title=quiz.title if quiz else "Unknown Quiz",
            score=a.score, total=a.total, percentage=a.percentage,
            completed_at=a.completed_at.isoformat()
        ))
    return result


@router.get("/quizzes/{user_id}")
def list_quizzes(user_id: int, db: Session = Depends(get_db)):
    """List all quizzes for a user."""
    quizzes = db.query(aim.Quiz).filter(
        aim.Quiz.user_id == user_id
    ).order_by(aim.Quiz.created_at.desc()).all()
    
    return [{
        "id": q.id,
        "title": q.title,
        "difficulty": q.difficulty,
        "question_count": q.question_count,
        "source_docs": q.source_docs.split(",") if q.source_docs else [],
        "created_at": q.created_at.isoformat()
    } for q in quizzes]


# ============================================================
# Flashcard Generation
# ============================================================

@router.post("/flashcards/generate", response_model=FlashcardDeckResponse)
def gen_flashcards(req: FlashcardGenerateRequest, db: Session = Depends(get_db)):
    """Generate flashcards from documents."""
    from ai_services.flashcard_generator import generate_flashcards
    
    docs = db.query(aim.Document).filter(
        aim.Document.id.in_(req.doc_ids),
        (aim.Document.user_id == req.user_id) | (aim.Document.user_id == 1000),
        aim.Document.is_indexed == True
    ).all()
    
    if not docs:
        raise HTTPException(status_code=404, detail="No indexed documents found")
    
    doc_names = {d.id: d.original_name for d in docs}
    
    try:
        result = generate_flashcards(
            req.user_id, [d.id for d in docs], req.num_cards, doc_names
        )
    except ConnectionError as e:
        raise HTTPException(status_code=503, detail=str(e))
    
    if not result["cards"]:
        raise HTTPException(status_code=500, detail="Failed to generate flashcards. Please try again.")
    
    # Save deck
    deck = aim.FlashcardDeck(
        user_id=req.user_id,
        title=result["title"],
        card_count=len(result["cards"]),
        document_ids=",".join(str(d.id) for d in docs),
        source_docs=",".join(result["source_docs"])
    )
    db.add(deck)
    db.commit()
    db.refresh(deck)
    
    # Save cards
    db_cards = []
    for card_data in result["cards"]:
        card = aim.Flashcard(
            deck_id=deck.id,
            front=card_data["front"],
            back=card_data["back"],
            topic=card_data.get("topic", "General")
        )
        db.add(card)
        db_cards.append(card)
    db.commit()
    for c in db_cards:
        db.refresh(c)
    
    return FlashcardDeckResponse(
        id=deck.id,
        title=deck.title,
        card_count=deck.card_count,
        source_docs=result["source_docs"],
        created_at=deck.created_at.isoformat(),
        cards=[FlashcardItem(id=c.id, front=c.front, back=c.back, topic=c.topic, status="unseen") for c in db_cards]
    )


@router.get("/flashcards/decks/{user_id}", response_model=List[FlashcardDeckResponse])
def list_flashcard_decks(user_id: int, db: Session = Depends(get_db)):
    """List flashcard decks for a user."""
    decks = db.query(aim.FlashcardDeck).filter(
        aim.FlashcardDeck.user_id == user_id
    ).order_by(aim.FlashcardDeck.created_at.desc()).all()
    
    return [FlashcardDeckResponse(
        id=d.id, title=d.title, card_count=d.card_count,
        source_docs=d.source_docs.split(",") if d.source_docs else [],
        created_at=d.created_at.isoformat()
    ) for d in decks]


@router.get("/flashcards/deck/{deck_id}", response_model=FlashcardDeckDetailResponse)
def get_flashcard_deck(deck_id: int, user_id: int = 0, db: Session = Depends(get_db)):
    """Get a flashcard deck with all cards."""
    deck = db.query(aim.FlashcardDeck).filter(aim.FlashcardDeck.id == deck_id).first()
    if not deck:
        raise HTTPException(status_code=404, detail="Deck not found")
    
    cards = db.query(aim.Flashcard).filter(aim.Flashcard.deck_id == deck_id).all()
    
    card_items = []
    for c in cards:
        # Get progress if user_id provided
        status = "unseen"
        if user_id > 0:
            progress = db.query(aim.FlashcardProgress).filter(
                aim.FlashcardProgress.flashcard_id == c.id,
                aim.FlashcardProgress.user_id == user_id
            ).first()
            if progress:
                status = progress.status
        
        card_items.append(FlashcardItem(
            id=c.id, front=c.front, back=c.back,
            topic=c.topic, status=status
        ))
    
    return FlashcardDeckDetailResponse(
        id=deck.id,
        title=deck.title,
        source_docs=deck.source_docs.split(",") if deck.source_docs else [],
        cards=card_items,
        created_at=deck.created_at.isoformat()
    )


@router.put("/flashcards/{card_id}/progress")
def update_flashcard_progress(card_id: int, req: FlashcardProgressUpdate, db: Session = Depends(get_db)):
    """Update flashcard progress (know/need_revision)."""
    card = db.query(aim.Flashcard).filter(aim.Flashcard.id == card_id).first()
    if not card:
        raise HTTPException(status_code=404, detail="Card not found")
    
    progress = db.query(aim.FlashcardProgress).filter(
        aim.FlashcardProgress.flashcard_id == card_id,
        aim.FlashcardProgress.user_id == req.user_id
    ).first()
    
    if progress:
        progress.status = req.status
        progress.last_reviewed = datetime.utcnow()
    else:
        progress = aim.FlashcardProgress(
            flashcard_id=card_id,
            user_id=req.user_id,
            status=req.status
        )
        db.add(progress)
    
    db.commit()
    return {"status": "updated"}


@router.delete("/flashcards/deck/{deck_id}")
def delete_flashcard_deck(deck_id: int, db: Session = Depends(get_db)):
    """Delete a flashcard deck."""
    deck = db.query(aim.FlashcardDeck).filter(aim.FlashcardDeck.id == deck_id).first()
    if not deck:
        raise HTTPException(status_code=404, detail="Deck not found")
    db.delete(deck)
    db.commit()
    return {"status": "deleted"}

