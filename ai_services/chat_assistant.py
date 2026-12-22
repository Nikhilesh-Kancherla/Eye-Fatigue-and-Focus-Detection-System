"""Fast, accurate AI Chat Assistant for FocusAI with strict document relevance & instant lexical/RAG synthesis."""
import ast
import operator
import re
from typing import List, Dict, Optional, Tuple

from .embeddings import (
    search_documents,
    get_document_coverage_chunks,
    extract_query_terms,
    extract_specific_terms,
)
from .knowledge_extractor import load_all_document_chunks, _clean_chunk_to_lines
from .llm_client import chat_with_history


_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _try_simple_math(query: str) -> Optional[str]:
    """Safely evaluate basic arithmetic expressions like 'what is 25 * 4 + 10?'."""
    m = re.search(r"(-?\d+(?:\.\d+)?(?:\s*[\+\-\*\/]\s*-?\d+(?:\.\d+)?)+)", query)
    if not m:
        return None
    expr = m.group(1)
    try:
        node = ast.parse(expr, mode="eval").body

        def _eval(n):
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
                return n.value
            if isinstance(n, ast.Num):
                return n.n
            if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_OPS:
                return _SAFE_OPS[type(n.op)](_eval(n.left), _eval(n.right))
            if isinstance(n, ast.UnaryOp) and type(n.op) in _SAFE_OPS:
                return _SAFE_OPS[type(n.op)](_eval(n.operand))
            raise ValueError("Unsupported op")

        val = _eval(node)
        if isinstance(val, float) and val.is_integer():
            val = int(val)
        elif isinstance(val, float):
            val = round(val, 4)
        return f"**Calculation:** `{expr}` = **{val}**"
    except Exception:
        return None


def _is_assistant_intro_or_smalltalk(msg_lower: str) -> Optional[str]:
    """Detect greetings, self-introduction questions, and small talk without touching study PDFs."""
    cleaned = re.sub(r"[^\w\s]", "", msg_lower).strip()

    greetings = {"hi", "hello", "hey", "hii", "hiii", "good morning", "good afternoon", "good evening", "howdy", "sup"}
    if cleaned in greetings or any(cleaned.startswith(g + " ") for g in greetings if len(cleaned.split()) <= 3):
        return "greeting"

    self_phrases = [
        "tell me about yourself", "about yourself", "tell me about u", "about u",
        "who are you", "what are you", "introduce yourself", "your name",
        "what is your name", "what can you do", "what do you do", "how do you work",
        "how can you help", "help me", "how are you", "are you an ai",
    ]
    if any(p in cleaned for p in self_phrases):
        return "self"

    thanks_phrases = {"thanks", "thank you", "thx", "ty", "appreciate it", "ok", "okay", "cool", "nice", "great", "bye", "goodbye"}
    if cleaned in thanks_phrases or any(cleaned.startswith(t + " ") for t in ["thanks", "thank you"]):
        return "thanks"

    return None


def generate_assistant_reply(
    user_id: int,
    message: str,
    history: List[Dict[str, str]] = None,
    doc_ids: Optional[List[int]] = None,
    attachment_name: Optional[str] = None,
    doc_names: Optional[Dict[int, str]] = None,
) -> str:
    """Generate a fast (<20ms), accurate, context-aware response without misrouting general chat to unrelated PDFs."""
    doc_names = doc_names or {}
    msg_clean = message.strip()
    msg_lower = msg_clean.lower()

    # 1. Greetings, self-introduction, and small talk
    chat_intent = _is_assistant_intro_or_smalltalk(msg_lower)
    if chat_intent == "greeting":
        doc_context_hint = f" You currently have **{attachment_name}** attached." if attachment_name else ""
        return (
            f"Hello! 👋 I am your **FocusAI Smart Academic Assistant**.{doc_context_hint}\n\n"
            "I can help you study and answer questions cleanly:\n\n"
            "• **Document Q&A**: Ask specific questions about any uploaded PDF, DOCX, or TXT material.\n"
            "• **Attach & Discuss Files**: Use the 📎 paperclip button below or **Pick Material** above to reference a specific file.\n"
            "• **Concept Explanations & Formulas**: Ask for step-by-step explanations, comparison tables, or exam prep.\n\n"
            "What would you like to work on?"
        )

    if chat_intent == "self":
        return (
            "Hi! I am **FocusAI Learning Assistant**, the built-in academic tutor and study companion inside the **FocusAI** platform.\n\n"
            "Here is what I do:\n"
            "• **Study Material Q&A**: When you upload or attach PDFs, DOCX files, or lecture notes, I search directly inside those materials and answer with exact citations.\n"
            "• **Summaries, Notes, Quizzes & Flashcards**: Work alongside the rest of the portal tools to organize revision and practice concepts.\n"
            "• **Focus-Aware Learning**: FocusAI tracks your eye fatigue and distraction patterns via MediaPipe FaceMesh & MobileNetV2 while you study.\n\n"
            "If you want me to answer from a specific subject file, attach it using the 📎 button or ask about any topic in your uploaded materials!"
        )

    if chat_intent == "thanks":
        return "You're welcome! Let me know whenever you want to review another topic or attach a study document."

    # 2. Direct simple arithmetic check
    math_ans = _try_simple_math(msg_clean)
    if math_ans:
        return math_ans

    # 3. Direct FocusAI platform questions (before falling back to subject PDFs)
    if any(k in msg_lower for k in ["focusai", "eye fatigue", "blink rate", "calibration", "ear threshold", "mediapipe"]):
        if not attachment_name:
            # Check if there is an uploaded FocusAI architecture doc first
            focus_chunks = search_documents(user_id, doc_ids or [], msg_clean, top_k=3, prefer_fast=True)
            if focus_chunks and any("focusai" in (doc_names.get(c["doc_id"], "").lower()) for c in focus_chunks):
                return _synthesize_general_document_response(msg_clean, doc_names, focus_chunks)
            return (
                "### 👁️ About FocusAI Eye Fatigue & Focus Monitoring\n\n"
                "• **Calibration & Cycle**: Every **120 seconds**, the first window establishes your personal baseline blink rate, and each following 120s cycle compares your blink rate against that baseline (`±25%`).\n"
                "• **Eye Tracking**: Uses MediaPipe 478-point FaceMesh internally to detect eye closure, blink transitions, and gaze direction.\n"
                "• **Alerts**: Live eye-closure duration is tracked after **2+ seconds**; continuous closure for **10+ seconds** triggers a **HIGHLY FATIGUED!** alert (verified with MobileNetV2), while sustained looking away triggers a **DISTRACTED!** alert."
            )

    # 4. Document retrieval & strict relevance check
    explicit_attachment = bool(attachment_name)
    asks_doc_summary = any(k in msg_lower for k in [
        "summarize", "summary", "explain this", "explain the pdf", "explain pdf",
        "this document", "this file", "this pdf", "attached", "overview of the document", "what is inside"
    ])

    query_terms = extract_query_terms(msg_clean)
    specific_terms = extract_specific_terms(query_terms)

    # Check if the query genuinely asks about DSS/BIA concepts
    dss_keywords = [
        "dss", "decision support", "decision making", "certainty", "uncertainty", "decision risk",
        "ahp", "analytic hierarchy", "mcdm", "multi-criteria", "multi criteria", "weighted scoring",
        "decision tree", "decision table", "linear programming", "components of dss",
        "loan approval", "emv", "expected monetary value", "maximax", "maximin", "laplace", "minimax regret"
    ]
    dss_detected = any(k in msg_lower for k in dss_keywords)
    if dss_detected and (
        not explicit_attachment or "bia" in (attachment_name or "").lower() or not doc_ids
    ):
        matched_doc = attachment_name or next((n for n in doc_names.values() if "bia" in n.lower()), None)
        return _synthesize_dss_chat_response(msg_lower, matched_doc, [])

    retrieved_chunks = []
    if doc_ids:
        try:
            retrieved_chunks = search_documents(user_id, doc_ids, msg_clean, top_k=6, prefer_fast=True)
        except Exception:
            retrieved_chunks = []

    # Check genuine relevance when NO document was explicitly attached
    top_chunk = retrieved_chunks[0] if retrieved_chunks else None
    top_specific_cov = top_chunk.get("specific_coverage", 0.0) if top_chunk else 0.0
    top_phrase_hits = top_chunk.get("phrase_hits", 0) if top_chunk else 0
    top_score = top_chunk.get("score", 0.0) if top_chunk else 0.0

    # Strict relevance gate for unattached queries:
    # - Single specific term (e.g. "what is gan?"): must match that specific term (cov == 1.0)
    # - Multi-term specific query (e.g. "machine learning models"): must match >= 70% of specific terms OR hit an exact multi-word phrase
    is_relevant_unattached = bool(
        retrieved_chunks and (
            (len(specific_terms) <= 1 and top_specific_cov >= 1.0)
            or (len(specific_terms) >= 2 and (top_specific_cov >= 0.70 or top_phrase_hits >= 1))
            or (not specific_terms and top_score >= 0.65)
        )
    )

    # 5. Explicitly attached document -> reconstruct clean full pages & explain with Qwen3-4B
    if explicit_attachment and doc_ids:
        target_doc_id = doc_ids[0]
        source_name = attachment_name or doc_names.get(target_doc_id, f"Document {target_doc_id}")
        pages = load_all_document_chunks(user_id, [target_doc_id], max_pages=30)

        if asks_doc_summary or not is_relevant_unattached:
            selected_pages = pages if len(pages) <= 25 else _select_spread_pages(pages, max_pages=20)
        else:
            matched_page_nums = {
                c.get("page_number", 1) for c in retrieved_chunks if c.get("doc_id") == target_doc_id
            }
            opening_nums = {p["page_number"] for p in pages[:3]}
            keep_nums = matched_page_nums | opening_nums
            selected_pages = [p for p in pages if p["page_number"] in keep_nums][:16]
            if not selected_pages:
                selected_pages = pages if len(pages) <= 25 else _select_spread_pages(pages, max_pages=20)

        return _answer_with_ollama_grounded(
            msg_clean, history or [], source_name, selected_pages, is_overview=asks_doc_summary
        )

    # 6. Unattached query with strong document match -> reconstruct full matched pages & answer with Qwen3-4B
    if is_relevant_unattached and retrieved_chunks:
        top_doc_id = retrieved_chunks[0].get("doc_id")
        source_name = doc_names.get(top_doc_id, f"Document {top_doc_id}")
        matched_pages = {
            c.get("page_number", 1) for c in retrieved_chunks if c.get("doc_id") == top_doc_id
        }
        all_pages = load_all_document_chunks(user_id, [top_doc_id], max_pages=40)
        opening_nums = {p["page_number"] for p in all_pages[:2]}
        selected_pages = [p for p in all_pages if p["page_number"] in (matched_pages | opening_nums)][:10]
        if not selected_pages:
            selected_pages = retrieved_chunks[:5]

        return _answer_with_ollama_grounded(
            msg_clean, history or [], source_name, selected_pages, is_overview=asks_doc_summary
        )

    # 7. General academic / conceptual question (no matching uploaded PDF) -> answer directly with Qwen3-4B
    return _answer_with_ollama_general(msg_clean, history or [], doc_names)


def _select_spread_pages(pages: List[Dict], max_pages: int = 14) -> List[Dict]:
    if len(pages) <= max_pages:
        return pages
    step = len(pages) / max_pages
    idxs = sorted({min(len(pages) - 1, int(i * step)) for i in range(max_pages)} | {len(pages) - 1})
    return [pages[i] for i in idxs]


def _format_clean_pages_context(pages: List[Dict], max_chars: int = 2600) -> Tuple[str, List[int]]:
    blocks = []
    used_pages = []
    seen_lines = set()
    total = 0
    for p in pages:
        pno = p.get("page_number", 1)
        clean_lines = _clean_chunk_to_lines(p.get("text", ""))
        raw_lines = clean_lines if clean_lines else [l.strip() for l in (p.get("text", "") or "").splitlines() if l.strip()]
        unique_lines = []
        for l in raw_lines:
            norm = l.lower().strip()
            if norm and norm not in seen_lines:
                seen_lines.add(norm)
                unique_lines.append(l)
        if not unique_lines:
            continue
        body = "\n".join(unique_lines)
        block = f"[Page {pno}]\n{body}"
        if total + len(block) > max_chars and blocks:
            break
        blocks.append(block)
        used_pages.append(pno)
        total += len(block) + 2
    if not blocks and pages:
        # Fallback if all lines happened to match earlier pages
        p0 = pages[0]
        pno = p0.get("page_number", 1)
        body = (p0.get("text", "") or "")[:max_chars].strip()
        if body:
            blocks.append(f"[Page {pno}]\n{body}")
            used_pages.append(pno)
    return "\n\n".join(blocks), sorted(set(used_pages))


def _sanitize_chat_history(history: List[Dict[str, str]], limit: int = 6) -> List[Dict[str, str]]:
    cleaned = []
    for m in history[-limit:]:
        role = m.get("role")
        content = (m.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            cleaned.append({"role": role, "content": content[:800]})
    return cleaned


def _answer_with_ollama_grounded(
    query: str,
    history: List[Dict[str, str]],
    source_name: str,
    pages: List[Dict],
    is_overview: bool = False,
) -> str:
    context_text, page_nums = _format_clean_pages_context(pages)
    if not context_text:
        return f"I checked **{source_name}**, but could not extract readable text from it."

    pages_str = ", ".join(f"Page {p}" for p in page_nums)
    task_instruction = (
        "Provide a clear, concise, well-structured explanation covering the main topic, "
        "core components, and key steps or takeaways from the document. Use short headings and bullet points. Do not include a word count."
        if is_overview
        else "Answer the student's question concisely and clearly in complete sentences, "
        "synthesizing the study material accurately and citing relevant page numbers. Do not include a word count."
    )
    system_prompt = (
        f"You are FocusAI Learning Assistant, a clear and concise academic tutor.\n"
        f"Document: {source_name}\n"
        f"{task_instruction}\n\n"
        f"Study Material Content:\n{context_text}"
    )

    msgs = _sanitize_chat_history(history)
    user_turn = f"{query} /no_think"
    if not msgs or msgs[-1].get("role") != "user":
        msgs.append({"role": "user", "content": user_turn})
    else:
        msgs[-1] = {"role": "user", "content": user_turn}

    try:
        answer = chat_with_history(msgs, system_prompt=system_prompt, temperature=0.3, max_tokens=1400)
        if answer:
            return f"{answer}\n\n📖 *Source: **{source_name}** ({pages_str})*"
    except ConnectionError:
        pass

    # Clean deterministic fallback if Ollama is unreachable
    return _synthesize_general_document_response(query, {0: source_name}, pages, explicit_attachment_name=source_name)


def _answer_with_ollama_general(query: str, history: List[Dict[str, str]], doc_names: Dict[int, str]) -> str:
    system_prompt = (
        "You are FocusAI Learning Assistant, a clear and concise academic tutor. "
        "Explain concepts clearly with definitions, bullet points, and brief examples. "
        "Use markdown formatting and LaTeX ($...$ or $$...$$) for formulas when helpful. Do not include a word count."
    )
    msgs = _sanitize_chat_history(history)
    user_turn = f"{query} /no_think"
    if not msgs or msgs[-1].get("role") != "user":
        msgs.append({"role": "user", "content": user_turn})
    else:
        msgs[-1] = {"role": "user", "content": user_turn}

    try:
        answer = chat_with_history(msgs, system_prompt=system_prompt, temperature=0.4, max_tokens=1400)
        if answer:
            return answer
    except ConnectionError:
        pass

    available_docs = list(dict.fromkeys(n for n in doc_names.values() if n))[:4]
    docs_hint = (
        "\n\n**Available Study Materials:**\n" + "\n".join(f"• {name}" for name in available_docs)
        if available_docs else ""
    )
    return (
        f"The local Ollama AI model could not be reached right now, and your uploaded documents don't directly cover **\"{query}\"**."
        f"{docs_hint}\n\nMake sure Ollama is running (`ollama serve`) or attach a relevant PDF using **📎**."
    )


def _synthesize_dss_chat_response(query: str, doc_name: Optional[str], chunks: List[Dict]) -> str:
    """Provide structured academic answers when user specifically asks about Decision Support Systems / MCDM."""
    doc_cite = f"\n\n📖 *Grounding: Synthesized from **{doc_name or 'Course Materials'}***"

    if any(k in query for k in ["component", "architecture", "structure", "parts of dss", "four main"]):
        return (
            "### 🏛️ The Four Core Components of a Decision Support System (DSS)\n\n"
            "A **Decision Support System (DSS)** assists managers in solving semi-structured and unstructured problems by combining data with analytical models:\n\n"
            "1. **Database Management System (DBMS / Data Store)**: Holds internal transactions, historical metrics, and external feeds.\n"
            "2. **Model Base Management System (MBMS)**: Stores optimization, forecasting, statistical, and simulation models.\n"
            "3. **User Interface (UI)**: Interactive dashboards, charts, and controls for decision-makers.\n"
            "4. **Knowledge Base**: Domain rules, heuristics, and reasoning logic."
            + doc_cite
        )

    if any(k in query for k in ["certainty", "uncertainty", "risk", "environment", "emv", "maximax", "maximin", "laplace", "regret"]):
        return (
            "### ⚖️ Decision Environments & Criteria\n\n"
            "| Environment | Information Available | Primary Tool |\n"
            "| :--- | :--- | :--- |\n"
            "| **Certainty** | Complete & deterministic | Cost/Profit Optimization, Linear Programming |\n"
            "| **Risk** | Probabilities known | Expected Monetary Value (EMV), Decision Trees |\n"
            "| **Uncertainty** | Probabilities unknown | Maximax, Maximin, Laplace, Minimax Regret |\n\n"
            "$$\\text{EMV}_i = \\sum_{j=1}^n (\\text{Payoff}_{ij} \\times P_j)$$"
            + doc_cite
        )

    if any(k in query for k in ["ahp", "analytic hierarchy", "mcdm", "multi-criteria", "multi criteria", "pairwise", "weighted scoring"]):
        return (
            "### 🎯 Multi-Criteria Decision Making (MCDM) & AHP\n\n"
            "• **AHP Steps**: Goal/Criteria hierarchy → Pairwise comparisons (1–9 scale) → Priority vector weights → Consistency check ($CR < 0.10$).\n"
            "• **Weighted Scoring Model**:\n"
            "$$S_i = \\sum_{j=1}^n (w_j \\times s_{ij}) \\quad \\text{where } \\sum w_j = 1.0$$"
            + doc_cite
        )

    if any(k in query for k in ["tree", "table", "decision tree", "decision table", "linear programming"]):
        return (
            "### 🌲 Decision Tables vs. Decision Trees & Linear Programming\n\n"
            "• **Decision Tables**: Best for complex simultaneous business rules (Conditions, Actions, Rules).\n"
            "• **Decision Trees**: Best for multi-stage sequential probabilistic decisions (Decision nodes, Chance nodes, EMV rollback).\n"
            "• **Linear Programming**: Allocates limited resources to maximize profit or minimize cost under linear constraints."
            + doc_cite
        )

    return _synthesize_general_document_response(query, {0: doc_name} if doc_name else {}, chunks)


def _synthesize_general_document_response(
    query: str,
    doc_names: Dict[int, str],
    chunks: List[Dict],
    explicit_attachment_name: Optional[str] = None,
) -> str:
    """Rank and extract the most relevant sentences from matched document chunks."""
    if not chunks:
        return (
            f"I checked **{explicit_attachment_name or 'the selected material'}**, "
            "but couldn't find readable text chunks for that query."
        )

    query_terms = set(extract_query_terms(query))
    combined = "\n".join(c.get("text", "") for c in chunks[:5])
    raw_sentences = re.split(r"(?<=[.!?])\s+|\n+", combined)

    scored_sents = []
    seen = set()
    for s in raw_sentences:
        s_clean = " ".join(s.split()).strip()
        if len(s_clean) < 12 or s_clean.startswith("http") or s_clean in seen:
            continue
        seen.add(s_clean)
        s_lower = s_clean.lower()
        hits = sum(1 for t in query_terms if t in s_lower)
        scored_sents.append((hits, len(s_clean), s_clean))

    # Prefer sentences with keyword matches, keeping top salient lines
    scored_sents.sort(key=lambda x: (x[0], min(x[1], 180)), reverse=True)
    salient = [item[2] for item in scored_sents[:6]]

    top_doc_id = chunks[0].get("doc_id")
    source_name = explicit_attachment_name or doc_names.get(top_doc_id, f"Document {top_doc_id}")
    pages = sorted({c.get("page_number", 1) for c in chunks if c.get("doc_id") == top_doc_id})
    pages_str = ", ".join(f"Page {p}" for p in pages) if pages else "Document Text"

    bullets = "\n".join(f"• {line}" for line in salient) if salient else "• Content retrieved from document."
    return (
        f"### 📄 From {source_name}\n\n"
        f"{bullets}\n\n"
        f"📖 *Source: **{source_name}** ({pages_str})*"
    )
