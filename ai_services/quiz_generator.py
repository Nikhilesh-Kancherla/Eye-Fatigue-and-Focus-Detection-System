"""AI Quiz Generation module with universal multi-page knowledge extraction."""
import json
import re
import random
from typing import List, Dict, Optional
from .knowledge_extractor import load_all_document_chunks, extract_document_knowledge


def generate_quiz(
    user_id: int,
    doc_ids: List[int],
    num_questions: int = 5,
    difficulty: str = "medium",
    question_types: List[str] = None,
    doc_names: Optional[Dict[int, str]] = None
) -> Dict:
    """Generate a quiz from uploaded documents covering all sections/pages."""
    if question_types is None:
        question_types = ["mcq", "true_false", "short_answer"]

    results = load_all_document_chunks(user_id, doc_ids, max_pages=50)

    if not results:
        return {
            "title": "Quiz",
            "questions": [],
            "difficulty": difficulty,
            "source_docs": [],
            "error": "No content found in documents to generate quiz from."
        }

    names_used = {
        (doc_names.get(r["doc_id"], f"Document {r['doc_id']}") if doc_names else f"Document {r['doc_id']}")
        for r in results
    }

    questions = _generate_academic_quiz(results, num_questions, difficulty, question_types)

    return {
        "title": f"Quiz - {difficulty.capitalize()} Level",
        "questions": questions[:num_questions],
        "difficulty": difficulty,
        "source_docs": list(names_used)
    }


def _generate_academic_quiz(
    chunks: List[Dict],
    num_questions: int,
    difficulty: str,
    question_types: List[str]
) -> List[Dict]:
    """Dynamically generate high-quality academic questions covering all pages for ANY uploaded document."""
    full_text = "\n".join([c.get("text", c.get("content", "")) for c in chunks])
    full_lower = full_text.lower()
    is_dss = 'decision' in full_lower and ('support' in full_lower or 'dss' in full_lower or 'criteria' in full_lower)

    concepts = []

    if is_dss:
        major_patterns = [
            (r'decisions?\s+under\s+certainty[^\.\n]*[\.\n]([^\.\n]+[\.][^\.\n]+[\.])', 'Decisions Under Certainty', 'When decisions are made under certainty, the outcomes are fully known and predictable with no ambiguity.'),
            (r'decision[- ]making\s+under\s+uncertainty[^\.\n]*[\.\n]([^\.\n]+[\.][^\.\n]+[\.])', 'Decision-Making Under Uncertainty', 'Decisions under uncertainty involve situations where outcomes are unknown and no probabilities can be assigned.'),
            (r'decision[- ]making\s+under\s+risk[^\.\n]*[\.\n]([^\.\n]+[\.][^\.\n]+[\.])', 'Decision-Making Under Risk', 'Decision-making under risk occurs when probabilities of potential outcomes are known or can be estimated.'),
            (r'components\s+of\s+dss[^\.\n]*[\.\n]([^\.\n]+[\.][^\.\n]+[\.])', 'Components of DSS', 'A DSS is built on four main components: the database, model base, user interface, and knowledge base.'),
            (r'structure\s+of\s+dss[^\.\n]*[\.\n]([^\.\n]+[\.][^\.\n]+[\.])', 'Structure of DSS Models', 'The structure of DSS can be classified into data-driven, model-driven, and knowledge-driven systems.'),
            (r'analytic\s+hierarchy\s+process\s*\(ahp\)[^\.\n]*[\.\n]([^\.\n]+[\.][^\.\n]+[\.])', 'Analytic Hierarchy Process (AHP)', 'AHP structures decision-making by comparing criteria in pairwise fashion within a hierarchical model.'),
            (r'weighted\s+scoring\s+models?[^\.\n]*[\.\n]([^\.\n]+[\.][^\.\n]+[\.])', 'Weighted Scoring Models', 'Weighted scoring models assign a weight to each criterion and score alternatives accordingly.'),
            (r'decision\s+trees?[^\.\n]*[\.\n]([^\.\n]+[\.][^\.\n]+[\.])', 'Decision Trees', 'Decision trees graphically represent decisions and possible outcomes using decision points and chance nodes.'),
            (r'decision\s+tables?[^\.\n]*[\.\n]([^\.\n]+[\.][^\.\n]+[\.])', 'Decision Tables', 'Decision tables organize decisions in a structured way by mapping conditions directly to specific actions.'),
            (r'linear\s+programming|optimization\s+techniques?[^\.\n]*[\.\n]([^\.\n]+[\.][^\.\n]+[\.])', 'Optimization Models (Linear Programming)', 'Optimization techniques such as Linear Programming help find the best outcome given mathematical constraints.'),
            (r'multi[- ]criteria\s+decision\s+making|mcdm[^\.\n]*[\.\n]([^\.\n]+[\.][^\.\n]+[\.])', 'Multi-Criteria Decision Making (MCDM)', 'MCDM evaluates multiple conflicting criteria simultaneously to determine the most balanced and optimal decision.')
        ]
        for pat, title, default_fact in major_patterns:
            m = re.search(pat, full_text, re.IGNORECASE)
            fact = (m.group(1).strip().replace('\n', ' ') if m and m.group(1) else default_fact)
            fact = re.sub(r'\s+', ' ', fact)
            if len(fact) < 25 or len(fact) > 250:
                fact = default_fact
            concepts.append({'term': title, 'desc': fact, 'page': 1})

    # Universal extraction across all pages (handles slide decks, PDFs, DOCX, TXT)
    extracted = extract_document_knowledge(chunks)
    for cp in extracted.get("concepts", []):
        concepts.append({"term": cp["term"], "desc": cp["desc"], "page": cp.get("page", 1)})

    # Deduplicate concepts by term name
    seen = set()
    unique_concepts = []
    for cp in concepts:
        k = cp['term'].lower()
        if k not in seen:
            seen.add(k)
            unique_concepts.append(cp)

    if not unique_concepts:
        unique_concepts.append({
            'term': "Core Subject Methodology",
            'desc': "Foundational theoretical principles and operational criteria established in curriculum.",
            'page': 1
        })

    terms_pool = [c['term'] for c in unique_concepts]
    questions = []

    for i in range(num_questions):
        q_type = question_types[i % len(question_types)]
        target_c = unique_concepts[i % len(unique_concepts)]
        term = target_c['term']
        desc = target_c['desc']
        page = target_c.get('page', 1)

        if q_type == "mcq":
            distractors = [t for t in terms_pool if t.lower() != term.lower()]
            sampled_dist = random.sample(distractors, min(3, len(distractors)))
            while len(sampled_dist) < 3:
                sampled_dist.append(f"Alternative Concept {len(sampled_dist)+1}")

            all_choices = [term] + sampled_dist
            random.shuffle(all_choices)
            letters = ["A", "B", "C", "D"]
            options = [f"{letters[j]}) {all_choices[j]}" for j in range(4)]
            corr_ans = options[all_choices.index(term)]

            desc_clip = desc if len(desc) <= 170 else (desc[:167] + "...")
            if difficulty == "easy":
                q_text = f"Which concept or term from the study material matches: \"{desc_clip}\"?"
            elif difficulty == "hard":
                q_text = f"Based on the technical material (Page {page}), which principle accurately accounts for: \"{desc_clip}\"?"
            else:
                prompt_variations = [
                    f"Which concept from the material is described as: \"{desc_clip}\"?",
                    f"According to Page {page}, which topic directly addresses: \"{desc_clip}\"?",
                ]
                q_text = prompt_variations[i % len(prompt_variations)]

            questions.append({
                "question_type": "mcq",
                "question": q_text,
                "options": options,
                "correct_answer": corr_ans,
                "explanation": f"According to the material (Page {page}), {term}: {desc}"
            })

        elif q_type == "true_false":
            others = [
                c for c in unique_concepts
                if c['term'].lower() != term.lower()
                and c['desc'].strip().lower() != desc.strip().lower()
                and term.lower() not in c['desc'].lower()
            ]
            is_true = (i % 2 == 0) or (len(others) == 0)
            desc_clip = desc if len(desc) <= 170 else (desc[:167] + "...")
            if is_true:
                statement = f"'{term}' is accurately described as: {desc_clip.rstrip('.')}."
                ans = "True"
                expl = f"This statement is True (Page {page}). {term}: {desc[:200]}"
            else:
                other = random.choice(others)
                other_clip = other['desc'] if len(other['desc']) <= 150 else (other['desc'][:147] + "...")
                statement = f"'{term}' is accurately described as: {other_clip.rstrip('.')}."
                ans = "False"
                expl = f"This statement is False. That description applies to '{other['term']}', whereas '{term}' (Page {page}) is: {desc[:170]}"

            questions.append({
                "question_type": "true_false",
                "question": f"True or False: {statement}",
                "options": ["True", "False"],
                "correct_answer": ans,
                "explanation": expl
            })

        else:  # short_answer
            if difficulty == "hard":
                q_text = f"Analyze '{term}' (Page {page}) and explain its role and key technical details in the material."
            else:
                q_text = f"Explain '{term}' and summarize its key points from the study material (Page {page})."

            questions.append({
                "question_type": "short_answer",
                "question": q_text,
                "options": [],
                "correct_answer": desc,
                "explanation": f"Key answer details (Page {page}): {desc}"
            })

    return questions[:num_questions]


def _parse_quiz_response(response: str, expected_count: int) -> List[Dict]:
    """Parse the LLM response into structured quiz questions with robust fallbacks."""
    if not response:
        return []
    
    # 1. Clean markdown code blocks
    cleaned = re.sub(r'```(?:json)?\s*', '', response.strip())
    cleaned = re.sub(r'\s*```', '', cleaned)
    
    # 2. Try direct parse
    try:
        data = json.loads(cleaned)
        if isinstance(data, list):
            valid = _validate_questions(data)
            if valid:
                return valid
    except json.JSONDecodeError:
        pass
    
    # 3. Try finding the outermost [ ... ] array
    first_b = cleaned.find('[')
    last_b = cleaned.rfind(']')
    if first_b != -1 and last_b > first_b:
        array_str = cleaned[first_b:last_b+1]
        try:
            data = json.loads(array_str)
            if isinstance(data, list):
                valid = _validate_questions(data)
                if valid:
                    return valid
        except json.JSONDecodeError:
            # Try cleaning trailing commas
            fixed = re.sub(r',\s*\]', ']', array_str)
            fixed = re.sub(r',\s*\}', '}', fixed)
            try:
                data = json.loads(fixed)
                if isinstance(data, list):
                    valid = _validate_questions(data)
                    if valid:
                        return valid
            except Exception:
                pass
    
    # 4. Fallback: Parse individual { ... } question objects
    objects = []
    # Pattern to match JSON object blocks containing "question"
    matches = re.finditer(r'\{[^{}]*"question"[\s\S]*?\}', response)
    for m in matches:
        chunk = m.group()
        # Clean trailing commas
        chunk = re.sub(r',\s*\}', '}', chunk)
        try:
            obj = json.loads(chunk)
            if isinstance(obj, dict) and "question" in obj:
                objects.append(obj)
        except Exception:
            pass
    
    if objects:
        return _validate_questions(objects)
    
    return []


def _validate_questions(questions: List[Dict]) -> List[Dict]:
    """Validate and clean up parsed questions."""
    valid = []
    for q in questions:
        if not isinstance(q, dict):
            continue
        if "question" not in q:
            continue
        
        validated = {
            "question_type": q.get("question_type", "mcq"),
            "question": q["question"],
            "options": q.get("options", []),
            "correct_answer": q.get("correct_answer", ""),
            "explanation": q.get("explanation", "")
        }
        valid.append(validated)
    
    return valid


def evaluate_answer(question: Dict, user_answer: str) -> Dict:
    """Evaluate a user's answer against the correct answer.
    
    Returns:
        Dict with 'is_correct', 'correct_answer', 'explanation'
    """
    correct = question.get("correct_answer", "")
    q_type = question.get("question_type", "mcq")
    
    if q_type in ("mcq", "true_false"):
        # Exact match (case-insensitive)
        is_correct = user_answer.strip().lower() == correct.strip().lower()
    else:
        # For short answer, do basic keyword matching
        correct_lower = correct.lower()
        answer_lower = user_answer.strip().lower()
        # Check if key terms from correct answer are present
        correct_words = set(correct_lower.split())
        answer_words = set(answer_lower.split())
        # Remove common stop words
        stop_words = {"the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to", "for", "of", "and", "or"}
        correct_key = correct_words - stop_words
        answer_key = answer_words - stop_words
        if correct_key:
            overlap = len(correct_key & answer_key) / len(correct_key)
            is_correct = overlap >= 0.5
        else:
            is_correct = len(answer_lower) > 0
    
    return {
        "is_correct": is_correct,
        "correct_answer": correct,
        "explanation": question.get("explanation", "")
    }

