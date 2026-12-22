"""Shared Document Text Normalization & Knowledge Extraction for Summaries, Notes, Quizzes, Flashcards & RAG."""
import re
from typing import Dict, List
from .embeddings import load_metadata


_BULLET_CHARS = "\uf06e\uf0b7\u2022\u25aa\u25a0\u25cf\u25cb\u27a2\uf0d8\uf0a7"


def load_all_document_chunks(user_id: int, doc_ids: List[int], max_pages: int = 50) -> List[Dict]:
    """Load ordered per-page text quickly by recombining overlapping same-page chunks."""
    page_records: List[Dict] = []
    if not doc_ids:
        return page_records

    for doc_id in doc_ids:
        metadata = load_metadata(user_id, doc_id)
        if not metadata:
            continue

        # Reassemble per-page text cleanly to eliminate 500-char mid-word splits
        by_page: Dict[int, List[str]] = {}
        for c in metadata:
            pno = c.get("page_number", 1)
            txt = (c.get("text", "") or "").strip()
            if not txt:
                continue
            by_page.setdefault(pno, []).append(txt)

        pages_sorted = sorted(by_page.keys())
        if len(pages_sorted) > max_pages:
            step = len(pages_sorted) / max_pages
            keep = sorted({min(len(pages_sorted) - 1, int(i * step)) for i in range(max_pages)} | {len(pages_sorted) - 1})
            pages_sorted = [pages_sorted[idx] for idx in keep]

        for pno in pages_sorted:
            parts = by_page[pno]
            combined = parts[0]
            for extra in parts[1:]:
                # Avoid duplicating 50-char overlap between adjacent chunks
                overlap_matched = False
                for overlap_len in range(min(80, len(combined), len(extra)), 14, -1):
                    if combined.endswith(extra[:overlap_len]):
                        combined = combined + extra[overlap_len:]
                        overlap_matched = True
                        break
                if not overlap_matched:
                    combined = combined + "\n" + extra

            page_records.append({
                "text": combined,
                "page_number": pno,
                "doc_id": doc_id,
                "chunk_index": pno,
            })

    page_records.sort(key=lambda x: (x.get("doc_id", 0), x.get("page_number", 0)))
    return page_records


_UNIT_PREFIX_RE = re.compile(
    r"^(?:Btu/|°[FC]/|1/R\b|W/|kW/|J/|kg/|m/|Thickness\s+in\b|Thermal\s+resistance$)"
)
_EQ_LINE_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_]{0,7})\s*=\s*(.+)$")


def _clean_line(raw: str) -> str:
    txt = raw.strip()
    if not txt:
        return ""
    for ch in _BULLET_CHARS:
        txt = txt.replace(ch, "• ")
    txt = re.sub(r"-{2,}>", "→", txt)
    # Repair legacy Symbol-font sigma ('?') in summation equations like 'RT = ? Ri'
    txt = re.sub(r"=\s*\?\s*(?=[A-Za-z0-9(\[])", "= Σ ", txt)
    # Normalize unit area/volume exponents (ft2 -> ft², m2 -> m², m3 -> m³)
    txt = re.sub(r"\b(ft|cm|mm|in|m)2\b", r"\1²", txt)
    txt = re.sub(r"\b(ft|cm|mm|in|m)3\b", r"\1³", txt)
    # Clean dot-separated engineering units (Btu/h.ft².°F -> Btu/h·ft²·°F)
    txt = re.sub(r"(?<=[A-Za-z²³])\.(?=(?:ft|°[FC]|in\b|h\b))", "·", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def _is_valid_denominator(cand_raw: str) -> bool:
    """Return True if a raw PDF line looks like the denominator below an equation."""
    cand = cand_raw.strip()
    if not cand or len(cand) > 40:
        return False
    if cand[0] in _BULLET_CHARS or cand.startswith(("-", "*")):
        return False
    if any(tok in cand for tok in ("=", ":", "--->", "→")) or cand.endswith("."):
        return False
    if _UNIT_PREFIX_RE.match(cand):
        return False
    leading = len(cand_raw) - len(cand_raw.lstrip(" \t"))
    if leading >= 2:
        return True
    return bool(" " not in cand and len(cand) <= 24 and re.fullmatch(r"[A-Za-z0-9_+\-*()]+", cand))


def _has_outer_parens(s: str) -> bool:
    if not (s.startswith("(") and s.endswith(")")):
        return False
    depth = 0
    for idx, ch in enumerate(s):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0 and idx < len(s) - 1:
                return False
    return depth == 0


def _wrap_math_part(expr: str) -> str:
    s = expr.strip()
    if _has_outer_parens(s):
        return s
    if " " in s or "+" in s or "-" in s:
        return f"({s})"
    return s


def _reconstruct_stacked_formulas(text: str) -> List[str]:
    """Reassemble stacked PDF fractions (e.g. 'C = k' over '    n') before noise stripping."""
    non_empty = [l.rstrip() for l in (text or "").splitlines() if l.strip()]
    rebuilt: List[str] = []
    i = 0
    while i < len(non_empty):
        curr_raw = non_empty[i]
        curr = curr_raw.strip()
        m = _EQ_LINE_RE.match(curr)
        if m:
            lhs = m.group(1)
            rhs = m.group(2).strip()
            valid_num = (
                "/" not in rhs
                and "?" not in rhs
                and len(rhs) <= 45
                and len(rhs.split()) <= 5
                and not rhs.endswith((".", ":", "!", "?"))
            )
            if valid_num and i + 1 < len(non_empty) and _is_valid_denominator(non_empty[i + 1]):
                den = non_empty[i + 1].strip()
                rebuilt.append(_clean_line(f"{lhs} = {_wrap_math_part(rhs)} / {_wrap_math_part(den)}"))
                i += 2
                continue
            if valid_num and i + 2 < len(non_empty):
                mid = non_empty[i + 1].strip()
                den_raw = non_empty[i + 2]
                leading_den = len(den_raw) - len(den_raw.lstrip(" \t"))
                if (
                    mid
                    and len(mid) <= 35
                    and mid[0] not in _BULLET_CHARS
                    and not _EQ_LINE_RE.match(mid)
                    and not _UNIT_PREFIX_RE.match(mid)
                    and not mid.endswith((".", ":"))
                    and leading_den >= 2
                    and _is_valid_denominator(den_raw)
                ):
                    den = den_raw.strip()
                    rebuilt.append(_clean_line(f"{lhs} = {_wrap_math_part(rhs)} / {_wrap_math_part(den)}"))
                    rebuilt.append(_clean_line(mid))
                    i += 3
                    continue
        cleaned = _clean_line(curr_raw)
        if cleaned:
            rebuilt.append(cleaned)
        i += 1
    return rebuilt


def _is_formula_or_unit_line(line: str) -> bool:
    s = line.lstrip("•-* ").strip()
    if _EQ_LINE_RE.match(s) or _UNIT_PREFIX_RE.match(s):
        return True
    if " = " in s and ("/" in s or "Σ" in s or "(" in s):
        return True
    return False


def _normalize_topic_title(raw: str) -> str:
    title = raw.strip().lstrip("#•*- ").strip()
    title = re.sub(r"^\d+[\.\)]\s*", "", title).strip()
    title = re.sub(r"\s*[-–—]\s*continu(?:e|ed)\s*$", "", title, flags=re.IGNORECASE).strip()
    title = re.sub(r"\s+", " ", title)
    return title


def _is_noise_fragment(line: str) -> bool:
    if not line:
        return True
    s = line.strip("•-* \t")
    if len(s) <= 2:
        return True
    if re.fullmatch(r"[A-Za-z]\d?", s) or re.fullmatch(r"[\d\.\-\/\(\)]+", s):
        return True
    if s.lower() in {"see figure", "diagram", "example", "continued", "continue"}:
        return True
    return False


def _clean_chunk_to_lines(text: str) -> List[str]:
    """Normalize slide/PDF broken lines into complete sentences and bullet items."""
    raw_lines = _reconstruct_stacked_formulas(text)
    raw_lines = [l for l in raw_lines if l and (not _is_noise_fragment(l) or re.fullmatch(r"\d+\.", l))]

    # Merge standalone list numbers ("2.", "3.") with following line
    merged_nums: List[str] = []
    i = 0
    while i < len(raw_lines):
        curr = raw_lines[i]
        if re.fullmatch(r"\d+[\.\)]", curr) and i + 1 < len(raw_lines):
            nxt = raw_lines[i + 1].lstrip("• ").strip()
            merged_nums.append(f"• {nxt}")
            i += 2
        elif re.match(r"^\d+[\.\)]\s+", curr) and len(merged_nums) > 0:
            merged_nums.append("• " + re.sub(r"^\d+[\.\)]\s+", "", curr))
            i += 1
        else:
            merged_nums.append(curr)
            i += 1

    # Merge two-line wrapped slide titles (e.g. "Factors affecting thermal\nperformance")
    if len(merged_nums) >= 2:
        t0 = merged_nums[0].strip()
        t1 = merged_nums[1].strip()
        if (
            not t0.startswith("•") and not t1.startswith("•")
            and len(t0) <= 40 and len(t1) <= 32
            and not t0.endswith((".", ":", "!"))
            and (t0.lower().endswith(("of", "on", "thermal", "in", "for", "and", "to")) or t1[0].islower())
        ):
            merged_nums = [f"{t0} {t1}"] + merged_nums[2:]

    # Join soft-wrapped line breaks inside sentences/bullets
    joined: List[str] = []
    for line in merged_nums:
        if _is_noise_fragment(line):
            continue
        is_new_bullet = line.startswith("•")
        if not joined:
            joined.append(line)
            continue

        prev = joined[-1].rstrip()
        if prev == "Thermal resistance" and line.startswith("°"):
            joined[-1] = prev + ": " + line
            continue

        is_prev_heading = (len(joined) == 1 and len(prev) <= 60 and not prev.startswith("•") and not prev.endswith("."))
        is_formula_pair = _is_formula_or_unit_line(prev) or _is_formula_or_unit_line(line)
        should_join = (
            not is_new_bullet
            and not is_prev_heading
            and not is_formula_pair
            and not prev.endswith((".", "!", "?", ":"))
            and (
                line[0].islower()
                or line[0] == "("
                or prev.endswith((",", "or", "and", "of", "to", "in", "by", "the", "a", "for", "-"))
                or (len(prev) < 60 and ":" not in line and not line.istitle())
            )
        )
        if should_join:
            joined[-1] = prev + " " + line.lstrip("• ").strip()
        else:
            joined.append(line)

    return [line.strip() for line in joined if not _is_noise_fragment(line.strip())]


def extract_document_knowledge(chunks: List[Dict], raw_text: str = "") -> Dict:
    """Extract cleaned sections, real topics, concepts/definitions, facts, and diagram-only topics."""
    if not chunks and raw_text:
        chunks = [{"text": raw_text, "page_number": 1, "doc_id": 0, "chunk_index": 0}]

    sections_map: Dict[str, Dict] = {}
    section_order: List[str] = []
    visual_only_topics: List[str] = []
    all_clean_lines: List[Dict] = []

    for c in chunks:
        page = c.get("page_number", 1)
        lines = _clean_chunk_to_lines(c.get("text", c.get("content", "")))
        if not lines:
            continue

        first = lines[0]
        if first.startswith(("# ", "## ", "### ")) or (
            len(lines) > 1 and len(first) <= 68 and not first.startswith("•") and not first.endswith(".")
        ) or (len(lines) == 1 and len(first) <= 55):
            topic = _normalize_topic_title(first)
            body_lines = lines[1:]
        else:
            topic = _normalize_topic_title(f"Section (Page {page})")
            body_lines = lines

        if not topic or len(topic) < 3:
            topic = f"Section (Page {page})"

        if not body_lines:
            if topic not in visual_only_topics and topic.lower() not in sections_map:
                visual_only_topics.append(topic)
            continue

        key = topic.lower()
        if key not in sections_map:
            sections_map[key] = {"topic": topic, "page": page, "lines": []}
            section_order.append(key)

        sec = sections_map[key]
        for bl in body_lines:
            bl_clean = bl.lstrip("• ").strip()
            if bl_clean and bl_clean not in sec["lines"]:
                sec["lines"].append(bl_clean)
                all_clean_lines.append({"text": bl_clean, "topic": topic, "page": page})

    sections = [sections_map[k] for k in section_order]
    topics = [s["topic"] for s in sections]

    concepts: List[Dict] = []
    seen_terms = set()

    def _add_concept(term: str, desc: str, topic: str, page: int):
        t = re.sub(r"^[•*\-#\d\.\)\s]+", "", term).strip(" .,:;-")
        d = re.sub(r"\s+", " ", desc).strip()
        if len(t) < 3 or len(t) > 65 or len(d) < 18:
            return
        if any(bad in t.lower() for bad in ["http", "page ", "table 3.", "see map"]):
            return
        tk = t.lower()
        if tk not in seen_terms:
            seen_terms.add(tk)
            concepts.append({"term": t, "desc": d, "topic": topic, "page": page})

    for sec in sections:
        topic = sec["topic"]
        page = sec["page"]
        sec_lines = sec["lines"]

        merged_sec_lines: List[str] = []
        i = 0
        while i < len(sec_lines):
            curr = sec_lines[i]
            if curr.endswith(":") and i + 1 < len(sec_lines):
                items = []
                j = i + 1
                while j < len(sec_lines) and not sec_lines[j].endswith(":") and ":" not in sec_lines[j][:40]:
                    items.append(sec_lines[j].rstrip("."))
                    j += 1
                    if len(items) >= 5:
                        break
                if items:
                    merged_sec_lines.append(f"{curr} {'; '.join(items)}.")
                    i = j
                    continue
            merged_sec_lines.append(curr)
            i += 1
        sec["lines"] = merged_sec_lines

        concepts_in_section = 0
        for line in merged_sec_lines:
            # A. "Term : Description" or "Term - Description"
            m_colon = re.match(r"^([A-Za-z0-9\s\(\)\-\/]{3,45}?)\s*:\s+(.{18,})$", line)
            if m_colon:
                term_raw = m_colon.group(1).strip()
                if term_raw.lower() == "objective":
                    term_raw = f"{topic} Objective"
                _add_concept(term_raw, m_colon.group(2), topic, page)
                concepts_in_section += 1
                continue

            m_dash = re.match(r"^([A-Za-z0-9\s\(\)\/]{3,40}?)\s+-\s+(.{18,})$", line)
            if m_dash and not m_dash.group(1).lower().startswith(("note", "where ")):
                _add_concept(m_dash.group(1), m_dash.group(2), topic, page)
                concepts_in_section += 1
                continue

            # B. "... is called <Term>"
            m_called = re.search(
                r"(.{20,}?)\s+(?:this (?:time delay|characteristic) )?is called\s+([A-Za-z0-9\s\-]{3,40})",
                line,
                re.IGNORECASE,
            )
            if m_called:
                _add_concept(m_called.group(2).title(), line, topic, page)
                concepts_in_section += 1
                continue

            # C. "<Term> occurs when ..." / "<Term>, X, is ..."
            m_occurs = re.match(
                r"^(?:A|An|The)?\s*([A-Za-z0-9\s\-]{3,40}?)\s+(?:occurs when|is defined as|refers to)\s+(.{18,})$",
                line,
                re.IGNORECASE,
            )
            if m_occurs:
                _add_concept(m_occurs.group(1).title(), line, topic, page)
                concepts_in_section += 1
                continue

            m_is = re.match(r"^([A-Za-z0-9\s\(\)\-]{4,45}?),\s*[A-Za-z]{1,4}\s*,\s*is\s+(.{18,})$", line, re.IGNORECASE)
            if m_is:
                _add_concept(m_is.group(1).title(), line, topic, page)
                concepts_in_section += 1
                continue

        # D. Section-level composite concept ONLY when the section has no named sub-concepts already
        #    or has additional substantial points beyond extracted definitions
        if concepts_in_section == 0:
            substantive = [l for l in merged_sec_lines if len(l) > 16]
            if substantive:
                combined_sec = "; ".join(l.rstrip(".") for l in substantive[:4])
                if len(combined_sec) >= 24:
                    _add_concept(topic, combined_sec + ".", topic, page)

    full_clean_text = "\n\n".join(
        f"## {s['topic']}\n" + "\n".join(f"• {l}" for l in s["lines"]) for s in sections
    )

    if len(concepts) < 15:
        for item in all_clean_lines:
            txt = item["text"]
            if len(txt) < 28:
                continue
            words = [w for w in txt.split() if len(w) > 2]
            short_title = " ".join(words[:3]).strip(".,:;()[]")
            _add_concept(short_title or item["topic"], txt, item["topic"], item["page"])
            if len(concepts) >= 25:
                break

    return {
        "sections": sections,
        "topics": topics if topics else ["Core Principles"],
        "visual_topics": visual_only_topics,
        "concepts": concepts,
        "full_text": full_clean_text or raw_text,
    }
