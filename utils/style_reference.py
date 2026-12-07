# Copyright 2026 MGHus4473
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# NOTICE: This file is an addition of the PaperOrchestra_ForMyself fork.

"""Writing-style references taken from papers in the author's Zotero library.

The references calibrate VOICE only (sentence rhythm, paragraph structure, how
motivation/contributions/results are framed, domain register). They are not a
citation source and never a source of facts.

Usage inside the pipeline: the CLI writes style_reference.md and exports
PO_STYLE_REFERENCE_FILE; writer/refinement agents append
get_style_reference_block() to their system prompts. When the variable is not
set, the block is empty and upstream behaviour is unchanged.
"""

from __future__ import annotations

import os
import re
from typing import Dict, Iterable, List, Optional

SECTION_PATTERNS = {
    "abstract": r"abstract",
    "introduction": r"introduction",
    "related_work": r"related\s+work|background|prior\s+work|literature\s+review",
    "method": r"method(?:ology|s)?|approach|proposed\s+method|our\s+method|framework|problem\s+formulation",
    "experiments": r"experiments?|experimental\s+(?:results|setup|evaluation)|evaluation|results",
    "conclusion": r"conclusions?|discussion|concluding\s+remarks",
}
DEFAULT_SECTIONS = ("abstract", "introduction", "method", "experiments", "conclusion")

STYLE_BLOCK_HEADER = """

=== WRITING-STYLE REFERENCE (from the author's own Zotero library) ===
The excerpts below come from published papers that the author treats as models of good writing in this field.
Use them ONLY to calibrate style: sentence length and rhythm, paragraph structure, how motivation, contributions and results are framed, transitions, level of hedging, and domain register.
Strict rules:
- Do NOT copy or closely paraphrase any sentence, and do not reuse distinctive phrases.
- Do NOT take claims, numbers, method details, datasets, or definitions from these excerpts. Facts come only from idea.md, experimental_log.md, the outline, and the citation library.
- Do NOT cite these papers unless the same paper already appears in the provided citation library / citation map.
- If an excerpt conflicts with the conference guidelines or the task instructions, follow the guidelines and instructions.
"""


def get_style_reference_block() -> str:
    """Return the style block for system prompts ('' when not configured)."""
    path = os.getenv("PO_STYLE_REFERENCE_FILE", "").strip()
    if not path or not os.path.exists(path):
        return ""
    with open(path, "r", encoding="utf-8") as fh:
        body = fh.read().strip()
    if not body:
        return ""
    return STYLE_BLOCK_HEADER + "\n" + body + "\n=== END OF WRITING-STYLE REFERENCE ===\n"


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------


def _page_blocks_in_reading_order(page) -> List[str]:
    """Text blocks ordered for one- or two-column layouts."""
    width = page.rect.width
    mid = width / 2
    blocks = [b for b in page.get_text("blocks", sort=False) if b[6] == 0 and b[4].strip()]
    left, right, full = [], [], []
    for b in blocks:
        x0, y0, x1 = b[0], b[1], b[2]
        if x1 - x0 > width * 0.6:
            full.append(b)
        elif x1 <= mid + 15:
            left.append(b)
        elif x0 >= mid - 15:
            right.append(b)
        else:
            full.append(b)
    if not left or not right:  # single column page
        return [b[4] for b in sorted(blocks, key=lambda b: (b[1], b[0]))]
    col_top = min(b[1] for b in left + right)
    top = sorted([b for b in full if b[1] < col_top], key=lambda b: b[1])
    rest = sorted([b for b in full if b[1] >= col_top], key=lambda b: b[1])
    ordered = top + sorted(left, key=lambda b: b[1]) + sorted(right, key=lambda b: b[1]) + rest
    return [b[4] for b in ordered]


_NOISE = re.compile(r"(?i)^\s*(?:fig\.?|figure|table)\s*\d+")


def _pdf_lines(pdf_path: str, max_pages: int = 14) -> List[str]:
    import unicodedata

    import pymupdf  # type: ignore

    lines: List[str] = []
    with pymupdf.open(pdf_path) as doc:
        for i, page in enumerate(doc):
            if i >= max_pages:
                break
            for block in _page_blocks_in_reading_order(page):
                block = unicodedata.normalize("NFKC", block)
                block = re.sub(r"arXiv:\d{4}\.\d{4,5}(?:v\d+)?(?:\s*\[[^\]]*\])?(?:\s*\d{1,2}\s*\w{3}\s*\d{4})?", "", block)
                if _NOISE.match(block):
                    continue  # figure / table captions
                first = block.strip().splitlines()[0] if block.strip() else ""
                joined = " ".join(block.split())
                if len(joined) <= 70 and _heading_kind(joined):
                    lines.append(joined)  # heading split over lines, e.g. "1" / "Introduction"
                    continue
                if not _heading_kind(first) and not _is_prose(block):
                    continue  # tables, equations, axis labels
                lines.extend(block.splitlines())
    return lines


def _is_prose(block: str) -> bool:
    words = block.split()
    if len(words) < 8:
        return False
    chars = [c for c in block if not c.isspace()]
    alpha = sum(c.isalpha() for c in chars) / (len(chars) or 1)
    return alpha >= 0.72


_NUMBERED = re.compile(r"^(?:\d+\.?|[IVXLC]+\.)\s+[A-Z][A-Za-z0-9 ,:&()\-]{2,60}$")


def _heading_kind(line: str) -> Optional[str]:
    text = line.strip()
    if not text or len(text) > 70:
        return None
    numbered = bool(_NUMBERED.match(text))
    text = re.sub(r"^(?:\d+(?:\.\d+)*\.?|[IVXLC]+\.)\s*", "", text)
    for kind, pat in SECTION_PATTERNS.items():
        if re.fullmatch(rf"(?i)(?:{pat})\s*[:.]?", text):
            return kind
        if kind == "abstract" and re.match(r"(?i)^abstract\b", text):
            return kind
    return "other" if numbered else None


def _clean(text: str) -> str:
    text = re.sub(r"-\n(?=[a-z])", "", text)
    text = re.sub(r"\s*\n\s*", " ", text)
    text = re.sub(r"\[\d+(?:[,\u2013-]\s*\d+)*\]", "[CITE]", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def _trim(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = text[:limit]
    end = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
    return cut[: end + 1] if end > limit * 0.5 else cut + " ..."


def extract_sections(pdf_path: str, max_chars: int = 1800) -> Dict[str, str]:
    """Return {section_kind: opening excerpt} for the canonical sections found."""
    lines = _pdf_lines(pdf_path)
    marks = [(i, k) for i, line in enumerate(lines) if (k := _heading_kind(line))]
    sections: Dict[str, str] = {}
    seen_intro = False
    for n, (idx, kind) in enumerate(marks):
        if kind == "introduction":
            seen_intro = True
        if kind == "other":
            # Papers often title the method section after the method itself;
            # use the first unnamed numbered section after the introduction.
            if not seen_intro or "method" in sections:
                continue
            kind = "method"
        if kind in sections:
            continue
        nxt = marks[n + 1][0] if n + 1 < len(marks) else min(len(lines), idx + 120)
        first = lines[idx]
        head_rest = re.sub(r"(?i)^\s*abstract\s*[:.\u2014-]*", "", first) if kind == "abstract" else ""
        body = _clean("\n".join([head_rest] + lines[idx + 1 : nxt]))
        if len(body) > 200:
            sections[kind] = _trim(body, max_chars)
    return sections


def _tokens(text: str) -> set:
    return {w for w in re.findall(r"[a-z][a-z0-9-]{2,}", (text or "").lower())}


def rank_by_relevance(items: List[Dict], idea_text: str) -> List[Dict]:
    idea = _tokens(idea_text)
    if not idea:
        return items

    def score(it: Dict) -> float:
        toks = _tokens(it.get("title", "") + " " + it.get("abstract", ""))
        return len(toks & idea) / (len(toks | idea) or 1)

    return sorted(items, key=score, reverse=True)


def build_style_reference(
    library,
    collection: Optional[str] = None,
    tag: Optional[str] = None,
    query: Optional[str] = None,
    keys: Optional[List[str]] = None,
    max_papers: int = 3,
    sections: Iterable[str] = DEFAULT_SECTIONS,
    max_chars_per_section: int = 1800,
    idea_text: str = "",
) -> str:
    """Build the markdown body of the style reference from Zotero papers."""
    items = library.items(collection=collection, tag=tag, query=query, keys=keys)
    if not items:
        raise ValueError("No Zotero items matched the style-reference selection.")
    items = rank_by_relevance(items, idea_text)
    wanted = list(sections)
    chunks: List[str] = []
    used = 0
    for it in items:
        if used >= max_papers:
            break
        pdfs = library.pdf_paths(it["key"])
        if not pdfs:
            continue
        try:
            found = extract_sections(pdfs[0], max_chars=max_chars_per_section)
        except Exception as e:
            print(f"[style-ref] skip {it['title'][:60]}: {e}")
            continue
        picked = [(k, found[k]) for k in wanted if k in found]
        if len(picked) < 2:
            continue
        used += 1
        venue = it.get("venue", "")
        if it.get("year") and it["year"] not in venue:
            venue = f"{venue} {it['year']}".strip()
        chunks.append(f"## Reference paper {used}: {it['title']}" + (f" ({venue})" if venue else ""))
        for kind, text in picked:
            chunks.append(f"### {kind.replace('_', ' ').title()} (opening excerpt)\n{text}")
    if not chunks:
        raise ValueError("Matched Zotero items had no readable PDF sections.")
    return "\n\n".join(chunks) + "\n"
