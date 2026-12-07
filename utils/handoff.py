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

"""Hand a PaperOrchestra draft over to sentence-level revision workflows.

`paper-orchestra handoff <write-output-dir> --out <paper-dir>`:
  * copies the final LaTeX project (styles, bib, figures),
  * splits the body into sections/NN_<name>.tex with ONE SENTENCE PER LINE,
    leaving equations, figures, tables, algorithms and comments untouched,
  * rewrites main.tex to \\input the section files,
  * writes handoff.json pointing at the fact sources (experimental log, citation
    map, bib), the outline, the latest reviewer weaknesses and the style file.
"""

from __future__ import annotations

import glob
import json
import os
import re
import shutil
from typing import Dict, List, Optional, Tuple

PROTECTED_ENVS = (
    "equation", "equation*", "align", "align*", "gather", "gather*", "multline",
    "multline*", "eqnarray", "eqnarray*", "displaymath", "figure", "figure*",
    "table", "table*", "tabular", "tabular*", "tabularx", "algorithm",
    "algorithm*", "algorithmic", "verbatim", "lstlisting", "minted",
    "tikzpicture", "thebibliography", "wrapfigure", "subfigure", "comment",
)
ABBREVIATIONS = (
    "e.g.", "i.e.", "et al.", "etc.", "vs.", "cf.", "Fig.", "Figs.", "Eq.",
    "Eqs.", "Sec.", "Secs.", "Tab.", "Tabs.", "No.", "Dr.", "resp.", "approx.",
    "Ref.", "Refs.", "Alg.", "Def.", "Thm.", "Prop.", "Lem.", "Appx.", "App.",
)
STRUCTURAL = re.compile(
    r"^\s*(?:%|\\(?:section|subsection|subsubsection|paragraph|label|begin|end|"
    r"centering|includegraphics|caption|maketitle|bibliography|bibliographystyle|"
    r"input|include|appendix|clearpage|newpage|vspace|hspace|noindent|item\b))"
)


# ---------------------------------------------------------------------------
# sentence splitting
# ---------------------------------------------------------------------------


def split_sentences(text: str) -> List[str]:
    """Split a LaTeX paragraph into sentences without breaking math or braces."""
    sentences, buf = [], []
    depth, math, i, n = 0, None, 0, len(text)
    while i < n:
        ch = text[i]
        buf.append(ch)
        if ch == "\\" and i + 1 < n:
            nxt = text[i + 1]
            buf.append(nxt)
            if nxt == "(" and math is None:
                math = ")"
            elif nxt == ")" and math == ")":
                math = None
            elif nxt == "[" and math is None:
                math = "]"
            elif nxt == "]" and math == "]":
                math = None
            i += 2
            continue
        if ch == "$":
            if math is None:
                math = "$"
            elif math == "$":
                math = None
        elif ch == "{" and math is None:
            depth += 1
        elif ch == "}" and math is None:
            depth = max(0, depth - 1)
        elif ch in ".?!" and depth == 0 and math is None:
            j = i + 1
            while j < n and text[j] in "'\")}":
                buf.append(text[j])
                j += 1
            k = j
            while k < n and text[k] in " \t":
                k += 1
            current = "".join(buf)
            starts_new = k < n and k > j and (text[k].isupper() or text[k] in "\\$")
            is_abbrev = any(current.endswith(a) for a in ABBREVIATIONS) or re.search(
                r"(?:^|\s)[A-Z]\.$", current
            )
            if starts_new and not (is_abbrev and ch == "." and not current.endswith("etc.")):
                sentences.append(current.strip())
                buf = []
                i = k
                continue
            i = j
            continue
        i += 1
    tail = "".join(buf).strip()
    if tail:
        sentences.append(tail)
    return [s for s in sentences if s]


def to_sentence_lines(body: str) -> Tuple[str, int]:
    """Rewrite prose paragraphs to one sentence per line; return (text, n_sentences)."""
    out: List[str] = []
    para: List[str] = []
    env_stack: List[str] = []
    display_end: Optional[str] = None
    count = 0

    def flush():
        nonlocal count
        if not para:
            return
        joined = " ".join(p.strip() for p in para)
        prefix = ""
        m = re.match(r"^(\\item(?:\[[^\]]*\])?\s+)", joined)
        if m:
            prefix, joined = m.group(1), joined[m.end():]
        sents = split_sentences(joined)
        count += len(sents)
        if sents:
            out.append(prefix + sents[0])
            out.extend(sents[1:])
        para.clear()

    for line in body.splitlines():
        stripped = line.strip()
        if display_end:
            out.append(line)
            if display_end in stripped:
                display_end = None
            continue
        if stripped.startswith("\\[") or stripped.startswith("$$"):
            flush()
            out.append(line)
            closer = "\\]" if stripped.startswith("\\[") else "$$"
            if closer not in stripped[2:]:
                display_end = closer
            continue
        for env in re.findall(r"\\begin\{([^}]+)\}", line):
            if env in PROTECTED_ENVS:
                flush()
                env_stack.append(env)
        if env_stack:
            out.append(line)
            for env in re.findall(r"\\end\{([^}]+)\}", line):
                if env_stack and env == env_stack[-1]:
                    env_stack.pop()
            continue
        if not stripped:
            flush()
            out.append("")
        elif stripped.startswith("\\item"):
            flush()
            para.append(stripped)
        elif STRUCTURAL.match(stripped):
            flush()
            out.append(line)
        else:
            para.append(line)
    flush()
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip() + "\n", count


# ---------------------------------------------------------------------------
# project split
# ---------------------------------------------------------------------------


def _slug(title: str) -> str:
    title = re.sub(r"\\[a-zA-Z]+\*?(\{[^}]*\})?", "", title)
    return re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:40] or "section"


def split_project(main_tex: str) -> Tuple[str, List[Tuple[str, str]]]:
    """Return (new_main_tex, [(file_name, content)])."""
    m_begin = re.search(r"\\begin\{document\}", main_tex)
    m_end = re.search(r"\\end\{document\}", main_tex)
    if not m_begin or not m_end:
        raise ValueError("main tex has no document environment")
    pre, body, post = main_tex[: m_begin.end()], main_tex[m_begin.end(): m_end.start()], main_tex[m_end.start():]

    files: List[Tuple[str, str]] = []
    abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", body, re.S)
    if abstract:
        files.append(("00_abstract.tex", abstract.group(1).strip() + "\n"))
        body = body[: abstract.start(1)] + "\n\\input{sections/00_abstract}\n" + body[abstract.end(1):]

    tail_re = re.compile(r"(\\bibliographystyle|\\bibliography\{|\\begin\{thebibliography\}|\\appendix|\\clearpage\s*\\appendix)")
    parts = re.split(r"(?=^\\section\*?\{)", body, flags=re.M)
    head, sections = parts[0], parts[1:]
    new_body = [head.rstrip() + "\n"]
    for idx, sec in enumerate(sections, start=1):
        tail = ""
        tm = tail_re.search(sec)
        if tm:
            sec, tail = sec[: tm.start()], sec[tm.start():]
        title = re.match(r"\\section\*?\{(.*?)\}", sec)
        name = f"{idx:02d}_{_slug(title.group(1) if title else 'section')}.tex"
        files.append((name, sec.strip() + "\n"))
        new_body.append(f"\\input{{sections/{name[:-4]}}}\n")
        if tail:
            new_body.append("\n" + tail.strip() + "\n")
    return pre + "\n" + "".join(new_body) + "\n" + post, files


def _latest(pattern: str) -> Optional[str]:
    hits = glob.glob(pattern)
    if not hits:
        return None

    def ver(p):
        m = re.search(r"v(\d+)", os.path.basename(p))
        return int(m.group(1)) if m else -1

    return max(hits, key=ver)


def handoff(po_dir: str, out_dir: str, compile_check: bool = True) -> Dict:
    po_dir, out_dir = os.path.abspath(po_dir), os.path.abspath(out_dir)
    work = os.path.join(po_dir, "content_refinement_workdir")
    tex = os.path.join(work, "final_refined_paper.tex")
    if not os.path.exists(tex):
        tex = os.path.join(po_dir, "latex_writeup", "raw_draft_paper.tex")
        work = os.path.join(po_dir, "latex_writeup")
    if not os.path.exists(tex):
        raise FileNotFoundError(f"No final_refined_paper.tex or raw_draft_paper.tex under {po_dir}")
    if os.path.exists(out_dir) and os.listdir(out_dir):
        raise FileExistsError(f"{out_dir} is not empty; choose a new --out directory.")

    skip = re.compile(r"^(initial_draft|refined_paper_v\d+|format_candidate_v\d+|formatted_candidate_v\d+)\.|\.(aux|log|out|blg|bbl|toc|synctex\.gz)$")
    shutil.copytree(
        work,
        out_dir,
        ignore=lambda d, names: [x for x in names if skip.search(x) or x in ("pdf_screenshots", "peer_reviews")],
    )
    with open(tex, "r", encoding="utf-8") as fh:
        source = fh.read()
    new_main, files = split_project(source)
    os.makedirs(os.path.join(out_dir, "sections"), exist_ok=True)
    section_info = []
    for name, content in files:
        text, n = to_sentence_lines(content)
        with open(os.path.join(out_dir, "sections", name), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        section_info.append({"file": f"sections/{name}", "sentences": n})
    with open(os.path.join(out_dir, "main.tex"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(new_main)
    for leftover in ("final_refined_paper.tex", "raw_draft_paper.tex", "final_refined_paper.pdf"):
        p = os.path.join(out_dir, leftover)
        if os.path.exists(p):
            os.remove(p)

    review = _latest(os.path.join(po_dir, "content_refinement_workdir", "peer_reviews", "review_v*.json"))
    weaknesses, scores = [], {}
    if review:
        with open(review, "r", encoding="utf-8") as fh:
            rv = json.load(fh)
        weaknesses = rv.get("Weaknesses", [])
        scores = {k: rv.get(k) for k in ("Soundness", "Presentation", "Contribution", "Clarity", "Overall") if k in rv}

    def opt(*parts):
        p = os.path.join(po_dir, *parts)
        return p if os.path.exists(p) else None

    info = {
        "source_write_dir": po_dir,
        "main_tex": os.path.join(out_dir, "main.tex"),
        "sections": section_info,
        "fact_sources": {
            "experimental_log": opt("raw_materials", "experimental_log.md"),
            "idea": opt("raw_materials", "idea_sparse.md") or opt("raw_materials", "idea_dense.md"),
            "citation_map": opt("literature_agent_output", "citation_map.json"),
            "bib": os.path.join(out_dir, "references.bib") if os.path.exists(os.path.join(out_dir, "references.bib")) else None,
        },
        "outline": opt("outline.json"),
        "style_reference": opt("style_reference.md"),
        "latest_review": {"path": review, "scores": scores, "weaknesses": weaknesses},
        "refinement_worklog": opt("content_refinement_workdir", "content_refinement_worklog.json"),
        "compile_ok": None,
    }
    if compile_check:
        from utils.pdf_utils import compile_latex

        compile_latex(out_dir, os.path.join(out_dir, "main.pdf"), "main")
        info["compile_ok"] = os.path.exists(os.path.join(out_dir, "main.pdf"))
    with open(os.path.join(out_dir, "handoff.json"), "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2, ensure_ascii=False)
    return info
