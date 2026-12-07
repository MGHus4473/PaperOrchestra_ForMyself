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

"""Vector-figure references extracted from papers in the author's Zotero library.

This COMPLEMENTS the PaperBanana reference pool (it does not replace it). The
plotting agent keeps using PaperBanana examples when they are installed and,
when PO_ZOTERO_FIGURE_POOL is set, additionally receives a few vector figures
from the author's own field, mainly to learn how vector drawings are built
(line weights, shapes, arrows, layout, typography).

Pool layout (same schema as PaperBananaBench/<task>/ref.json):
  <pool>/diagram/ref.json, <pool>/plot/ref.json, <pool>/images/*.png
Images are copyrighted material of the original authors: keep the pool local
and out of git (the default location is ~/.paper-orchestra/zotero_figures).
"""

from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional, Tuple

CAPTION_RE = re.compile(r"^\s*(fig\.?|figure)\s*(\d+)\s*[:.|]?", re.IGNORECASE)
PLOT_WORDS = re.compile(
    r"\b(accuracy|loss|curve|curves|vs\.?|versus|histogram|distribution|plot|"
    r"error|errors|psnr|ssim|rmse|mae|ablation|performance|convergence|"
    r"trade-?off|scatter|bar|runtime|speed|results? (?:on|of)|comparison of)\b",
    re.IGNORECASE,
)


def default_pool_dir(name: str = "default") -> str:
    safe = re.sub(r"[^\w.-]+", "_", name, flags=re.UNICODE).strip("_") or "default"
    return os.path.join(os.path.expanduser("~"), ".paper-orchestra", "zotero_figures", safe)


def _union(rects):
    import pymupdf  # type: ignore

    out = None
    for r in rects:
        out = pymupdf.Rect(r) if out is None else out | r
    return out


def _figure_regions(page) -> List[Tuple[int, str, object, int, float]]:
    """Return (fig_no, caption, rect, n_vector_paths, raster_fraction) per figure."""
    import pymupdf  # type: ignore

    width, height = page.rect.width, page.rect.height
    blocks = [b for b in page.get_text("blocks") if b[6] == 0]
    captions = []
    for b in blocks:
        m = CAPTION_RE.match(b[4])
        if m:
            captions.append((int(m.group(2)), " ".join(b[4].split()), pymupdf.Rect(b[:4])))
    if not captions:
        return []
    drawings = [pymupdf.Rect(d["rect"]) for d in page.get_drawings() if d.get("rect")]
    images = [pymupdf.Rect(i["bbox"]) for i in page.get_image_info()]
    captions.sort(key=lambda c: c[2].y0)
    regions = []
    for idx, (no, text, cap) in enumerate(captions):
        full_width = cap.width > width * 0.55
        x0, x1 = (36, width - 36) if full_width else (
            (36, width / 2 + 6) if cap.x1 <= width / 2 + 20 else (width / 2 - 6, width - 36)
        )
        prev_bottom = 36
        for _, _, other in captions[:idx]:
            if other.x0 < x1 and other.x1 > x0:
                prev_bottom = max(prev_bottom, other.y1)
        area = pymupdf.Rect(x0, prev_bottom, x1, cap.y0 + 2)
        if area.height < 40:
            continue
        vec = [r for r in drawings if r.intersects(area) and r.y1 <= cap.y0 + 4 and r.height < area.height + 5]
        ras = [r for r in images if r.intersects(area) and r.y1 <= cap.y0 + 4]
        if not vec and not ras:
            continue
        rect = _union(vec + ras) & area
        if rect.is_empty or rect.get_area() < width * height * 0.02:
            continue
        # Pull in text labels that belong to the figure (not body paragraphs).
        labels = [
            pymupdf.Rect(b[:4])
            for b in blocks
            if not CAPTION_RE.match(b[4]) and len(b[4].split()) < 12 and pymupdf.Rect(b[:4]).intersects(area)
        ]
        for _ in range(2):
            grown = pymupdf.Rect(rect.x0 - 18, rect.y0 - 18, rect.x1 + 18, rect.y1 + 18)
            near = [r for r in labels if r.intersects(grown)]
            if near:
                rect = (_union([rect] + near)) & area
        rect = pymupdf.Rect(rect.x0 - 4, rect.y0 - 4, rect.x1 + 4, rect.y1 + 4) & page.rect
        raster_area = sum((r & rect).get_area() for r in ras if r.intersects(rect))
        regions.append((no, text, rect, len(vec), min(1.0, raster_area / rect.get_area())))
    return regions


def _context_for(doc, fig_no: int, limit: int = 1500) -> str:
    pat = re.compile(rf"\b(?:Fig\.?|Figure)\s*{fig_no}\b")
    hits: List[str] = []
    for page in doc:
        for b in page.get_text("blocks"):
            if b[6] != 0 or CAPTION_RE.match(b[4]):
                continue
            text = " ".join(b[4].split())
            if pat.search(text) and len(text) > 120:
                hits.append(text)
            if sum(map(len, hits)) > limit:
                break
    return " ".join(hits)[:limit]


def build_pool(
    library,
    collection: Optional[str] = None,
    tag: Optional[str] = None,
    query: Optional[str] = None,
    keys: Optional[List[str]] = None,
    out_dir: Optional[str] = None,
    max_papers: int = 60,
    min_vector_paths: int = 25,
    max_raster_fraction: float = 0.25,
    dpi: int = 200,
) -> Dict[str, int]:
    """Extract vector-dominant figures and write PaperBanana-style ref.json files."""
    import pymupdf  # type: ignore

    out_dir = out_dir or default_pool_dir(collection or tag or query or "library")
    img_dir = os.path.join(out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    pools: Dict[str, List[Dict]] = {"diagram": [], "plot": []}

    items = library.items(collection=collection, tag=tag, query=query, keys=keys)
    for it in items[:max_papers]:
        for pdf in library.pdf_paths(it["key"])[:1]:
            try:
                doc = pymupdf.open(pdf)
            except Exception as e:
                print(f"[zotero-figures] cannot open {pdf}: {e}")
                continue
            with doc:
                seen = set()
                for pno, page in enumerate(doc):
                    for no, caption, rect, n_vec, raster in _figure_regions(page):
                        if no in seen or n_vec < min_vector_paths or raster > max_raster_fraction:
                            continue
                        seen.add(no)
                        fid = f"zot_{it['key']}_fig{no}"
                        png = os.path.join(img_dir, f"{fid}.png")
                        page.get_pixmap(clip=rect, dpi=dpi).save(png)
                        task = "plot" if PLOT_WORDS.search(caption) else "diagram"
                        pools[task].append(
                            {
                                "id": fid,
                                "caption": caption[:600],
                                "visual_intent": caption[:600],
                                "content": _context_for(doc, no) or caption[:600],
                                "path_to_gt_image": os.path.abspath(png),
                                "source": "zotero",
                                "zotero_key": it["key"],
                                "paper_title": it.get("title", ""),
                                "page": pno + 1,
                                "vector_paths": n_vec,
                                "raster_fraction": round(raster, 3),
                            }
                        )
    for task, entries in pools.items():
        os.makedirs(os.path.join(out_dir, task), exist_ok=True)
        with open(os.path.join(out_dir, task, "ref.json"), "w", encoding="utf-8") as fh:
            json.dump(entries, fh, indent=2, ensure_ascii=False)
    with open(os.path.join(out_dir, "README.txt"), "w", encoding="utf-8") as fh:
        fh.write(
            "Figures extracted from the author's Zotero PDFs for local few-shot reference only.\n"
            "They belong to the original authors. Do not commit or redistribute.\n"
        )
    return {k: len(v) for k, v in pools.items()}


def load_pool(task_name: str) -> List[Dict]:
    pool = os.getenv("PO_ZOTERO_FIGURE_POOL", "").strip()
    tasks = {t.strip() for t in os.getenv("PO_ZOTERO_FIGURE_TASKS", "diagram").split(",") if t.strip()}
    if not pool or task_name not in tasks:
        return []
    ref = os.path.join(pool, task_name, "ref.json")
    if not os.path.exists(ref):
        print(f"[zotero-figures] {ref} not found; build it with `paper-orchestra zotero figures`.")
        return []
    with open(ref, "r", encoding="utf-8") as fh:
        entries = json.load(fh)
    return [e for e in entries if os.path.exists(e.get("path_to_gt_image", ""))]
