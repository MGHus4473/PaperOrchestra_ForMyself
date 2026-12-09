# Copyright 2026 Google LLC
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
# Modified by the PaperOrchestra_ForMyself fork: add free OpenAlex / arXiv
# fallbacks when Semantic Scholar returns 429 or misses without an API key.

import warnings
import os
import re
import requests
import time
import xml.etree.ElementTree as ET
from typing import List, Dict, Union, Optional
from thefuzz import fuzz  # type: ignore
import datetime

from dotenv import load_dotenv  # type: ignore

cur_dir = os.path.dirname(os.path.realpath(__file__))
load_dotenv(os.path.join(cur_dir, "../.env"))
S2_API_KEY = os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
print(f"Using S2 API Key: {S2_API_KEY}")


# --- SEMANTIC SCHOLAR UTILS ---

_s2_cooldown_until: float = 0.0


def is_s2_in_cooldown() -> bool:
    """True when S2 recently returned 429 and searches are using OpenAlex/arXiv."""
    return time.time() < _s2_cooldown_until
_OPENALEX_HEADERS = {
    "User-Agent": "PaperOrchestra_ForMyself/0.1 (https://github.com/MGHus4473/PaperOrchestra_ForMyself)"
}


def _reconstruct_abstract(inv_index: Optional[Dict[str, List[int]]]) -> str:
    if not inv_index or not isinstance(inv_index, dict):
        return ""
    pos_words: Dict[int, str] = {}
    for word, positions in inv_index.items():
        for pos in positions:
            pos_words[pos] = word
    return " ".join(pos_words[i] for i in sorted(pos_words))


def _arxiv_title_search(title_query: str, is_date_valid, cutoff_date: Optional[str]) -> Optional[Dict]:
    clean = re.sub(r"[^A-Za-z0-9\s-]", " ", title_query).strip()
    if not clean:
        return None
    try:
        rsp = requests.get(
            "https://export.arxiv.org/api/query",
            params={"search_query": f'ti:"{clean}"', "max_results": 3},
            headers=_OPENALEX_HEADERS,
            timeout=10,
        )
        if rsp.status_code != 200:
            return None
        ns = {"a": "http://www.w3.org/2005/Atom"}
        root = ET.fromstring(rsp.text)
        best, best_ratio = None, 0
        for entry in root.findall("a:entry", ns):
            title = " ".join((entry.findtext("a:title", "", ns) or "").split())
            abstract = " ".join((entry.findtext("a:summary", "", ns) or "").split())
            pub = (entry.findtext("a:published", "", ns) or "")[:10]
            year = int(pub[:4]) if len(pub) >= 4 and pub[:4].isdigit() else None
            if not title or not is_date_valid(pub, year, cutoff_date):
                continue
            ratio = fuzz.ratio(title_query.lower(), title.lower())
            if ratio > best_ratio:
                authors = [
                    {"name": (a.findtext("a:name", "", ns) or "").strip()}
                    for a in entry.findall("a:author", ns)
                    if (a.findtext("a:name", "", ns) or "").strip()
                ]
                best_ratio = ratio
                best = {
                    "title": title,
                    "authors": authors,
                    "venue": "arXiv",
                    "year": year,
                    "abstract": abstract,
                    "citationCount": 0,
                    "journal": {"name": "arXiv"},
                    "publicationDate": pub or None,
                }
        return best if best_ratio > 75 else None
    except Exception:
        return None


def _openalex_title_search(
    title_query: str, year_hint: Optional[int], is_date_valid, cutoff_date: Optional[str]
) -> Optional[Dict]:
    try:
        rsp = requests.get(
            "https://api.openalex.org/works",
            params={"search": title_query, "per-page": 5},
            headers=_OPENALEX_HEADERS,
            timeout=10,
        )
        if rsp.status_code != 200:
            return None
        works = rsp.json().get("results", [])
        if not works:
            return None

        best, best_score = None, 0
        fallback_abstract = ""
        for w in works:
            title = (w.get("title") or "").strip()
            pub_date = w.get("publication_date")
            year = w.get("publication_year")
            if not title or not is_date_valid(pub_date, year, cutoff_date):
                continue
            ratio = fuzz.ratio(title_query.lower(), title.lower())
            if ratio < 72:
                continue
            abstract = _reconstruct_abstract(w.get("abstract_inverted_index"))
            if abstract and not fallback_abstract:
                fallback_abstract = abstract
            score = ratio + (10 if year_hint and year == year_hint else 0) + (8 if abstract else 0)
            if score > best_score:
                loc = w.get("primary_location") or {}
                src = loc.get("source") or {}
                venue = src.get("display_name") or "arXiv"
                biblio = w.get("biblio") or {}
                pages = ""
                if biblio.get("first_page"):
                    pages = (
                        f"{biblio['first_page']}-{biblio['last_page']}"
                        if biblio.get("last_page")
                        else str(biblio["first_page"])
                    )
                authors = [
                    {"name": (a.get("author") or {}).get("display_name", "").strip()}
                    for a in w.get("authorships", [])
                    if (a.get("author") or {}).get("display_name")
                ]
                best_score = score
                best = {
                    "title": title,
                    "authors": authors,
                    "venue": venue,
                    "year": year,
                    "abstract": abstract,
                    "citationCount": w.get("cited_by_count") or 0,
                    "journal": {
                        "name": venue,
                        "volume": biblio.get("volume"),
                        "pages": pages or None,
                    },
                    "publicationDate": pub_date,
                }
        if best and not best["abstract"]:
            best["abstract"] = fallback_abstract
        if best and not best["abstract"]:
            arx = _arxiv_title_search(best["title"], is_date_valid, cutoff_date)
            if arx and arx.get("abstract"):
                best["abstract"] = arx["abstract"]
        return best
    except Exception:
        return None


def s2_title_search(
    title_query: str, year_hint: int = None, cutoff_date: str = None
) -> Optional[Dict]:
    global _s2_cooldown_until
    headers = {"X-API-KEY": S2_API_KEY} if S2_API_KEY else {}

    def is_date_valid(p_date, p_year, cutoff_str):
        if not cutoff_str:
            return True
        try:
            c_year, c_month = map(int, cutoff_str.split("-"))
            cutoff_dt = datetime.datetime(c_year, c_month, 1)
            if p_date:
                try:
                    p_dt = datetime.datetime.strptime(p_date, "%Y-%m-%d")
                    return p_dt < cutoff_dt
                except ValueError:
                    pass
            if p_year:
                if p_year < c_year:
                    return True
                if p_year == c_year and c_month > 1:
                    return True
                return False
            return True
        except Exception:
            return True

    if time.time() >= _s2_cooldown_until:
        try:
            rsp = requests.get(
                "https://api.semanticscholar.org/graph/v1/paper/search",
                headers=headers,
                params={
                    "query": title_query,
                    "limit": 3,
                    "fields": "title,authors,venue,year,abstract,citationCount,journal,publicationDate",
                },
                timeout=8,
            )
            if rsp.status_code == 200:
                results = rsp.json().get("data", [])
                best_match = None
                highest_ratio = 0
                for r in results:
                    if not r.get("title"):
                        continue
                    if not is_date_valid(r.get("publicationDate"), r.get("year"), cutoff_date):
                        continue
                    ratio = fuzz.ratio(title_query.lower(), r["title"].lower())
                    if year_hint and r.get("year") == year_hint:
                        ratio += 10
                    if ratio > highest_ratio:
                        highest_ratio = ratio
                        best_match = r
                if highest_ratio > 70 and best_match and best_match.get("abstract"):
                    return best_match
            elif rsp.status_code == 429:
                # Without an S2 key, avoid hammering 429 on every paper.
                _s2_cooldown_until = time.time() + (5.0 if S2_API_KEY else 60.0)
        except Exception as e:
            print(f"      ⚠️ S2 Error for '{title_query}': {e}")

    # Free key-free fallbacks: OpenAlex, then arXiv.
    oa = _openalex_title_search(title_query, year_hint, is_date_valid, cutoff_date)
    if oa and oa.get("abstract"):
        return oa
    arx = _arxiv_title_search(title_query, is_date_valid, cutoff_date)
    if arx and arx.get("abstract"):
        return arx
    return oa or arx
