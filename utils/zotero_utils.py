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

"""Read-only access to a local Zotero library.

Two access paths, tried in order:
  1. Zotero's local API (Zotero 7+, Settings > Advanced > "Allow other
     applications on this computer to communicate with Zotero"):
     http://127.0.0.1:23119/api/users/0/...
  2. A temporary COPY of zotero.sqlite (works when Zotero is closed). The live
     database is never opened or written.

Nothing here writes to Zotero.
"""

from __future__ import annotations

import os
import re
import shutil
import sqlite3
import tempfile
from typing import Dict, List, Optional
from urllib.parse import unquote, urlparse

import requests

LOCAL_API = os.getenv("PO_ZOTERO_LOCAL_API", "http://127.0.0.1:23119/api/users/0")


def find_data_dir() -> str:
    env = os.getenv("PO_ZOTERO_DATA_DIR")
    if env and os.path.isdir(env):
        return env
    profiles_root = os.path.join(os.getenv("APPDATA", ""), "Zotero", "Zotero", "Profiles")
    if not os.path.isdir(profiles_root):
        profiles_root = os.path.expanduser("~/.zotero/zotero")
    if os.path.isdir(profiles_root):
        for prof in os.listdir(profiles_root):
            prefs = os.path.join(profiles_root, prof, "prefs.js")
            if os.path.exists(prefs):
                with open(prefs, "r", encoding="utf-8", errors="ignore") as fh:
                    m = re.search(r'user_pref\("extensions\.zotero\.dataDir",\s*"(.+?)"\);', fh.read())
                if m:
                    path = m.group(1).encode().decode("unicode_escape")
                    if os.path.isdir(path):
                        return path
    return os.path.expanduser("~/Zotero")


class ZoteroLibrary:
    """Minimal, read-only view of a Zotero library."""

    def __init__(self, data_dir: Optional[str] = None, prefer_api: bool = True):
        self.data_dir = data_dir or find_data_dir()
        self.session = requests.Session()
        self.session.trust_env = False  # never send localhost traffic through a proxy
        self.mode = "api" if prefer_api and self._api_available() else "sqlite"
        self._sqlite_copy: Optional[str] = None
        self._collections: Optional[List[Dict]] = None

    # ------------------------------------------------------------------ api
    def _api_available(self) -> bool:
        try:
            r = self.session.get(f"{LOCAL_API}/collections", params={"limit": 1}, timeout=3)
            return r.status_code == 200
        except Exception:
            return False

    def _api_get_all(self, path: str, params: Optional[Dict] = None) -> List[Dict]:
        params = dict(params or {})
        params.setdefault("limit", 100)
        start, out = 0, []
        while True:
            params["start"] = start
            r = self.session.get(f"{LOCAL_API}{path}", params=params, timeout=30)
            r.raise_for_status()
            batch = r.json()
            out.extend(batch)
            total = int(r.headers.get("Total-Results", len(out)))
            start += len(batch)
            if not batch or start >= total:
                return out

    # --------------------------------------------------------------- sqlite
    def _db(self) -> sqlite3.Connection:
        if self._sqlite_copy is None:
            src = os.path.join(self.data_dir, "zotero.sqlite")
            if not os.path.exists(src):
                raise FileNotFoundError(f"zotero.sqlite not found in {self.data_dir}")
            tmp = tempfile.mkdtemp(prefix="po_zotero_")
            dst = os.path.join(tmp, "zotero.sqlite")
            shutil.copy2(src, dst)
            for suffix in ("-wal", "-shm"):
                if os.path.exists(src + suffix):
                    shutil.copy2(src + suffix, dst + suffix)
            self._sqlite_copy = dst
        conn = sqlite3.connect(self._sqlite_copy)
        conn.row_factory = sqlite3.Row
        return conn

    # ------------------------------------------------------------ public API
    def collections(self) -> List[Dict]:
        """[{key, name, parent, path}] where path is 'Parent/Child'."""
        if self._collections is not None:
            return self._collections
        if self.mode == "api":
            raw = self._api_get_all("/collections")
            cols = [
                {
                    "key": c["key"],
                    "name": c["data"]["name"],
                    "parent": c["data"].get("parentCollection") or None,
                    "num_items": c.get("meta", {}).get("numItems"),
                }
                for c in raw
            ]
        else:
            with self._db() as conn:
                rows = conn.execute(
                    "SELECT c.key, c.collectionName AS name, p.key AS parent "
                    "FROM collections c LEFT JOIN collections p "
                    "ON c.parentCollectionID = p.collectionID"
                ).fetchall()
            cols = [{"key": r["key"], "name": r["name"], "parent": r["parent"], "num_items": None} for r in rows]
        by_key = {c["key"]: c for c in cols}
        for c in cols:
            parts, cur, seen = [], c, set()
            while cur and cur["key"] not in seen:
                seen.add(cur["key"])
                parts.append(cur["name"])
                cur = by_key.get(cur["parent"]) if cur["parent"] else None
            c["path"] = "/".join(reversed(parts))
        self._collections = cols
        return cols

    def resolve_collection(self, spec: str) -> Dict:
        """Accept a collection key, an exact name, or a 'Parent/Child' path."""
        cols = self.collections()
        for test in (
            lambda c: c["key"] == spec,
            lambda c: c["path"] == spec,
            lambda c: c["name"] == spec,
            lambda c: c["name"].lower() == spec.lower(),
            lambda c: spec.lower() in c["path"].lower(),
        ):
            hits = [c for c in cols if test(c)]
            if len(hits) == 1:
                return hits[0]
            if len(hits) > 1:
                names = ", ".join(h["path"] for h in hits[:8])
                raise ValueError(f"Collection '{spec}' is ambiguous: {names}")
        raise ValueError(f"Collection '{spec}' not found. Run `paper-orchestra zotero collections`.")

    def _descendants(self, key: str) -> List[str]:
        cols = self.collections()
        out, frontier = [key], [key]
        while frontier:
            nxt = [c["key"] for c in cols if c["parent"] in frontier]
            out.extend(nxt)
            frontier = nxt
        return out

    def items(
        self,
        collection: Optional[str] = None,
        tag: Optional[str] = None,
        query: Optional[str] = None,
        keys: Optional[List[str]] = None,
        include_subcollections: bool = True,
    ) -> List[Dict]:
        """Top-level regular items as {key, title, creators, year, venue, abstract, tags}."""
        if self.mode == "api":
            raw: List[Dict] = []
            params: Dict = {"itemType": "-attachment"}  # notes are filtered below
            if tag:
                params["tag"] = tag
            if query:
                params["q"] = query
            if keys:
                for i in range(0, len(keys), 50):
                    raw += self._api_get_all("/items", {"itemKey": ",".join(keys[i : i + 50])})
            elif collection:
                col = self.resolve_collection(collection)
                ckeys = self._descendants(col["key"]) if include_subcollections else [col["key"]]
                for ck in ckeys:
                    raw += self._api_get_all(f"/collections/{ck}/items/top", params)
            else:
                raw = self._api_get_all("/items/top", params)
            seen, items = set(), []
            for it in raw:
                d = it.get("data", {})
                if it["key"] in seen or d.get("itemType") in ("attachment", "note", "annotation"):
                    continue
                seen.add(it["key"])
                items.append(_normalise_api_item(it))
            return items
        return self._items_sqlite(collection, tag, query, keys, include_subcollections)

    def _items_sqlite(self, collection, tag, query, keys, include_sub) -> List[Dict]:
        with self._db() as conn:
            base = (
                "SELECT i.itemID, i.key, t.typeName FROM items i "
                "JOIN itemTypes t ON i.itemTypeID = t.itemTypeID "
                "WHERE t.typeName NOT IN ('attachment','note','annotation') "
                "AND i.itemID NOT IN (SELECT itemID FROM deletedItems)"
            )
            args: List = []
            if keys:
                base += f" AND i.key IN ({','.join('?' * len(keys))})"
                args += keys
            if collection:
                col = self.resolve_collection(collection)
                ckeys = self._descendants(col["key"]) if include_sub else [col["key"]]
                base += (
                    " AND i.itemID IN (SELECT ci.itemID FROM collectionItems ci JOIN collections c "
                    f"ON ci.collectionID = c.collectionID WHERE c.key IN ({','.join('?' * len(ckeys))}))"
                )
                args += ckeys
            if tag:
                base += (
                    " AND i.itemID IN (SELECT it.itemID FROM itemTags it JOIN tags tg "
                    "ON it.tagID = tg.tagID WHERE tg.name = ?)"
                )
                args.append(tag)
            rows = conn.execute(base, args).fetchall()
            items = []
            for r in rows:
                fields = {
                    f["fieldName"]: f["value"]
                    for f in conn.execute(
                        "SELECT f.fieldName, v.value FROM itemData d JOIN fields f ON d.fieldID = f.fieldID "
                        "JOIN itemDataValues v ON d.valueID = v.valueID WHERE d.itemID = ?",
                        (r["itemID"],),
                    )
                }
                creators = [
                    (c["lastName"] or c["firstName"] or "")
                    for c in conn.execute(
                        "SELECT cr.firstName, cr.lastName FROM itemCreators ic JOIN creators cr "
                        "ON ic.creatorID = cr.creatorID WHERE ic.itemID = ? ORDER BY ic.orderIndex",
                        (r["itemID"],),
                    )
                ]
                item = {
                    "key": r["key"],
                    "item_type": r["typeName"],
                    "title": fields.get("title", ""),
                    "creators": creators,
                    "year": _year(fields.get("date", "")),
                    "venue": fields.get("publicationTitle") or fields.get("proceedingsTitle") or fields.get("conferenceName") or "",
                    "abstract": fields.get("abstractNote", ""),
                }
                if query and query.lower() not in (item["title"] + " " + item["abstract"]).lower():
                    continue
                items.append(item)
            return items

    def pdf_paths(self, item_key: str) -> List[str]:
        """Local paths of PDF attachments of an item (stored or linked files)."""
        paths: List[str] = []
        if self.mode == "api":
            try:
                children = self._api_get_all(f"/items/{item_key}/children")
            except Exception:
                children = []
            for ch in children:
                d = ch.get("data", {})
                if d.get("contentType") != "application/pdf":
                    continue
                href = ch.get("links", {}).get("enclosure", {}).get("href", "")
                if href.startswith("file://"):
                    p = unquote(urlparse(href).path)
                    if re.match(r"^/[A-Za-z]:/", p):
                        p = p[1:]
                    paths.append(os.path.normpath(p))
                elif d.get("filename"):
                    paths.append(os.path.join(self.data_dir, "storage", ch["key"], d["filename"]))
        else:
            with self._db() as conn:
                rows = conn.execute(
                    "SELECT a.path, i.key FROM itemAttachments a JOIN items i ON a.itemID = i.itemID "
                    "JOIN items p ON a.parentItemID = p.itemID "
                    "WHERE p.key = ? AND a.contentType = 'application/pdf'",
                    (item_key,),
                ).fetchall()
            for r in rows:
                raw = r["path"] or ""
                if raw.startswith("storage:"):
                    paths.append(os.path.join(self.data_dir, "storage", r["key"], raw[len("storage:"):]))
                elif raw:
                    paths.append(raw)
        return [p for p in paths if os.path.exists(p)]


def _year(date: str) -> str:
    m = re.search(r"(19|20)\d{2}", date or "")
    return m.group(0) if m else ""


def _normalise_api_item(it: Dict) -> Dict:
    d = it.get("data", {})
    creators = [c.get("lastName") or c.get("name") or c.get("firstName") or "" for c in d.get("creators", [])]
    return {
        "key": it["key"],
        "item_type": d.get("itemType"),
        "title": d.get("title", ""),
        "creators": creators,
        "year": _year(d.get("date", "")),
        "venue": d.get("publicationTitle") or d.get("proceedingsTitle") or d.get("conferenceName") or "",
        "abstract": d.get("abstractNote", ""),
        "tags": [t.get("tag") for t in d.get("tags", [])],
    }
