"""Offline tests for the fork additions (no agent calls, no network).

Run:  .venv\\Scripts\\python.exe -m pytest tests -q   (or python tests/test_fork_offline.py)
"""

import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils.agent_backends import (  # noqa: E402
    build_task,
    flatten_contents,
    is_agent_backend,
    parse_backend,
    resolve_model,
)
from utils.handoff import split_project, split_sentences, to_sentence_lines  # noqa: E402

SAMPLE = r"""\documentclass{article}
\begin{document}
\title{T}\maketitle
\begin{abstract}
We study depth from focus. Our method uses a focal stack~\cite{a,b}. It is fast.
\end{abstract}
\section{Introduction}
Depth from focus (DFF) recovers depth, e.g. from a stack of images, as in Fig.~\ref{fig:a}.
Prior work by Smith et al. uses contrast. We instead learn it end to end! Results improve by 12.5\% on DDFF.
The model predicts $d = f(x). $ for each pixel. Is this enough? We show it is.

\begin{itemize}
\item First contribution. It has two sentences.
\item Second contribution.
\end{itemize}
\section{Method}
We minimise
\begin{equation}
L = \sum_i |d_i - \hat{d}_i|. \label{eq:l}
\end{equation}
Eq.~\ref{eq:l} is convex. The weights are set as in Sec.~\ref{sec:x}.
\[
a = b. C = d.
\]
After the display. Another sentence.
\begin{figure}[t]
\centering
\caption{A caption. With two sentences.}
\end{figure}
\bibliographystyle{plain}
\bibliography{references}
\end{document}
"""


def test_split_sentences_basic():
    s = split_sentences(
        r"Depth (DFF) works, e.g. on stacks, as in Fig.~\ref{a}. Prior work by Smith et al. uses contrast. "
        r"Results improve by 12.5\% on DDFF. The model predicts $d = f(x). $ per pixel. Is it enough? Yes."
    )
    assert s == [
        r"Depth (DFF) works, e.g. on stacks, as in Fig.~\ref{a}.",
        "Prior work by Smith et al. uses contrast.",
        r"Results improve by 12.5\% on DDFF.",
        "The model predicts $d = f(x). $ per pixel.",
        "Is it enough?",
        "Yes.",
    ], s


def test_project_split_and_sentence_lines():
    main, files = split_project(SAMPLE)
    names = [n for n, _ in files]
    assert names == ["00_abstract.tex", "01_introduction.tex", "02_method.tex"], names
    assert r"\input{sections/01_introduction}" in main
    assert r"\bibliography{references}" in main
    method, _ = to_sentence_lines(dict(files)["02_method.tex"])
    assert r"L = \sum_i |d_i - \hat{d}_i|. \label{eq:l}" in method  # equation untouched
    assert "a = b. C = d." in method  # display math untouched
    assert "\\caption{A caption. With two sentences.}" in method  # figure untouched
    assert "After the display.\nAnother sentence." in method
    intro, n = to_sentence_lines(dict(files)["01_introduction.tex"])
    assert "\\item First contribution.\nIt has two sentences." in intro
    assert n >= 8


def test_backend_routing(monkeypatch=None):
    os.environ.pop("PO_MODEL_OVERRIDE", None)
    os.environ.pop("PO_VISION_MODEL", None)
    assert is_agent_backend("codexhost:codex")
    assert not is_agent_backend("gemini-3.1-pro-preview")
    assert resolve_model("gemini-3-flash-preview") == "gemini-3-flash-preview"
    os.environ["PO_MODEL_OVERRIDE"] = "codexhost:pi"
    assert resolve_model("gemini-3-flash-preview") == "codexhost:pi"
    assert resolve_model("cli:codex") == "cli:codex"
    os.environ["PO_VISION_MODEL"] = "codexhost:codex"
    assert resolve_model("codexhost:pi", has_images=True) == "codexhost:codex"
    os.environ.pop("PO_MODEL_OVERRIDE")
    os.environ.pop("PO_VISION_MODEL")
    assert parse_backend("codexhost:codex?model=m1&thinking=high") == (
        "codexhost", "codex", {"model": "m1", "thinking": "high"}
    )


def test_flatten_contents_saves_attachments():
    from google.genai import types

    tmp = tempfile.mkdtemp()
    try:
        png = b"\x89PNG\r\n\x1a\n" + b"0" * 32
        text, atts = flatten_contents(
            [types.Part.from_text(text="hello"), types.Part.from_bytes(data=png, mime_type="image/jpeg"), "tail"],
            tmp,
        )
        assert "hello" in text and "tail" in text
        assert atts[0]["kind"] == "image" and atts[0]["path"].endswith(".png")
        task = build_task(text, atts, "SYS", tmp, web_search=True)
        assert "SYS" in task and "web search" in task and atts[0]["path"] in task
    finally:
        shutil.rmtree(tmp)


def test_utf8_markdown_and_parallel_plot_worker():
    import concurrent.futures
    from utils.agent_backends import vector_artifacts_for
    from utils.common_utils import load_md_file
    from utils.paper_banana_utils import execute_plot_code_worker

    tmp = tempfile.mkdtemp()
    try:
        md = os.path.join(tmp, "utf8.md")
        sample = "误差 1.2 ± 0.3 × 10⁻⁴ — 中文测试\n"
        with open(md, "w", encoding="utf-8") as fh:
            fh.write(sample)
        assert load_md_file(md) == sample

        def make_plot(i):
            code = (
                "```python\n"
                "import matplotlib.pyplot as plt\n"
                f"plt.figure(figsize=(3, 2))\n"
                f"plt.plot([1, 2, 3], [{i}, {i+1}, {i+2}])\n"
                f"plt.title('Series {i}')\n"
                "plt.show()\n"
                "```"
            )
            return execute_plot_code_worker(code)

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            results = list(ex.map(make_plot, range(4)))
        assert all(r and len(r) > 500 for r in results)
        for r in results:
            arts = vector_artifacts_for(r)
            exts = {os.path.splitext(p)[1].lower() for p in arts}
            assert ".pdf" in exts and ".py" in exts, arts
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_openalex_abstract_reconstruction():
    from utils.scholar_utils import _reconstruct_abstract

    inv = {"Depth": [0], "from": [1], "focus": [2, 5], "uses": [3], "a": [4], "stack.": [6]}
    assert _reconstruct_abstract(inv) == "Depth from focus uses a focus stack."
    assert _reconstruct_abstract(None) == ""


def test_fast_backend_routing_and_call_summary():
    from utils.agent_backends import is_fast_call, summarize_calls

    os.environ.pop("PO_MODEL_OVERRIDE", None)
    os.environ.pop("PO_VISION_MODEL", None)
    os.environ.pop("PO_FAST_MODEL", None)
    try:
        assert is_fast_call("gemini-3-flash-preview")
        assert is_fast_call("codexhost:antigravity", "literature_review_agent._discover_candidates")
        assert not is_fast_call("codexhost:antigravity", "section_writing_agent.run")

        os.environ["PO_MODEL_OVERRIDE"] = "codexhost:antigravity"
        os.environ["PO_FAST_MODEL"] = "codexhost:codex?thinking=low"
        assert resolve_model("gemini-3-flash-preview") == "codexhost:codex?thinking=low"
        assert resolve_model("codexhost:antigravity", label="paper_banana_utils._select_examples_with_llm") == "codexhost:codex?thinking=low"
        assert resolve_model("codexhost:antigravity", label="section_writing_agent.run") == "codexhost:antigravity"
        # Fast backend must never hijack calls with images
        assert resolve_model("codexhost:antigravity", has_images=True, label="paper_banana_utils.generate_figure_caption") == "codexhost:antigravity"

        tmp = tempfile.mkdtemp()
        try:
            with open(os.path.join(tmp, "calls.jsonl"), "w", encoding="utf-8") as fh:
                fh.write('{"backend":"codexhost:codex?thinking=low","elapsed_sec":3.5,"prompt_bytes":1024,"reply_bytes":512}\n')
                fh.write('{"backend":"codexhost:antigravity","elapsed_sec":12.0,"prompt_bytes":2048,"reply_bytes":1024}\n')
            s = summarize_calls(tmp)
            assert s["calls"] == 2 and s["sum_elapsed_sec"] == 15.5
            assert s["by_backend"]["codexhost:codex?thinking=low"]["calls"] == 1
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    finally:
        os.environ.pop("PO_MODEL_OVERRIDE", None)
        os.environ.pop("PO_VISION_MODEL", None)
        os.environ.pop("PO_FAST_MODEL", None)


def test_dedicated_workspace_and_parent_thread_reuse():
    from utils.agent_backends import ensure_run_parent_thread, get_codexhost_workspace

    tmp = tempfile.mkdtemp(prefix="po_ws_test_")
    old_ws = os.environ.get("PO_CODEXHOST_WORKSPACE")
    old_pt = os.environ.get("PO_PARENT_THREAD")
    try:
        os.environ["PO_CODEXHOST_WORKSPACE"] = tmp
        assert get_codexhost_workspace() == os.path.abspath(tmp)
        os.environ["PO_PARENT_THREAD"] = "existing-parent-123"
        assert ensure_run_parent_thread("demo", "codexhost:codex", group_run=True) == "existing-parent-123"
        os.environ.pop("PO_PARENT_THREAD", None)
        assert ensure_run_parent_thread("demo", "cli:codex", group_run=True) is None
        assert ensure_run_parent_thread("demo", "codexhost:codex", group_run=False) is None
    finally:
        if old_ws is None:
            os.environ.pop("PO_CODEXHOST_WORKSPACE", None)
        else:
            os.environ["PO_CODEXHOST_WORKSPACE"] = old_ws
        if old_pt is None:
            os.environ.pop("PO_PARENT_THREAD", None)
        else:
            os.environ["PO_PARENT_THREAD"] = old_pt
        shutil.rmtree(tmp, ignore_errors=True)


def test_smart_pdf_inlining_and_usage_parser():
    from utils.agent_backends import _parse_codex_jsonl_usage, is_fast_call

    att = [{"path": "/tmp/a.pdf", "kind": "pdf", "text_path": "/tmp/a.txt", "text": "UNIQUE_PDF_BODY_TEXT"}]
    short_task = build_task("Rate this paper.", att, None, "/tmp", web_search=False)
    assert "UNIQUE_PDF_BODY_TEXT" in short_task
    latex_task = build_task(r"\documentclass{article}\begin{document}hello\end{document}", att, None, "/tmp", web_search=False)
    assert "UNIQUE_PDF_BODY_TEXT" not in latex_task
    assert "/tmp/a.txt" in latex_task

    assert is_fast_call("codexhost:antigravity", "literature_review_agent._discover_candidates_batch")
    u = _parse_codex_jsonl_usage(
        '{"type":"thread.started"}\n'
        '{"type":"turn.completed","usage":{"input_tokens":16291,"cached_input_tokens":9728,"output_tokens":42}}\n'
    )
    assert u == {"input_tokens": 16291, "cached_input_tokens": 9728, "output_tokens": 42}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
