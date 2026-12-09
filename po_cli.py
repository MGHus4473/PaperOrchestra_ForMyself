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

"""`paper-orchestra` command line entry point.

Subcommands
  write         Full upstream pipeline (outline -> literature/plots -> sections
                -> refinement), unchanged, with agent backends and optional
                Zotero style / vector-figure references.
  review        Upstream AgentReview ensemble on a compiled PDF (JSON scores).
  format-check  Upstream VLM layout check of a compiled PDF against guidelines.
  refine        Upstream score-gated content refinement loop on an existing paper.
  handoff       Convert a `write` result into a one-sentence-per-line project
                (sections/*.tex + handoff.json) for sentence-level revision.
  style-refs    Build a writing-style reference file from Zotero papers.
  zotero        List collections / build the Zotero vector-figure pool.
  doctor        Check CLIs, LaTeX and Zotero availability.

Per-paper defaults can live in ./paper-orchestra.toml (keys = long option
names with '-' or '_', e.g. backend = "codexhost:antigravity").
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

DEFAULT_BACKEND = os.getenv("PO_DEFAULT_BACKEND", "codexhost:antigravity")
CONFIG_NAME = "paper-orchestra.toml"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _load_config() -> dict:
    path = os.path.join(os.getcwd(), CONFIG_NAME)
    if not os.path.exists(path):
        return {}
    import tomllib

    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    flat = dict(data.get("defaults", {}))
    for key, value in data.items():
        if not isinstance(value, dict):
            flat[key] = value
    return {k.replace("-", "_"): v for k, v in flat.items()}


def _resolve_template(value: str) -> str:
    if os.path.isdir(value):
        return os.path.abspath(value)
    candidate = os.path.join(REPO_DIR, "templates", value)
    if os.path.isdir(candidate):
        return candidate
    raise SystemExit(f"Template '{value}' not found (dir or name under {REPO_DIR}/templates).")


def _resolve_guidelines(value: str) -> str:
    if os.path.isfile(value):
        return os.path.abspath(value)
    return os.path.join(_resolve_template(value), "guidelines.md")


def _set_agent_env(args, io_dir: str):
    os.environ["PO_AGENT_IO_DIR"] = os.path.abspath(io_dir)
    if getattr(args, "backend", None):
        os.environ["PO_MODEL_OVERRIDE"] = args.backend
    if getattr(args, "fast_backend", None):
        os.environ["PO_FAST_MODEL"] = args.fast_backend
    if getattr(args, "vision_backend", None):
        os.environ["PO_VISION_MODEL"] = args.vision_backend
    if getattr(args, "image_backend", None):
        os.environ["PO_IMAGE_MODEL"] = args.image_backend
    if getattr(args, "codexhost_workspace", None):
        os.environ["PO_CODEXHOST_WORKSPACE"] = os.path.abspath(args.codexhost_workspace)
    if getattr(args, "parent_thread", None):
        os.environ["PO_PARENT_THREAD"] = args.parent_thread
    if getattr(args, "max_agent_concurrency", None):
        os.environ["PO_AGENT_MAX_CONCURRENCY"] = str(args.max_agent_concurrency)


def _maybe_group_run(args, run_name: str, default_group: bool = True):
    from utils.agent_backends import ensure_run_parent_thread

    group = default_group and not getattr(args, "no_group_run", False)
    root_backend = getattr(args, "fast_backend", None) or getattr(args, "backend", None) or DEFAULT_BACKEND
    return ensure_run_parent_thread(run_name, root_backend, group_run=group)


def _print_call_summary():
    from utils.agent_backends import summarize_calls

    s = summarize_calls()
    if s and s["calls"]:
        tok = f", tokens={s['usage']}" if s.get("usage") else ""
        print(
            f"[agent-telemetry] calls={s['calls']}, sum_time={s['sum_elapsed_sec']}s, "
            f"prompt={s['prompt_kb']}KB, reply={s['reply_kb']}KB{tok}, by_backend={s['by_backend']}"
        )


def _style_reference(args, out_dir: str, idea_text: str = "") -> str | None:
    if getattr(args, "style_file", None):
        return os.path.abspath(args.style_file)
    if not any(getattr(args, k, None) for k in ("style_collection", "style_tag", "style_query", "style_keys")):
        return None
    from utils.style_reference import build_style_reference
    from utils.zotero_utils import ZoteroLibrary

    md = build_style_reference(
        ZoteroLibrary(),
        collection=args.style_collection,
        tag=args.style_tag,
        query=args.style_query,
        keys=args.style_keys.split(",") if args.style_keys else None,
        max_papers=args.style_max_papers,
        idea_text=idea_text,
    )
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "style_reference.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(md)
    print(f"[style-refs] wrote {path}")
    return path


def _figure_pool(args) -> str | None:
    spec = getattr(args, "figure_refs", None)
    if not spec:
        return None
    if os.path.isdir(spec):
        return os.path.abspath(spec)
    from utils.zotero_figures import build_pool, default_pool_dir
    from utils.zotero_utils import ZoteroLibrary

    pool = default_pool_dir(spec)
    if not os.path.exists(os.path.join(pool, "diagram", "ref.json")):
        counts = build_pool(ZoteroLibrary(), collection=spec, out_dir=pool)
        print(f"[zotero-figures] built {pool}: {counts}")
    return pool


def _add_backend_args(p: argparse.ArgumentParser):
    g = p.add_argument_group("LLM backend (no API key needed for agent backends)")
    g.add_argument(
        "--backend",
        default=DEFAULT_BACKEND,
        help="Default for every role: codexhost:<harness>[?model=..&thinking=..], "
        "cli:codex, or an upstream model name such as gemini-3.1-pro-preview "
        f"(needs its API key). Default: {DEFAULT_BACKEND}",
    )
    g.add_argument(
        "--fast-backend",
        help="Lighter/faster backend for auxiliary text steps (literature search "
        "discovery, few-shot retrieval, citation parsing). Example: codexhost:codex?thinking=low",
    )
    g.add_argument("--vision-backend", help="Backend for calls that include images.")
    g.add_argument(
        "--codexhost-workspace",
        help="Dedicated --cwd project directory shared by CodexHost child threads "
        "(default: ~/.paper-orchestra/codexhost_workspace) so daily workspaces stay clean.",
    )
    g.add_argument(
        "--parent-thread",
        help="Attach all CodexHost child threads under an existing parent Thread ID.",
    )
    g.add_argument(
        "--no-group-run",
        action="store_true",
        help="Do not auto-create a root grouping Thread for multi-step runs.",
    )
    g.add_argument("--max-agent-concurrency", type=int, default=4)
    g.add_argument("--agent-io-dir", help="Where agent prompts/replies are stored.")


def _add_style_args(p: argparse.ArgumentParser):
    g = p.add_argument_group("Zotero writing-style reference (optional)")
    g.add_argument("--style-collection", help="Zotero collection key, name or Parent/Child path.")
    g.add_argument("--style-tag")
    g.add_argument("--style-query")
    g.add_argument("--style-keys", help="Comma-separated Zotero item keys.")
    g.add_argument("--style-max-papers", type=int, default=3)
    g.add_argument("--style-file", help="Use an existing style_reference.md instead.")


# ---------------------------------------------------------------------------
# subcommands
# ---------------------------------------------------------------------------


def cmd_write(args, passthrough):
    output_dir = args.output_dir or os.path.abspath(
        f"paper_output_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    os.makedirs(output_dir, exist_ok=True)
    _set_agent_env(args, args.agent_io_dir or os.path.join(output_dir, "_agent_io"))
    _maybe_group_run(args, os.path.basename(os.path.abspath(output_dir)), default_group=True)

    idea_text = ""
    idea_path = os.path.join(args.raw_materials_dir, args.idea_filename)
    if os.path.exists(idea_path):
        with open(idea_path, "r", encoding="utf-8", errors="ignore") as fh:
            idea_text = fh.read()
    style = _style_reference(args, output_dir, idea_text)
    if style:
        os.environ["PO_STYLE_REFERENCE_FILE"] = style

    pool = _figure_pool(args)
    if pool:
        os.environ["PO_ZOTERO_FIGURE_POOL"] = pool
        os.environ["PO_ZOTERO_FIGURE_TASKS"] = args.figure_refs_tasks
        os.environ["PO_ZOTERO_FIGURE_K"] = str(args.figure_refs_k)
    if args.paperbanana_dir:
        os.environ["PO_PAPERBANANA_DIR"] = os.path.abspath(args.paperbanana_dir)

    roles = {
        "--writer_model_name": args.writer_backend or args.backend,
        "--reflection_model_name": args.reviewer_backend or args.backend,
        "--plotting_model_name": args.plotting_backend or args.backend,
        "--image_model_name": args.image_backend or args.plotting_backend or "codexhost:codex",
    }
    argv = [
        "paper_writing_cli.py",
        "--raw_materials_dir", args.raw_materials_dir,
        "--latex_template_dir", _resolve_template(args.template),
        "--output_dir", output_dir,
        "--idea_filename", args.idea_filename,
        "--experimental_log_filename", args.experimental_log_filename,
        "--use_plotting", "true" if args.use_plotting else "false",
        "--plotting_max_critic_rounds", str(args.plotting_max_critic_rounds),
    ]
    if args.research_cutoff:
        argv += ["--research_cutoff", args.research_cutoff]
    for flag, value in roles.items():
        argv += [flag, value]
    argv += passthrough

    with open(os.path.join(output_dir, "po_run_config.json"), "w", encoding="utf-8") as fh:
        env = {k: v for k, v in os.environ.items() if k.startswith("PO_")}
        json.dump({"argv": argv, "env": env}, fh, indent=2, ensure_ascii=False)

    import paper_writing_cli

    sys.argv = argv
    paper_writing_cli.main()
    _print_call_summary()
    print(f"\nDone. Output: {output_dir}")


def cmd_review(args, _):
    _set_agent_env(args, args.agent_io_dir or os.path.join(os.path.dirname(os.path.abspath(args.pdf)), "_agent_io_review"))
    _maybe_group_run(args, f"review-{os.path.basename(args.pdf)}", default_group=args.ensemble > 1)
    from autoraters.agent_review import perform_review_agentreview
    from utils.pdf_utils import load_paper

    review = perform_review_agentreview(
        text=load_paper(pdf_path=args.pdf),
        model_name=args.backend,
        num_review_ensemble=args.ensemble,
    )
    out = json.dumps(review, indent=2, ensure_ascii=False)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(out)
        print(f"Review written to {args.out}")
    _print_call_summary()
    print(out)


def cmd_format_check(args, _):
    work = args.work_dir or os.path.join(os.path.dirname(os.path.abspath(args.pdf)), "_po_format_check")
    _set_agent_env(args, args.agent_io_dir or os.path.join(work, "_agent_io"))
    from methods.agents.content_refinement_agent import ContentRefinementAgent

    agent = ContentRefinementAgent(
        experimental_log_path="",
        citation_map_path="",
        guidelines_path=_resolve_guidelines(args.guidelines),
        model_name=args.vision_backend or args.backend,
        work_dir=work,
    )
    report = agent._get_formatting_review(os.path.abspath(args.pdf), "fmt_loop_1")
    out = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(out)
    print(out)


def cmd_refine(args, _):
    src_dir = os.path.dirname(os.path.abspath(args.tex))
    work = args.work_dir or os.path.join(src_dir, "..", f"po_refine_{datetime.datetime.now():%Y%m%d_%H%M%S}")
    work = os.path.abspath(work)
    shutil.copytree(src_dir, work, dirs_exist_ok=True)
    _set_agent_env(args, args.agent_io_dir or os.path.join(work, "_agent_io"))
    _maybe_group_run(args, f"refine-{os.path.basename(work)}", default_group=True)
    style = _style_reference(args, work)
    if style:
        os.environ["PO_STYLE_REFERENCE_FILE"] = style
    from methods.agents.content_refinement_agent import ContentRefinementAgent

    citation_map = args.citation_map or os.path.join(work, "_empty_citation_map.json")
    if not args.citation_map:
        with open(citation_map, "w", encoding="utf-8") as fh:
            fh.write("{}")
    agent = ContentRefinementAgent(
        experimental_log_path=os.path.abspath(args.experimental_log),
        citation_map_path=os.path.abspath(citation_map),
        guidelines_path=_resolve_guidelines(args.guidelines),
        model_name=args.backend,
        max_reflections=args.max_reflections,
        work_dir=work,
    )
    pdf = agent.run(texfile_path=os.path.join(work, os.path.basename(args.tex)))
    _print_call_summary()
    print(f"Refined paper: {pdf}\nWork dir (reviews, worklogs, every version): {work}")
    print("Your original files were not modified.")


def cmd_style_refs(args, _):
    idea = ""
    if args.idea and os.path.exists(args.idea):
        with open(args.idea, "r", encoding="utf-8", errors="ignore") as fh:
            idea = fh.read()
    out_dir = os.path.dirname(os.path.abspath(args.out)) if args.out else os.getcwd()
    path = _style_reference(args, out_dir, idea)
    if not path:
        raise SystemExit("Give --style-collection, --style-tag, --style-query or --style-keys.")
    if args.out and os.path.abspath(args.out) != path:
        shutil.move(path, args.out)
        path = os.path.abspath(args.out)
    print(path)


def cmd_zotero(args, _):
    from utils.zotero_utils import ZoteroLibrary

    lib = ZoteroLibrary()
    if args.action == "collections":
        print(f"# Zotero access mode: {lib.mode} (data dir: {lib.data_dir})")
        for c in sorted(lib.collections(), key=lambda c: c["path"]):
            n = c.get("num_items")
            print(f"{c['key']}  {c['path']}" + (f"  ({n} items)" if n is not None else ""))
    elif args.action == "figures":
        from utils.zotero_figures import build_pool, default_pool_dir

        if not (args.collection or args.tag or args.query):
            raise SystemExit("Give --collection, --tag or --query.")
        out = args.out or default_pool_dir(args.collection or args.tag or args.query)
        counts = build_pool(
            lib,
            collection=args.collection,
            tag=args.tag,
            query=args.query,
            out_dir=out,
            max_papers=args.max_papers,
        )
        print(json.dumps({"pool": out, "figures": counts}, ensure_ascii=False, indent=2))


def cmd_handoff(args, _):
    from utils.handoff import handoff

    info = handoff(args.write_dir, args.out, compile_check=not args.no_compile)
    print(json.dumps(info, indent=2, ensure_ascii=False))
    if info.get("compile_ok") is False:
        print("WARNING: main.tex did not compile after the split; check main.log in the output folder.")


def cmd_doctor(args, _):
    checks = []

    def check(name, ok, detail=""):
        checks.append((name, ok, detail))

    for exe in ("codexhost", "codex", "pdflatex", "bibtex"):
        path = shutil.which(exe)
        if exe == "codexhost" and os.getenv("CODEXHOST_CLI_PATH"):
            path = os.getenv("CODEXHOST_CLI_PATH")
        check(exe, bool(path), path or "not found")
    try:
        out = subprocess.run(
            [shutil.which("codexhost") or "codexhost", "harness", "list", "--format", "compact"],
            capture_output=True, text=True, timeout=30,
        )
        harnesses = json.loads(out.stdout).get("harnesses", []) if out.returncode == 0 else []
        check("codexhost host", bool(harnesses), ", ".join(harnesses[:10]) or out.stderr.strip()[:200])
    except Exception as e:
        check("codexhost host", False, str(e))
    try:
        from utils.zotero_utils import ZoteroLibrary

        lib = ZoteroLibrary()
        check("zotero", True, f"mode={lib.mode}, {len(lib.collections())} collections, data dir {lib.data_dir}")
    except Exception as e:
        check("zotero", False, str(e))
    pb = os.getenv("PO_PAPERBANANA_DIR") or os.path.join(REPO_DIR, "..", "PaperBanana")
    check("PaperBanana (optional)", os.path.isdir(pb), os.path.abspath(pb))
    if args.live:
        _set_agent_env(args, os.path.join(os.path.expanduser("~"), ".paper-orchestra", "doctor_io"))
        from utils.gemini_utils import call_gemini_with_text_prompt

        try:
            r = call_gemini_with_text_prompt(
                prompt='Return ```json\n{"ok": true}\n``` and nothing else.',
                model_name=args.backend,
            )
            check(f"live call {args.backend}", r["parsed_response"] == {"ok": True}, str(r["parsed_response"]))
        except Exception as e:
            check(f"live call {args.backend}", False, str(e)[:300])
    width = max(len(c[0]) for c in checks)
    for name, ok, detail in checks:
        print(f"{'OK ' if ok else 'NO '} {name.ljust(width)}  {detail}")


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------


def build_parser(config: dict) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="paper-orchestra", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    w = sub.add_parser("write", help="Run the full PaperOrchestra pipeline.",
                       description="Unknown options are passed through to the upstream paper_writing_cli.py.")
    w.add_argument("--raw-materials-dir", required="raw_materials_dir" not in config)
    w.add_argument("--template", required="template" not in config,
                   help="Template dir or name under templates/ (cvpr2025, iclr2025).")
    w.add_argument("--output-dir")
    w.add_argument("--idea-filename", default="idea_sparse.md")
    w.add_argument("--experimental-log-filename", default="experimental_log.md")
    w.add_argument("--research-cutoff")
    w.add_argument("--use-plotting", action="store_true")
    w.add_argument("--plotting-max-critic-rounds", type=int, default=3)
    _add_backend_args(w)
    w.add_argument("--writer-backend")
    w.add_argument("--reviewer-backend")
    w.add_argument("--plotting-backend")
    w.add_argument("--image-backend", help="Draws diagrams as vector figures (needs a tool-using agent). Default codexhost:codex.")
    _add_style_args(w)
    g = w.add_argument_group("Figure references (optional, complement PaperBanana)")
    g.add_argument("--figure-refs", help="Zotero collection (built on first use) or an existing pool dir.")
    g.add_argument("--figure-refs-tasks", default="diagram", help="diagram, plot or diagram,plot")
    g.add_argument("--figure-refs-k", type=int, default=3)
    g.add_argument("--paperbanana-dir", help="PaperBanana checkout (data/PaperBananaBench, style_guides).")
    w.set_defaults(func=cmd_write)

    r = sub.add_parser("review", help="AgentReview ensemble scores for a compiled PDF.")
    r.add_argument("pdf")
    r.add_argument("--ensemble", type=int, default=3)
    r.add_argument("--out")
    _add_backend_args(r)
    r.set_defaults(func=cmd_review)

    f = sub.add_parser("format-check", help="Layout check of a compiled PDF against guidelines.")
    f.add_argument("pdf")
    f.add_argument("--guidelines", required="guidelines" not in config, help="guidelines.md or template name.")
    f.add_argument("--work-dir")
    f.add_argument("--out")
    _add_backend_args(f)
    f.set_defaults(func=cmd_format_check)

    rf = sub.add_parser("refine", help="Score-gated refinement of an existing LaTeX paper (works on a copy).")
    rf.add_argument("tex", help="Main .tex file; its folder (styles, bib, figures) is copied.")
    rf.add_argument("--experimental-log", required="experimental_log" not in config)
    rf.add_argument("--guidelines", required="guidelines" not in config)
    rf.add_argument("--citation-map", help="citation_map.json from a previous write run (optional).")
    rf.add_argument("--max-reflections", type=int, default=3)
    rf.add_argument("--work-dir")
    _add_backend_args(rf)
    _add_style_args(rf)
    rf.set_defaults(func=cmd_refine)

    s = sub.add_parser("style-refs", help="Write style_reference.md from Zotero papers.")
    _add_style_args(s)
    s.add_argument("--idea", help="idea.md used to rank papers by relevance.")
    s.add_argument("--out")
    s.set_defaults(func=cmd_style_refs)

    z = sub.add_parser("zotero", help="Zotero helpers.")
    z.add_argument("action", choices=["collections", "figures"])
    z.add_argument("--collection")
    z.add_argument("--tag")
    z.add_argument("--query")
    z.add_argument("--out")
    z.add_argument("--max-papers", type=int, default=60)
    z.set_defaults(func=cmd_zotero)

    h = sub.add_parser("handoff", help="Turn a write output into a sentence-per-line project for revision.")
    h.add_argument("write_dir", help="--output-dir of a previous `write` run.")
    h.add_argument("--out", required=True, help="New, empty directory for the revision project.")
    h.add_argument("--no-compile", action="store_true")
    h.set_defaults(func=cmd_handoff)

    d = sub.add_parser("doctor", help="Check the local setup.")
    d.add_argument("--live", action="store_true", help="Also make one real backend call.")
    _add_backend_args(d)
    d.set_defaults(func=cmd_doctor)

    for p in sub.choices.values():
        p.set_defaults(**{k: v for k, v in config.items() if k != "func"})
    return parser


def main():
    os.environ.setdefault("PYTHONUTF8", "1")
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    config = _load_config()
    parser = build_parser(config)
    args, passthrough = parser.parse_known_args()
    if passthrough and args.command != "write":
        parser.error(f"unrecognized arguments: {' '.join(passthrough)}")
    args.func(args, passthrough)


if __name__ == "__main__":
    main()
