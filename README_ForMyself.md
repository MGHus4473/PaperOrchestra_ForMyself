# PaperOrchestra_ForMyself

A personal fork of [google-research/paper-orchestra](https://github.com/google-research/paper-orchestra)
(Apache-2.0). The upstream five-agent pipeline (Outline → Literature Review ‖ Plotting →
Section Writing → Content Refinement) and its prompts are **kept as they are**. The fork adds:

1. **Key-free agent backends.** Any model name may be `codexhost:<harness>` or `cli:codex`.
   Calls then run as CodexHost child Threads (or `codex exec`) under the logins you already
   have, so no Gemini/OpenAI API key is needed. Upstream model names (`gemini-*`, `gpt-*`)
   still work with API keys.
2. **Zotero writing-style references (optional).** Excerpts from papers in a Zotero
   collection calibrate *voice* (rhythm, paragraph structure, framing). They are never a
   citation source or a source of facts. Literature search stays as upstream.
3. **Zotero vector-figure references (optional).** Vector figures extracted from your
   Zotero PDFs are added *next to* the PaperBanana examples (they do not replace them),
   mainly to show the plotting agent how vector diagrams are drawn in your field.
4. **Vector diagrams.** With an agent backend, diagrams are drawn as TikZ/SVG/matplotlib,
   rendered to PNG for the pipeline, and the vector PDF/source is kept in `figures/`.
5. A `paper-orchestra` CLI with helper subcommands (`review`, `format-check`, `refine`,
   `style-refs`, `zotero`, `doctor`) that reuse upstream components on existing papers.

## Install

Requirements: [uv](https://docs.astral.sh/uv/), a TeX distribution (pdflatex + bibtex),
and either CodexHost (running) or the Codex CLI (logged in). Zotero is optional.

```powershell
git clone https://github.com/MGHus4473/PaperOrchestra_ForMyself.git
cd PaperOrchestra_ForMyself
uv tool install -e .          # installs the `paper-orchestra` command
paper-orchestra doctor --live # checks CLIs, LaTeX, Zotero and one real backend call
```

## Write a paper from raw materials

```text
my_paper/
  raw_materials/
    idea_sparse.md          # idea / method summary (or idea_dense.md with --idea-filename)
    experimental_log.md     # results, tables, ablations (the only source of numbers)
    figures/                # your own figures (used when --use-plotting is off)
```

```powershell
paper-orchestra write --raw-materials-dir my_paper/raw_materials --template cvpr2025 `
  --output-dir my_paper/po_out `
  --backend codexhost:antigravity --reviewer-backend codexhost:codex `
  --style-collection "DDF" `          # optional: writing-style reference
  --figure-refs "DDF" --use-plotting  # optional: vector-figure references + plotting agent
```

Main outputs in `--output-dir`: `final_paper.pdf`, `outline.json`, `latex_writeup/` (draft tex,
`references.bib`, figures, vector PDFs of agent-drawn diagrams), `literature_agent_output/`
(`citation_map.json`), `content_refinement_workdir/` (`final_refined_paper.tex`, every
refined version, `peer_reviews/review_vN.json`, worklogs), `style_reference.md`,
`_agent_io/` (every agent prompt and reply), `po_run_config.json`.

### Hand the draft over for sentence-level revision

```powershell
paper-orchestra handoff my_paper/po_out --out my_paper/paper
```

Creates a compilable project with `main.tex` + `sections/NN_name.tex` (one sentence per line;
equations, figures, tables untouched) and `handoff.json` (fact sources, outline, latest reviewer
scores and weaknesses, style reference). This is the input for the `academic-consensus-writing`
and `academic-paper-polish` skills.

### Backend options

| Option | Meaning |
| --- | --- |
| `--backend` | Default for all roles (default `codexhost:antigravity`, or `$PO_DEFAULT_BACKEND`). |
| `--fast-backend` | Lighter/faster backend for auxiliary text steps (literature search discovery, few-shot example selection, citation parsing), e.g. `codexhost:codex?thinking=low`. Never overrides image calls. |
| `--writer-backend`, `--reviewer-backend`, `--plotting-backend` | Per-role overrides. |
| `--image-backend` | Draws diagrams; needs a tool-using agent (default `codexhost:codex`). |
| `--vision-backend` | Used for calls that carry images, if the main harness cannot view images. |
| `--codexhost-workspace` | Dedicated `--cwd` project directory for CodexHost child threads (default `~/.paper-orchestra/codexhost_workspace`), keeping daily workspaces clean and Prompt Caching warm. |
| `--parent-thread` / `--no-group-run` | Multi-step runs (`write`, `refine`, multi-reviewer `review`) automatically create one root grouping Thread and attach every child step via `--parent-thread` so the whole run collapses neatly in the sidebar. Pass `--parent-thread <id>` to attach to an existing thread, or `--no-group-run` to disable auto-grouping. |
| `codexhost:<h>?model=<id>&thinking=<opt>` | Pin a model/thinking level (see `codexhost harness inspect <h>`). |

Every hard-coded upstream model name (for example the literature search model) is routed to
`--backend` too, so a run never needs an API key unless you choose upstream model names.

### Per-paper defaults

Put a `paper-orchestra.toml` in the directory you run from:

```toml
backend = "codexhost:antigravity"
reviewer_backend = "codexhost:codex"
template = "cvpr2025"
raw_materials_dir = "raw_materials"
style_collection = "DDF"
guidelines = "cvpr2025"
```

## Helper subcommands (for revising an existing paper)

```powershell
paper-orchestra review paper.pdf --ensemble 3 --out review.json      # upstream AgentReview scores
paper-orchestra format-check paper.pdf --guidelines cvpr2025          # upstream VLM layout check
paper-orchestra refine paper/main.tex --experimental-log log.md --guidelines cvpr2025
                                                                       # score-gated refinement on a copy
paper-orchestra style-refs --style-collection "DDF" --idea idea.md --out style_reference.md
paper-orchestra zotero collections
paper-orchestra zotero figures --collection "DDF"                      # build the vector-figure pool
```

`refine` rewrites whole documents (upstream behaviour). It always works on a copy and is
best for early drafts; for papers that already contain manual edits prefer targeted edits.

## Notes

- Zotero is read through its local API (Zotero 7+, "Allow other applications on this
  computer to communicate with Zotero") or, when Zotero is closed, from a temporary copy of
  `zotero.sqlite`. Nothing is ever written to Zotero.
- The vector-figure pool (`~/.paper-orchestra/zotero_figures/`) contains figures from other
  authors' papers. Keep it local; it is not part of this repository.
- PaperBanana references are optional. Point `--paperbanana-dir` (or `PO_PAPERBANANA_DIR`) at
  a checkout with `data/PaperBananaBench/` and `style_guides/` if you have it.
- **Speed & token efficiency (minimal quality loss):**
  - `cli:codex` runs in **lean mode** by default (`--ignore-user-config --ignore-rules`, still
    using your `CODEX_HOME` login; pass `?full=1` to restore full config). Skipping MCP server
    startup and heavy user tool schemas cuts per-call overhead by ~80%+ and roughly 2–3x latency
    (and supports `?thinking=low|medium|high` plus exact token usage logging in `calls.jsonl`).
  - Use `--fast-backend cli:codex?thinking=low` (or `codexhost:codex?thinking=low`) to offload
    literature discovery, few-shot retrieval and parsing without lowering writing/review quality.
  - Literature discovery automatically batches small tasks when using agent backends
    (`PO_LIT_BATCH_SIZE`, default 6), the 3-reviewer AgentReview ensemble runs in parallel, and
    refinement skips duplicating extracted PDF text when the full LaTeX source is already inline.
  - All CodexHost child threads share a single dedicated `--cwd`
    (`~/.paper-orchestra/codexhost_workspace`) and fold under one per-run `--parent-thread`,
    keeping your daily workspace sidebar clean and system prefixes identical for Prompt Caching.

## Changes relative to upstream

New files: `utils/agent_backends.py`, `utils/zotero_utils.py`, `utils/style_reference.py`,
`utils/zotero_figures.py`, `utils/handoff.py`, `po_cli.py`, `pyproject.toml`,
`README_ForMyself.md`, `NOTICE`, `skills/paper-orchestra/`, `scripts/install_skill.ps1`, `tests/`.
Modified files (marked in their headers or next to the change): `utils/gemini_utils.py`,
`utils/llm_backend_utils.py`, `utils/paper_banana_utils.py`,
`methods/agents/section_writing_agent.py`, `methods/agents/content_refinement_agent.py`,
`methods/agents/literature_review_agent.py`, `methods/agents/plotting_agent.py`,
`.gitignore`. Without the new options, behaviour matches upstream.

This is not an officially supported Google product, and this fork is not endorsed by Google.
