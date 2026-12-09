---
name: paper-orchestra
description: >-
  Run PaperOrchestra_ForMyself (the `paper-orchestra` CLI) to build a full LaTeX paper draft
  from raw research materials (idea + experimental log) with a multi-agent pipeline that uses
  the agents already logged in through CodexHost or Codex (no LLM API key), and to reuse its
  components on existing papers: simulated peer review scores, PDF layout check, score-gated
  refinement, Zotero writing-style references, Zotero vector-figure references, and handoff to
  sentence-level revision. Use when the user wants a first draft (0 to 1), a reviewer-style
  score or regression check, a layout check, or Zotero-based style/figure references.
---

# PaperOrchestra_ForMyself

The `paper-orchestra` command wraps Google's PaperOrchestra pipeline (Outline → Literature
Review ‖ Plotting → Section Writing → Content Refinement). Agent calls go to CodexHost child
Threads (`codexhost:<harness>`) or `codex exec` (`cli:codex`), so no API key is needed.
Repository and full docs: https://github.com/MGHus4473/PaperOrchestra_ForMyself
(`README_ForMyself.md`). Run `paper-orchestra <command> --help` for every option.

## Before running

1. `paper-orchestra doctor` (add `--live` to make one real backend call).
2. A full `write` run takes tens of minutes and makes about 60–70 agent calls. Confirm with
   the user before starting it, and state which backends will be used.
3. Never invent numbers: `experimental_log.md` is the only source of results.

## Commands

| Need | Command |
| --- | --- |
| First full draft from raw materials | `paper-orchestra write --raw-materials-dir <dir> --template cvpr2025 --output-dir <out>` |
| Draft with your field's writing voice | add `--style-collection "<Zotero collection>"` |
| Draft with figures generated (vector diagrams) | add `--use-plotting`; add `--figure-refs "<Zotero collection>"` to show vector-figure examples from Zotero next to PaperBanana |
| Hand the draft to sentence-level revision | `paper-orchestra handoff <out> --out <paper_dir>` |
| Reviewer-style scores (before/after a revision) | `paper-orchestra review <pdf> --ensemble 3 --out review.json` |
| Layout check against venue guidelines | `paper-orchestra format-check <pdf> --guidelines cvpr2025` |
| Whole-document score-gated refinement (early drafts only; works on a copy) | `paper-orchestra refine <main.tex> --experimental-log <log.md> --guidelines cvpr2025` |
| Writing-style reference file from Zotero | `paper-orchestra style-refs --style-collection "<name>" --idea idea.md --out style_reference.md` |
| List Zotero collections | `paper-orchestra zotero collections` |

Backends: `--backend codexhost:antigravity` (default), `cli:codex` (lowest token/latency
key-free option: skips MCP/rules with `--ignore-user-config --ignore-rules` while keeping
`CODEX_HOME` login, supports `?thinking=low|medium|high`), or any harness from
`codexhost harness list`; `--fast-backend` for lightweight text steps (literature search
discovery, few-shot selection, citation parsing, e.g. `cli:codex?thinking=low`); per role
`--writer-backend`, `--reviewer-backend`, `--plotting-backend`; `--image-backend` must be a
tool-using agent (default `codexhost:codex`); `--vision-backend` for image inputs if the main
harness cannot view images. Literature discovery batches tasks automatically on agent backends,
and 3-reviewer ensemble runs in parallel. All CodexHost child threads share one dedicated `--cwd`
(`~/.paper-orchestra/codexhost_workspace`, override with `--codexhost-workspace`) and
auto-group under one per-run `--parent-thread` (override with `--parent-thread <id>` or
`--no-group-run`) so the sidebar stays clean and Prompt Caching stays warm; timings and token
usage log to `_agent_io/calls.jsonl`. A `paper-orchestra.toml` in the working directory can hold
per-paper defaults.

## Raw materials layout

```text
raw_materials/
  idea_sparse.md        # or idea_dense.md + --idea-filename idea_dense.md
  experimental_log.md   # all numbers, tables, ablations
  figures/              # own figures when --use-plotting is not used
```

## Rules for Zotero references

- Style references calibrate voice only. Never copy sentences, take facts, or cite those papers
  unless they are already in the citation library.
- Vector-figure references complement PaperBanana; they teach drawing conventions, not content.
  The pool contains other authors' figures: keep it local, never commit it.

## Reporting

Report the output directory, `final_paper.pdf`, the latest review scores
(`content_refinement_workdir/peer_reviews/`), and `_agent_io/` for auditing the agent calls.
