# AGENTS.md

## Mission
Set up and evolve this repository as a disciplined local research environment for the OpenAI Parameter Golf challenge.

## Repo Reality
- Root `train_gpt.py` is a launch point, not the original naive baseline snapshot.
- As of commit `b774930`, root `train_gpt.py` already includes tokenizer-agnostic BPB evaluation, int8 + zlib export roundtrip validation, and document-aware LoRA TTT evaluation.
- The canonical naive baseline snapshot lives under `records/track_10min_16mb/2026-03-17_NaiveBaseline/`.
- Competitive experiments should be isolated in branches or record-style snapshots, not mixed into silent root rewrites.

## Operating Mode
- Baseline first.
- Inspect before changing.
- Prefer minimal, reversible edits.
- Prefer env flags over hardcoded behavior.
- Keep the final counted artifact self-contained in `train_gpt.py`.
- Treat local laptop runs as smoke tests and logic validation, not leaderboard claims.
- Do not modify model behavior unless the request is explicit or the change is required to get a smoke run working.

## Workflow
1. Restate the requested change in one or two sentences.
2. Inspect the relevant files and current defaults.
3. Propose the smallest viable patch.
4. For non-trivial behavior changes, explain intended effects and exact test commands before editing.
5. Apply the patch.
6. Run the narrowest valid verification command.
7. Report:
   - what changed
   - what command was run
   - what passed or failed
   - blockers or risks
   - recommended next step

## Constraints
- No unnecessary architecture rewrites.
- No silent changes to challenge-critical evaluation or serialization logic.
- Patch behind env flags where practical.
- Keep root docs and notes short and current.
- Do not assume cloud GPU access.
- Do not mix experimental work with `records/` folders unless intentionally snapshotting a submission.
- Keep `train_gpt.py` readable; the repo asks for the root training scripts to stay under 1500 lines.

## Priority Files
- `README.md`
- `train_gpt.py`
- `data/README.md`
- `requirements.txt`
- `records/.../README.md`
- `LOCAL_SETUP.md`
- `EXPERIMENT_PLAN.md`
- `notes/*.md`

## Current Lanes
- `baseline-local`
- `top-record-port`
- `genesis-v1`
- `genesis-v2-research`

## Testing Rules
- Always provide exact commands.
- Prefer syntax or loader checks before full training.
- Prefer `--train-shards 1` dataset downloads for local smoke runs.
- Skip periodic validation during laptop smoke tests unless explicitly testing evaluation behavior.
- When changing evaluation or export logic, verify both pre-quant and post-quant paths.
- When changing TTT logic, verify document boundary handling and no leakage across documents.

## Reporting Format
Always end with:
- Summary
- Files touched
- Commands run
- Commands to run next
- Risks / blockers
- Recommended next step
