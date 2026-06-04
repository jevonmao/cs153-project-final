# Submission Checklist — PokerLLAMA

Status as of repo assembly. Tick the manual items before final submission.

## Repository & documentation
- [x] **README complete** — all rubric sections present (Overview, Problem &
  Motivation, Approach, Features, Repo Structure, Setup, Quickstart, Evaluation &
  Evidence, AI Usage Disclosure, Sources/Credits, Future Work).
- [x] **Architecture explained** — diagram in README + `docs/architecture.md`.
- [x] **LICENSE present** — AGPL-3.0 (inherited from the forked Rust solver).
- [x] **Strong `.gitignore`** — excludes venvs, build outputs, weights, large data, secrets, logs.

## Reproducibility
- [x] **Dependency files** — `requirements.txt` + `configs/environment.yml`
  (frozen conda) + `pyproject.toml`.
- [x] **Quickstart works from clean environment** — offline scorer + smoke test
  use only the Python standard library; verified to exit 0.
  - `python tests/smoke_test.py`
  - `python eval/gto_dataset_eval_analyze.py`
- [ ] **Verify on a truly clean machine** — create a fresh venv, `pip install -r
  requirements.txt`, and run the GPU paths (live play / self-play) if a GPU +
  API keys are available. *(manual — needs hardware/keys)*
- [ ] **(Optional) Rust solver builds** — `cd solver && cargo build --release
  --example live_solver`. *(manual — needs the Rust toolchain)*

## Integrity & safety
- [x] **No secrets committed** — scanned for API keys / tokens; none found. Keys
  are read from env vars (`RESEARCHER_API_KEY`, `ANTHROPIC_API_KEY`, …).
- [x] **No huge unnecessary files** — datasets, model weights, solver DB, logs,
  node_modules, target/, .venv all excluded; repo is small.
- [x] **Sources credited** — solver fork, base model, baselines, APIs, libraries,
  prior work all cited in README + `docs/RESEARCH_DIRECTIONS.md`.
- [x] **AI usage disclosed** — dedicated README section; honest about what AI did
  and did not do.
- [x] **Limitations & failure analysis** — offline/online gap documented honestly
  as the central finding.

## Final steps (manual)
- [ ] **Video recorded** — follow `docs/video_script.md` (≤ 5 min).
- [ ] **GitHub link ready** — push this repo; confirm it renders and clones clean.
- [ ] **Double-check `docs/` for any private cluster paths** you don't want public
  (they're development artifacts; redact if needed).
- [ ] **Confirm HF Hub model/dataset visibility** matches what the README implies
  (public vs private during grading).
