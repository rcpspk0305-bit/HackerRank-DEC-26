# Marketing Allocation Agent & Evaluator

## Setup

```bash
pip install -r code/requirements.txt
```

Set environment variables (for example in `.env` at repo root; do not commit `.env` or include it in `code.zip`):
- `GEMINI_API_KEY`: Google GenAI API key for AI Studio Free Tier models (`gemini-3.5-flash-lite`, `gemini-3.5-flash`, `gemini-3.1-flash-lite`, `gemini-3-flash-preview`, `gemini-3.6-flash`, `gemma-4-26b-a4b-it`).
- `OPENROUTER_API_KEY`: OpenRouter API key for `:free` tool-calling & multimodal models (`meta/muse-ember-1.1:free`, `nvidia/nemotron-3.5-super-vl:free`, `nvidia/nemotron-3-ultra-550b-a55b:free`, `google/gemma-4-31b-it:free`, `openrouter/free`). At least one of `GEMINI_API_KEY` or `OPENROUTER_API_KEY` is required.
- `SARVAM_API_KEY`: optional; enables System 1 gating and trace judging via `sarvam-prism` (`https://api.sarvam.ai/v2/systemone`) with automatic fallback to `gemini-decision-1`.

## Reproduce Outputs

Run the full scored dataset (pre-warms all 88 `dataset/media/` assets once into `code/.media_cache.json`, checkpoints each verified trace to `code/evaluation/traces/<case_id>.json`, skips already-verified cases on restart unless `--force` is passed, and rebuilds `output.csv` + `code/evaluation/usage_report.md`):

```bash
python code/main.py
```

Run the deterministic unit tests:

```bash
pytest -v code/tests/test_deterministic.py
```

Run and benchmark on the 37 sample cases:

```bash
python code/main.py --sample
python code/evaluation/main.py --sample
```

Run the evaluator on the full scored run (combines deterministic `verifier.py` checks with `sarvam-prism` trace judging, escalating borderline `0.35 < p < 0.85` verdicts to `gemini-4-neon`, and writes `PASS` / `WARN` / `FAIL` verdicts to `code/evaluation/evaluation.md`):

```bash
python code/evaluation/main.py
```

## Architecture & Reproducibility Notes

1. **Deterministic Evidence & Cutoff Engine (`data_tools.py`)**: Reads all 8 SQLite DBs in read-only mode, filters strictly by `reported_on <= as_of` and `effective_on <= as_of` for active caps, resolves multi-row revisions by latest `reported_on`, pools multi-delivery `(scope_id, ad_id)` pairs and A/B test arms, and retains `ad_limits.reason` verbatim.
2. **System 1 Skill Router & Decision Gate (`decision_gate.py`)**: Sends 1 bundled Decisions API call per `case_id` (`sarvam-prism`, falling back to `gemini-decision-1`) with exponential backoff retries (up to 4 retries on HTTP 429 / 503) using raw calibrated probabilities (`noul` / `probabilities[choice]`) to route modular skills (`budget_allocation`, `creative_audit`, `experiment_design`), score holdback/isolation/comparability, and detect borderline cases (`0.35 < p < 0.85`).
3. **Modular Domain Skills (`code/skills/`)**: Exports focused skill instructions and typed tools (`get_brief`, `query_case_metrics`, `inspect_creative_media`, `get_ab_and_peer_context`, `verify_candidate_plan`) without leaking pre-computed allocations.
4. **Upfront 88-File Multimodal Cache (`media_tools.py`)**: Pre-warms raw `.jpg` and `.mp4` (with audio and multi-slide carousel aggregation) across all 88 unique files in `dataset/media/` once before the 500-case loop starts and caches extractions + pre-warm token usage in `code/.media_cache.json`.
5. **Native Tool-Calling Agent, Resume & Closed-Loop Verifier (`agent.py`, `verifier.py`, `retry_utils.py`)**: Runs multi-turn `google-genai` tool calling on `gemini-4-hydrogen` (`thinking_level="medium"` when Prism `p >= 0.85`, omitting unsupported Gemini 4 sampling overrides and retrying HTTP 429 / 503 up to 4 times with exponential backoff), escalating to `gemini-4-neon` (`thinking_level="high"`) only on borderline Prism probability or failed verification retries, and resuming cleanly from verified `code/evaluation/traces/<case_id>.json` checkpoints.
6. **Hybrid Trace Evaluator (`evaluation/main.py`)**: Audits every scored case with deterministic `verifier.py` constraints plus `sarvam-prism` trace judging, escalating only borderline `0.35 < p < 0.85` verdicts to `gemini-4-neon` (`thinking_level="high"`).
