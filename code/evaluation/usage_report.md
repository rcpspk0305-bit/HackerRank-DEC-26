# Token Usage and Cost Analysis (Scored 500 Run)

- **Requests processed:** 500
- **Total model calls:** 1855
- **Total input tokens:** 8,851,914
- **Total output tokens (incl. thinking):** 2,459,385
- **Total tokens:** 11,311,299
- **Average tokens per request:** 22,622.6
- **Estimated total cost (USD):** $0.248893
- **Estimated cost per request (USD):** $0.000498

## Pricing Assumptions

- `sarvam-prism`: INR 4.00 / 1M input tokens, INR 0 / 1M output tokens (converted at fixed 1 USD = 85.00 INR -> $0.047059 / 1M input tokens).
- `gemini-3.8-flash` (Paid): $0.75 / 1M input tokens, $3.75 / 1M output tokens (incl. thinking).
- `gemini-3.5-flash-lite` (Paid): $0.30 / 1M input tokens, $2.50 / 1M output tokens (incl. thinking).
- `OpenRouter (:free)` (`meta/muse-ember-1.1:free`, `nvidia/nemotron-3.5-super-vl:free`, `nvidia/nemotron-3-ultra-550b-a55b:free`, `google/gemma-4-31b-it:free`, `openrouter/free`): $0.00 / 1M input and output tokens.
- `Google GenAI (Free Tier)` (prior cached/free-tier calls): $0.00 / 1M input and output tokens.

## Per-Model Breakdown

| Provider | Model | Calls | Input Tokens | Cached Input Tokens | Output Tokens | Thinking Tokens | Total Tokens | Avg Latency (ms) | Total Latency (s) | Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Google GenAI | `gemini-3.5-flash-lite` | 12 | 73,112 | 0 | 8,234 | 21,675 | 103,021 | 5,859.5 | 70.31 | $0.096706 |
| Google GenAI | `gemini-3.8-flash` | 9 | 44,965 | 9,477 | 5,893 | 17,063 | 67,921 | 28,789.8 | 259.11 | $0.119809 |
| Google GenAI (Free Tier) | `gemini-3-flash-preview` | 6 | 8,360 | 0 | 1,943 | 6,636 | 16,939 | 6,677.9 | 40.07 | $0.000000 |
| Google GenAI (Free Tier) | `gemini-3.1-flash-lite` | 509 | 3,436,884 | 540,865 | 350,458 | 387,473 | 4,174,815 | 5,322.2 | 2,708.99 | $0.000000 |
| Google GenAI (Free Tier) | `gemini-3.5-flash` | 22 | 129,983 | 7,635 | 16,168 | 45,583 | 191,734 | 28,972.0 | 637.38 | $0.000000 |
| Google GenAI (Free Tier) | `gemini-3.5-flash-lite` | 627 | 3,690,485 | 459,241 | 416,985 | 985,248 | 5,092,718 | 5,311.6 | 3,330.38 | $0.000000 |
| Google GenAI (Free Tier) | `gemini-3.8-flash` | 16 | 68,933 | 18,374 | 9,394 | 29,390 | 107,717 | 37,522.1 | 600.35 | $0.000000 |
| Google GenAI (Free Tier) | `gemini-4-hydrogen` | 5 | 44,194 | 3,836 | 5,194 | 8,544 | 57,932 | 16,130.6 | 80.65 | $0.000000 |
| Google GenAI (Free Tier) | `gemma-4-26b-a4b-it` | 15 | 47,389 | 8,483 | 1,674 | 8,312 | 57,375 | 15,283.0 | 229.24 | $0.000000 |
| Google GenAI (Free Tier) | `gemma-4-31b-it` | 7 | 21,823 | 2,029 | 270 | 3,246 | 25,339 | 44,984.4 | 314.89 | $0.000000 |
| OpenRouter (Free) | `meta/muse-ember-1.1:free` | 48 | 169,588 | 63,884 | 23,754 | 37,368 | 230,710 | 11,641.0 | 558.77 | $0.000000 |
| OpenRouter (Free) | `nvidia/nemotron-3-ultra-550b-a55b:free` | 79 | 428,160 | 70,144 | 34,992 | 33,888 | 497,040 | 19,605.0 | 1,548.79 | $0.000000 |
| Sarvam AI (Decisions) | `sarvam-prism` | 500 | 688,038 | 0 | 0 | 0 | 688,038 | 171.5 | 85.75 | $0.032378 |
