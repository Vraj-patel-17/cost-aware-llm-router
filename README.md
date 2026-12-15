# Cost-Aware LLM Router

![CI](https://github.com/Vraj-patel-17/cost-aware-llm-router/actions/workflows/ci.yml/badge.svg)

A system that routes queries to cost-effective language models while maintaining an acceptable level of response quality.

## Problem

Using the most powerful language model for every request can increase inference costs unnecessarily. Many queries can potentially be handled by cheaper models.

This project explores whether intelligent model selection can reduce inference costs without significantly compromising answer quality.

## Project Goals

* Integrate multiple language models through a common interface.
* Establish an always-use-the-strongest-model baseline.
* Develop routing strategies based on query characteristics.
* Measure inference costs, response quality, and latency.
* Compare routing strategies using a reproducible evaluation dataset.
* Evaluate the trade-off between cost savings and answer quality.

## Technology Stack

* **Language:** Python 3.14
* **API:** FastAPI
* **Validation:** Pydantic
* **LLM integration:** LiteLLM
* **Configuration:** Pydantic Settings
* **Persistence:** SQLAlchemy with SQLite
* **Testing:** pytest, pytest-asyncio
* **CI:** GitHub Actions
* **Dependency management:** uv

Planned technologies include scikit-learn for learned routing and Streamlit for benchmark visualization.

## Current Implementation

* FastAPI application with health-check, model-generation, analytics, and benchmark endpoints.
* Centralized configuration using Pydantic Settings.
* Configurable model registry mapping supported model IDs to providers and API keys.
* Asynchronous model execution through LiteLLM, with a configurable per-request timeout.
* Gemini and Groq integrations verified through real API calls.
* Normalized model responses containing generated text, provider, token usage, latency, and estimated inference cost.
* Provider-independent cost estimation using configured input and output token prices.
* SQLite persistence for model usage records (live requests, stored benchmark generations, and judge calls), including model, provider, token usage, latency, estimated cost, and timestamp.
* Aggregate usage analytics through `GET /analytics/summary`.
* Per-model usage analytics through `GET /analytics/models`.
* A benchmark dataset containing 40 queries across four categories (simple, reasoning, coding, and information extraction). Each query has a difficulty label (easy, medium, hard) and a dev/test split, so routers can be built on `dev` queries and reported on held-out `test` queries.
* Concurrent benchmark execution with a configurable concurrency limit and support for running selected models against the same query dataset.
* Persisted benchmark runs: each run stores its models, a fingerprint of the dataset, and every generated result in SQLite, so results can be re-analyzed without new API calls.
* Quality evaluation of stored runs through `POST /benchmark/runs/{run_id}/evaluate`. Evaluations are stored per judge model, responses already judged by the current judge are skipped, and a run cannot be evaluated if the dataset has changed since it was created.
* A per-model run comparison through `GET /benchmark/runs/{run_id}/comparison` reporting success rate, latency, generation cost, pass rate, average judge score, cost per passed query, and whether a model judged itself.
* An offline routing comparison through `GET /benchmark/runs/{run_id}/routing`. It replays a stored, judged run under four strategies (always-strongest baseline, always-cheapest, rule-based, and an oracle) without any new API calls, and reports pass rate, cost, cost savings, and quality retention against the baseline for the `dev` split, the `test` split, and all queries.
* A rule-based router that chooses between a cheap and a strong model using only the prompt text (length and keywords), so it can later run on live traffic.
* Stateless benchmark analysis and evaluation endpoints for ad-hoc use (`/benchmark/run`, `/benchmark/analyze`, `/benchmark/evaluate`, `/benchmark/evaluate-all`).
* LLM-as-judge quality evaluation using evaluation criteria defined for each benchmark query.
* A configurable judge model. The candidate model's name is never shown to the judge, and the judge model, token usage, and estimated cost are recorded on every evaluation.
* Structured evaluation results containing quality scores, pass/fail outcomes, criterion-level assessments, and explanations.
* Automated tests covering API behavior, model registration, cost calculations, usage persistence, analytics aggregation, benchmark execution and concurrency, run persistence, comparison, routing comparison, quality evaluation, and provider timeouts.
* Mocked provider tests that do not require live LLM API calls.
* A GitHub Actions workflow that runs the test suite on every push to `main` and on pull requests.

## Current Limitations

* Routing is evaluated offline by replaying stored benchmark results. No live endpoint routes incoming requests to a model automatically yet.
* The routing comparison covers one cheap and one strong model per call, and only queries that both models generated and the judge evaluated.
* The rule-based router's length threshold and keywords are untuned starting values. Tune them on `dev` only, then report on `test`.
* Only Gemini and Groq integrations have been verified against real APIs.
* Configured token prices are estimates and must be rechecked when provider pricing changes.
* Estimated costs may differ from actual charges because of free-tier allowances, discounts, provider-specific billing rules, and how each provider counts reasoning tokens.
* Usage records and benchmark runs are stored locally in SQLite. Schema changes to existing tables will need migrations (for example Alembic); new tables are created automatically on startup.
* The benchmark dataset contains 40 queries (16 held out as `test`), which is still too small for strong general conclusions about model quality. Difficulty labels are a-priori estimates and should be recalibrated from measured pass rates.
* Quality evaluation relies on an LLM judge. Its scores may be subjective or inconsistent and should not be treated as ground truth. Several criteria (sentence counts, JSON shape, exact values) could be checked programmatically instead.
* By default the judge is the Gemini model, which is also a benchmark candidate, so scores for that model may be inflated. Set `JUDGE_MODEL` to a model that is not being benchmarked. The comparison endpoints flag self-judged models.
* Benchmark generations and judge calls made through `/benchmark/runs` are written to the usage table alongside live `/generate` traffic, so `/analytics` mixes the two. The stateless `/benchmark/run` endpoint does not log usage. Separating traffic by source needs a new column and therefore a migration.
* A benchmark run executes inside a single HTTP request, which will become slow as the dataset grows.
* The API has no authentication or rate limiting and should not be exposed publicly.
* Response caching, automatic fallback and retries, a learned routing strategy, and a Streamlit dashboard have not yet been implemented.

## Evaluation Plan

### Evaluation Strategy

The project aims to compare cost-aware routing against an always-use-the-strongest-model baseline.

The current benchmark dataset contains 40 queries distributed across four categories:

* **Simple:** Straightforward questions.
* **Reasoning:** Questions requiring logical reasoning.
* **Coding:** Programming-related tasks.
* **Extraction:** Tasks that extract specific information from supplied text.

Each query includes evaluation criteria used to assess generated responses, a difficulty label, and a `dev` or `test` split.

### Evaluation Workflow

1. **Generate and store:** Run selected models against the benchmark queries with `POST /benchmark/runs`.
2. **Evaluate quality:** Judge the stored responses with `POST /benchmark/runs/{run_id}/evaluate`. Re-running it resumes where it left off; add `?force=true` to re-judge everything.
3. **Compare:** Use `GET /benchmark/runs/{run_id}/comparison` to see cost, latency, and quality per model.
4. **Compare routing strategies:** Use `GET /benchmark/runs/{run_id}/routing` to replay the run under the baseline, cheapest, rule-based, and oracle strategies. Adjust the router using the `dev` rows only, then read the `test` rows once.
5. **Inspect:** Use `GET /benchmark/runs` and `GET /benchmark/runs/{run_id}` to list runs and view stored responses.

The stateless endpoints (`/benchmark/run`, `/benchmark/analyze`, `/benchmark/evaluate`, `/benchmark/evaluate-all`) remain available for ad-hoc experiments that should not be stored.

### Routing Strategies

| Strategy           | Behavior                                                                                 |
| ------------------ | ---------------------------------------------------------------------------------------- |
| `always_strongest` | Sends every query to the strong model. This is the baseline.                             |
| `always_cheapest`  | Sends every query to the cheap model. This is the quality floor.                         |
| `rule_based`       | Sends long prompts, or prompts containing certain keywords, to the strong model.         |
| `oracle`           | Picks the cheaper passing model for each query. This is an upper bound on savings, not a deployable router. |

### Key Metrics

* **Response quality:** LLM-judge scores and criterion-level pass/fail results.
* **Success rate:** Percentage of benchmark generations completed successfully.
* **Inference cost:** Estimated generation cost per request and across the benchmark.
* **Cost per passed query:** Generation cost divided by the number of responses that passed evaluation.
* **Judge cost:** Estimated evaluation cost per response, tracked separately from generation cost.
* **Latency:** Time required to generate responses.
* **Cost savings:** Reduction in estimated costs relative to the baseline.
* **Quality retention:** Passed queries as a percentage of the baseline's passed queries.

The 40-query dataset is a development benchmark, not sufficient evidence of general model performance.

## Project Status

**Current phase:** Routing evaluation.

The project supports concurrent model execution, estimated cost calculation, SQLite usage logging, usage analytics, persisted benchmark runs, resumable quality evaluation with a configurable judge, per-model run comparison, and an offline comparison of routing strategies against the strongest-model baseline.

The next major milestone is to run the routing comparison on a judged run with a judge that is not a benchmark candidate, tune the rule-based router on `dev`, and report cost savings and quality retention on `test`.

## Roadmap

* [x] FastAPI foundation and health endpoint
* [x] Multi-provider execution through LiteLLM
* [x] Configurable model registry
* [x] Token usage and estimated cost calculation
* [x] SQLite usage logging
* [x] Aggregate and per-model usage analytics
* [x] Initial benchmark dataset
* [x] Benchmark execution and result analysis
* [x] LLM-as-judge quality evaluation
* [x] Batch benchmark evaluation
* [x] Concurrent benchmark execution with request timeouts
* [x] Track evaluator token usage and costs separately
* [x] Persist benchmark runs and evaluation results
* [x] Per-model run comparison
* [x] Continuous integration (tests on every push and pull request)
* [x] Establish an always-use-the-strongest-model baseline
* [x] Compute an oracle router (cheapest passing model per query) as a savings ceiling
* [x] Implement rule-based cost-aware routing (offline replay)
* [ ] Use a judge model that is not a benchmark candidate
* [ ] Expand and validate the benchmark dataset (harder prompts, recalibrated difficulty labels)
* [ ] Score objective criteria programmatically and calibrate the judge against human grading
* [ ] Compare routing strategies against the baseline on a judged run and report results
* [ ] Serve the router on live requests
* [ ] Evaluate a learned routing strategy
* [ ] Add authentication and rate limiting
* [ ] Add response caching, retries, and fallback handling
* [ ] Build a Streamlit analytics dashboard
* [ ] Improve deployment (containerization and hosting)

## API Endpoints

| Method | Endpoint                               | Purpose                                                         |
| ------ | -------------------------------------- | --------------------------------------------------------------- |
| GET    | `/health`                              | Check API health                                                |
| POST   | `/generate`                            | Generate a response using a configured model                    |
| GET    | `/analytics/summary`                   | Retrieve aggregate usage metrics                                |
| GET    | `/analytics/models`                    | Retrieve usage metrics grouped by model                         |
| POST   | `/benchmark/runs`                      | Run the benchmark with selected models and store the run        |
| GET    | `/benchmark/runs`                      | List stored benchmark runs                                      |
| GET    | `/benchmark/runs/{run_id}`             | Retrieve a stored run with its results                          |
| POST   | `/benchmark/runs/{run_id}/evaluate`    | Judge the stored results of a run (resumable)                   |
| GET    | `/benchmark/runs/{run_id}/comparison`  | Compare models in a run on cost, latency, and quality           |
| GET    | `/benchmark/runs/{run_id}/routing`     | Replay a run under routing strategies and compare to the baseline |
| POST   | `/benchmark/run`                       | Generate benchmark responses without storing them               |
| POST   | `/benchmark/analyze`                   | Calculate aggregate and category-level benchmark metrics        |
| POST   | `/benchmark/evaluate`                  | Evaluate one generated response against its criteria            |
| POST   | `/benchmark/evaluate-all`              | Evaluate multiple previously generated results in one request   |

### Example Requests

Generate a response:

```bash
curl -X POST http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"model": "groq/openai/gpt-oss-120b", "prompt": "Explain what an API is in one sentence."}'
```

Create a stored benchmark run:

```bash
curl -X POST http://127.0.0.1:8000/benchmark/runs \
  -H "Content-Type: application/json" \
  -d '{"model_names": ["gemini/gemini-3.5-flash-lite", "groq/openai/gpt-oss-120b"]}'
```

Evaluate the run and compare the models (replace `<run_id>` with the `run_id` returned above):

```bash
RUN_ID=<run_id>
curl -X POST http://127.0.0.1:8000/benchmark/runs/$RUN_ID/evaluate
curl http://127.0.0.1:8000/benchmark/runs/$RUN_ID/comparison
```

Compare routing strategies on the same run (`min_words` is optional):

```bash
curl "http://127.0.0.1:8000/benchmark/runs/$RUN_ID/routing?cheap_model=gemini/gemini-3.5-flash-lite&strong_model=groq/openai/gpt-oss-120b&min_words=40"
```

## Configuration

Settings are read from environment variables or a `.env` file (see `.env.example`).

| Variable                  | Default                          | Purpose                                                              |
| ------------------------- | -------------------------------- | -------------------------------------------------------------------- |
| `GEMINI_API_KEY`          | none                             | API key for Gemini models                                            |
| `GROQ_API_KEY`            | none                             | API key for Groq models                                              |
| `GEMINI_MODEL`            | `gemini/gemini-3.5-flash-lite`   | Gemini model ID                                                      |
| `GROQ_MODEL`              | `groq/openai/gpt-oss-120b`       | Groq model ID                                                        |
| `JUDGE_MODEL`             | falls back to `GEMINI_MODEL`     | Model used as the LLM judge. Prefer one that is not being benchmarked |
| `DATABASE_URL`            | `sqlite:///./router.db`          | Database used for usage records and benchmark runs                   |
| `REQUEST_TIMEOUT_SECONDS` | `60`                             | Timeout for each provider request                                    |
| `BENCHMARK_CONCURRENCY`   | `4`                              | Maximum concurrent provider calls during benchmarks and evaluation   |

If `JUDGE_MODEL` is a model other than the two defaults, the provider is taken from its ID prefix (for example `gemini/...` or `groq/...`). Add its token prices to `app/core/model_pricing.py` to track judge cost.

## Project Structure

```text
.github/
└── workflows/
    └── ci.yml

app/
├── core/
│   ├── config.py
│   ├── database.py
│   ├── dependencies.py
│   ├── model_pricing.py
│   └── model_registry.py
├── models/
│   ├── usage_log.py
│   └── benchmark_run.py
├── providers/
│   └── litellm_provider.py
├── routers/
│   ├── health.py
│   ├── generate.py
│   ├── analytics.py
│   ├── benchmark.py
│   └── benchmark_runs.py
├── schemas/
│   ├── llm.py
│   ├── analytics.py
│   ├── model_analytics.py
│   ├── benchmark.py
│   ├── benchmark_result.py
│   ├── benchmark_analysis.py
│   ├── benchmark_evaluation.py
│   ├── benchmark_evaluation_run.py
│   ├── benchmark_run.py
│   └── routing.py
├── services/
│   ├── model_service.py
│   ├── cost_service.py
│   ├── usage_service.py
│   ├── analytics_service.py
│   ├── benchmark_service.py
│   ├── benchmark_runner.py
│   ├── benchmark_analysis_service.py
│   ├── benchmark_evaluation_service.py
│   ├── benchmark_evaluation_run_service.py
│   ├── benchmark_run_service.py
│   ├── benchmark_comparison_service.py
│   ├── benchmark_usage.py
│   ├── routing_strategies.py
│   └── routing_comparison_service.py
└── main.py

data/
└── benchmark_queries.json

scripts/
├── smoke_test_gemini.py
└── smoke_test_groq.py

tests/
├── test_main.py
├── test_schemas.py
├── test_config.py
├── test_litellm_provider.py
├── test_litellm_provider_timeout.py
├── test_model_service.py
├── test_model_registry.py
├── test_cost_service.py
├── test_usage_service.py
├── test_analytics_service.py
├── test_benchmark_dataset.py
├── test_benchmark_runner.py
├── test_benchmark_analysis_service.py
├── test_benchmark_evaluation.py
├── test_benchmark_evaluation_service.py
├── test_benchmark_evaluation_judge.py
├── test_benchmark_evaluation_run_service.py
├── test_benchmark_run_service.py
├── test_benchmark_comparison_service.py
├── test_benchmark_runs_api.py
├── test_benchmark_usage_logging.py
├── test_concurrency.py
├── test_routing_comparison_service.py
└── test_routes.py

pyproject.toml
uv.lock
.python-version
.env.example
.gitignore
README.md
```

## Getting Started

### Prerequisites

* Python compatible with the version specified in `.python-version`
* [uv](https://docs.astral.sh/uv/)
* API keys for the providers you want to use (Gemini and/or Groq)

### Install Dependencies

Clone the repository, navigate to its root directory, and sync the dependencies:

```bash
uv sync
```

### Configure Environment

Copy the example environment file and add your API keys:

```bash
cp .env.example .env
```

### Run the API

```bash
uv run uvicorn app.main:app --reload
```

Interactive API documentation is available at `http://127.0.0.1:8000/docs` and the health check at `http://127.0.0.1:8000/health`.

### Run Tests

```bash
uv run pytest
```

Tests mock all provider calls and do not require API keys.

### Verify Provider Connectivity

These scripts make real API calls and require valid keys in `.env`:

```bash
uv run python -m scripts.smoke_test_gemini
uv run python -m scripts.smoke_test_groq
```