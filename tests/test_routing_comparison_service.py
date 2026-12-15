import pytest

from app.schemas.benchmark import BenchmarkQuery
from app.schemas.benchmark_evaluation import (
    BenchmarkEvaluation,
    CriterionEvaluation,
)
from app.schemas.benchmark_result import BenchmarkResult
from app.services.routing_comparison_service import (
    RoutingComparisonService,
)
from app.services.routing_strategies import RuleBasedStrategy

CHEAP = "cheap/model"
STRONG = "strong/model"


def make_query(query_id: str, split: str, prompt: str) -> BenchmarkQuery:
    return BenchmarkQuery(
        id=query_id,
        category="simple",
        prompt=prompt,
        evaluation_criteria=["Criterion"],
        split=split,
    )


def make_result(query_id: str, model: str, cost: float) -> BenchmarkResult:
    return BenchmarkResult(
        query_id=query_id,
        category="simple",
        model=model,
        response_text="answer",
        estimated_cost_usd=cost,
        success=True,
    )


def make_evaluation(
    query_id: str,
    model: str,
    passed: bool,
) -> BenchmarkEvaluation:
    return BenchmarkEvaluation(
        query_id=query_id,
        model=model,
        score=5 if passed else 2,
        passed=passed,
        reasoning="Reasoning.",
        criteria_evaluations=[
            CriterionEvaluation(
                criterion="Criterion",
                passed=passed,
                explanation="Explanation.",
            )
        ],
        judge_model="judge/x",
    )


def find(comparison, strategy: str, split: str):
    return next(
        item
        for item in comparison.metrics
        if item.strategy == strategy and item.split == split
    )


@pytest.fixture
def scenario():
    queries = [
        make_query("q1", "dev", "What is DNS?"),
        make_query("q2", "dev", "Write a function that sorts a list."),
        make_query("q3", "test", "What is HTTP?"),
    ]
    results = [
        make_result("q1", CHEAP, 1.0),
        make_result("q2", CHEAP, 1.0),
        make_result("q3", CHEAP, 1.0),
        make_result("q1", STRONG, 4.0),
        make_result("q2", STRONG, 4.0),
        make_result("q3", STRONG, 4.0),
    ]
    evaluations = [
        make_evaluation("q1", CHEAP, True),
        make_evaluation("q2", CHEAP, False),
        make_evaluation("q3", CHEAP, True),
        make_evaluation("q1", STRONG, True),
        make_evaluation("q2", STRONG, True),
        make_evaluation("q3", STRONG, True),
    ]

    return queries, results, evaluations


def compare(scenario, **overrides):
    queries, results, evaluations = scenario

    arguments = {
        "run_id": "run-1",
        "judge_model": "judge/x",
        "queries": queries,
        "results": results,
        "evaluations": evaluations,
        "cheap_model": CHEAP,
        "strong_model": STRONG,
    }
    arguments.update(overrides)

    return RoutingComparisonService().compare(**arguments)


def test_compare_reports_each_strategy_over_all_queries(scenario):
    comparison = compare(scenario)

    baseline = find(comparison, "always_strongest", "all")
    cheapest = find(comparison, "always_cheapest", "all")
    rule = find(comparison, "rule_based", "all")
    oracle = find(comparison, "oracle", "all")

    assert comparison.compared_queries == 3
    assert comparison.skipped_queries == []

    assert baseline.passed_queries == 3
    assert baseline.total_cost_usd == pytest.approx(12.0)
    assert baseline.cost_savings_pct == pytest.approx(0.0)
    assert baseline.quality_retention_pct == pytest.approx(100.0)

    assert cheapest.passed_queries == 2
    assert cheapest.total_cost_usd == pytest.approx(3.0)
    assert cheapest.cost_savings_pct == pytest.approx(75.0)
    assert cheapest.quality_retention_pct == pytest.approx(200 / 3)

    # q2 contains "function", so the rule sends it to the strong model.
    assert rule.passed_queries == 3
    assert rule.total_cost_usd == pytest.approx(6.0)
    assert rule.cost_savings_pct == pytest.approx(50.0)
    assert rule.quality_retention_pct == pytest.approx(100.0)
    assert rule.cost_per_passed_query_usd == pytest.approx(2.0)

    assert oracle.passed_queries == 3
    assert oracle.total_cost_usd == pytest.approx(6.0)


def test_compare_reports_metrics_per_split(scenario):
    comparison = compare(scenario)

    dev_baseline = find(comparison, "always_strongest", "dev")
    dev_rule = find(comparison, "rule_based", "dev")
    test_rule = find(comparison, "rule_based", "test")

    assert dev_baseline.total_queries == 2
    assert dev_baseline.total_cost_usd == pytest.approx(8.0)
    assert dev_rule.total_cost_usd == pytest.approx(5.0)
    assert dev_rule.cost_savings_pct == pytest.approx(37.5)

    assert test_rule.total_queries == 1
    assert test_rule.total_cost_usd == pytest.approx(1.0)
    assert test_rule.cost_savings_pct == pytest.approx(75.0)


def test_compare_skips_queries_missing_an_evaluation(scenario):
    queries, results, evaluations = scenario
    evaluations = [
        evaluation
        for evaluation in evaluations
        if not (evaluation.query_id == "q3" and evaluation.model == STRONG)
    ]

    comparison = compare((queries, results, evaluations))

    assert comparison.compared_queries == 2
    assert comparison.skipped_queries == ["q3"]
    assert find(comparison, "always_strongest", "test").total_queries == 0
    assert find(comparison, "always_strongest", "test").pass_rate is None


def test_oracle_falls_back_to_strong_model_when_nothing_passes():
    queries = [make_query("q1", "dev", "What is DNS?")]
    results = [
        make_result("q1", CHEAP, 1.0),
        make_result("q1", STRONG, 4.0),
    ]
    evaluations = [
        make_evaluation("q1", CHEAP, False),
        make_evaluation("q1", STRONG, False),
    ]

    comparison = compare((queries, results, evaluations))
    oracle = find(comparison, "oracle", "all")

    assert oracle.passed_queries == 0
    assert oracle.total_cost_usd == pytest.approx(4.0)
    assert oracle.quality_retention_pct is None


def test_compare_flags_self_judged_models(scenario):
    comparison = compare(scenario, judge_model=CHEAP)

    assert comparison.self_judged_models == [CHEAP]


def test_compare_rejects_identical_models(scenario):
    with pytest.raises(ValueError, match="must be different"):
        compare(scenario, cheap_model=STRONG)


def test_rule_based_routes_long_prompts_to_strong_model():
    strategy = RuleBasedStrategy(
        cheap_model=CHEAP,
        strong_model=STRONG,
        min_words=5,
        keywords=(),
    )

    short = make_query("q1", "dev", "What is DNS?")
    long = make_query("q2", "dev", "Explain in detail how DNS resolution works")

    assert strategy.choose(short) == CHEAP
    assert strategy.choose(long) == STRONG