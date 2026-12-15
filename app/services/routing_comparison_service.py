from app.schemas.benchmark import BenchmarkQuery
from app.schemas.benchmark_evaluation import BenchmarkEvaluation
from app.schemas.benchmark_result import BenchmarkResult
from app.schemas.routing import RoutingComparison, StrategyMetrics
from app.services.routing_strategies import (
    DEFAULT_MIN_WORDS,
    AlwaysModelStrategy,
    RuleBasedStrategy,
)
Outcome = tuple[bool, float]

BASELINE = "always_strongest"
CHEAPEST = "always_cheapest"
RULE_BASED = "rule_based"
ORACLE = "oracle"

STRATEGY_ORDER = (BASELINE, CHEAPEST, RULE_BASED, ORACLE)
SPLITS = ("dev", "test", "all")


class RoutingComparisonService:
    def compare(
        self,
        run_id: str,
        judge_model: str,
        queries: list[BenchmarkQuery],
        results: list[BenchmarkResult],
        evaluations: list[BenchmarkEvaluation],
        cheap_model: str,
        strong_model: str,
        min_words: int = DEFAULT_MIN_WORDS,
    ) -> RoutingComparison:
        if cheap_model == strong_model:
            raise ValueError("Cheap and strong models must be different.")

        generated = {
            (result.query_id, result.model): result
            for result in results
            if result.success
        }
        judged = {
            (evaluation.query_id, evaluation.model): evaluation
            for evaluation in evaluations
        }

        def outcome(query_id: str, model: str) -> Outcome | None:
            result = generated.get((query_id, model))
            evaluation = judged.get((query_id, model))

            if (
                result is None
                or evaluation is None
                or result.estimated_cost_usd is None
            ):
                return None

            return evaluation.passed, result.estimated_cost_usd

        strategies = [
            AlwaysModelStrategy(strong_model, BASELINE),
            AlwaysModelStrategy(cheap_model, CHEAPEST),
            RuleBasedStrategy(
                cheap_model=cheap_model,
                strong_model=strong_model,
                min_words=min_words,
            ),
        ]

        outcomes: dict[str, dict[str, Outcome]] = {
            name: {} for name in STRATEGY_ORDER
        }
        compared: list[BenchmarkQuery] = []
        skipped: list[str] = []

        # Only queries where both models were generated and judged can be
        # replayed fairly, so every strategy is scored on the same queries.
        for query in queries:
            cheap = outcome(query.id, cheap_model)
            strong = outcome(query.id, strong_model)

            if cheap is None or strong is None:
                skipped.append(query.id)
                continue

            compared.append(query)

            for strategy in strategies:
                chosen = strategy.choose(query)
                outcomes[strategy.name][query.id] = (
                    cheap if chosen == cheap_model else strong
                )

            outcomes[ORACLE][query.id] = self._oracle(cheap, strong)

        metrics: list[StrategyMetrics] = []

        for split in SPLITS:
            query_ids = [
                query.id
                for query in compared
                if split == "all" or query.split == split
            ]
            baseline = self._totals(outcomes[BASELINE], query_ids)

            for name in STRATEGY_ORDER:
                passed, cost = self._totals(outcomes[name], query_ids)
                metrics.append(
                    self._build_metrics(
                        strategy=name,
                        split=split,
                        total=len(query_ids),
                        passed=passed,
                        cost=cost,
                        baseline=baseline,
                    )
                )

        return RoutingComparison(
            run_id=run_id,
            judge_model=judge_model,
            baseline_model=strong_model,
            cheap_model=cheap_model,
            self_judged_models=[
                model
                for model in (cheap_model, strong_model)
                if model == judge_model
            ],
            compared_queries=len(compared),
            skipped_queries=skipped,
            metrics=metrics,
        )

    @staticmethod
    def _oracle(cheap: Outcome, strong: Outcome) -> Outcome:
        passing = [item for item in (cheap, strong) if item[0]]

        if not passing:
            return strong

        return min(passing, key=lambda item: item[1])

    @staticmethod
    def _totals(
        outcomes: dict[str, Outcome],
        query_ids: list[str],
    ) -> tuple[int, float]:
        selected = [outcomes[query_id] for query_id in query_ids]

        return (
            sum(1 for passed, _ in selected if passed),
            sum(cost for _, cost in selected),
        )

    @staticmethod
    def _build_metrics(
        strategy: str,
        split: str,
        total: int,
        passed: int,
        cost: float,
        baseline: tuple[int, float],
    ) -> StrategyMetrics:
        baseline_passed, baseline_cost = baseline

        return StrategyMetrics(
            strategy=strategy,
            split=split,
            total_queries=total,
            passed_queries=passed,
            pass_rate=passed / total * 100 if total else None,
            total_cost_usd=cost if total else None,
            cost_per_passed_query_usd=cost / passed if passed else None,
            cost_savings_pct=(
                (1 - cost / baseline_cost) * 100
                if total and baseline_cost > 0
                else None
            ),
            quality_retention_pct=(
                passed / baseline_passed * 100
                if baseline_passed > 0
                else None
            ),
        )