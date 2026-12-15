from pydantic import BaseModel, Field


class StrategyMetrics(BaseModel):
    strategy: str
    split: str
    total_queries: int = Field(ge=0)
    passed_queries: int = Field(ge=0)
    pass_rate: float | None
    total_cost_usd: float | None
    cost_per_passed_query_usd: float | None
    cost_savings_pct: float | None
    quality_retention_pct: float | None


class RoutingComparison(BaseModel):
    run_id: str
    judge_model: str
    baseline_model: str
    cheap_model: str
    self_judged_models: list[str]
    compared_queries: int = Field(ge=0)
    skipped_queries: list[str]
    metrics: list[StrategyMetrics]