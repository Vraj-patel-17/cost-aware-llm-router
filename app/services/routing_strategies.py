from typing import Protocol

from app.schemas.benchmark import BenchmarkQuery

DEFAULT_MIN_WORDS = 40

DEFAULT_STRONG_KEYWORDS = (
    "write a",
    "function",
    "algorithm",
    "calculate",
    "probability",
    "show your",
    "step by step",
    "prove",
)


class RoutingStrategy(Protocol):
    name: str

    def choose(self, query: BenchmarkQuery) -> str: ...


class AlwaysModelStrategy:
    def __init__(self, model: str, name: str) -> None:
        self.model = model
        self.name = name

    def choose(self, query: BenchmarkQuery) -> str:
        return self.model


class RuleBasedStrategy:
    name = "rule_based"

    def __init__(
        self,
        cheap_model: str,
        strong_model: str,
        min_words: int = DEFAULT_MIN_WORDS,
        keywords: tuple[str, ...] = DEFAULT_STRONG_KEYWORDS,
    ) -> None:
        self.cheap_model = cheap_model
        self.strong_model = strong_model
        self.min_words = min_words
        self.keywords = keywords

    def needs_strong_model(self, prompt: str) -> bool:
        lowered = prompt.lower()

        return len(prompt.split()) >= self.min_words or any(
            keyword in lowered for keyword in self.keywords
        )

    def choose(self, query: BenchmarkQuery) -> str:
        if self.needs_strong_model(query.prompt):
            return self.strong_model

        return self.cheap_model