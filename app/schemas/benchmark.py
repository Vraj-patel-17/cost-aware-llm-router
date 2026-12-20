from typing import Literal

from pydantic import BaseModel, Field

Difficulty = Literal["easy", "medium", "hard"]
Split = Literal["dev", "test"]


class BenchmarkQuery(BaseModel):
    id: str = Field(min_length=1)
    category: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    evaluation_criteria: list[str] = Field(min_length=1)
    difficulty: Difficulty = "medium"
    split: Split = "dev"