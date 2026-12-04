from typing import Literal
from pydantic import BaseModel, Field


class Customer(BaseModel):
    tenure: int = Field(ge=0, le=120)
    monthly_charges: float = Field(ge=0, le=300)
    tickets_90d: int = Field(ge=0, le=30)
    usage_score: float = Field(ge=0, le=100)
    late_payments: int = Field(ge=0, le=24)
    contract: Literal["month-to-month", "one-year", "two-year"]
    internet_service: Literal["dsl", "fiber", "none"]
    autopay: Literal[0, 1]
