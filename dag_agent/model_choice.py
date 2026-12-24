"""Map a task score to a model tier, and escalate to a stronger tier."""

from dag_agent.models import ModelTier

TIER_ORDER = [ModelTier.FAST, ModelTier.MEDIUM, ModelTier.STRONG]


def tier_for_score(score: int) -> ModelTier:
    if score <= 4:
        return ModelTier.FAST
    if score <= 7:
        return ModelTier.MEDIUM
    return ModelTier.STRONG


def next_stronger(tier: ModelTier) -> ModelTier | None:
    position = TIER_ORDER.index(tier)
    if position + 1 < len(TIER_ORDER):
        return TIER_ORDER[position + 1]
    return None
