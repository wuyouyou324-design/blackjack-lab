"""Research and simulation modules for Blackjack Lab."""

from app.research.simulator import (
    ActionEvaluation,
    DealerOutcomeProbabilities,
    MonteCarloResult,
    SpotAnalysisResult,
    analyze_spot,
    run_monte_carlo,
)
from app.research.strategy import (
    StrategyDecision,
    StrategyMatrix,
    export_strategy_matrix,
    recommend_action,
)

__all__ = [
    "ActionEvaluation",
    "DealerOutcomeProbabilities",
    "MonteCarloResult",
    "SpotAnalysisResult",
    "StrategyDecision",
    "StrategyMatrix",
    "analyze_spot",
    "export_strategy_matrix",
    "recommend_action",
    "run_monte_carlo",
]
