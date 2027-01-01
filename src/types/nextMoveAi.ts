import type { DecisionAnalyzeResponse, DecisionDeckCount, Rank } from './blackjack';

export type ModelOutputKind = 'oracle_ev' | 'predicted_ev' | 'q_value' | 'none';

export interface HandCategoryBenchmark {
  n_states: number | null;
  oracle_agreement_rate: number | null;
  mean_regret: number | null;
  median_regret: number | null;
  p95_regret: number | null;
  high_regret_count: number | null;
}

export interface ModelBenchmarkStats {
  oracle_agreement_rate: number | null;
  mean_regret: number | null;
  median_regret: number | null;
  p95_regret: number | null;
  ci_95_low_bootstrap: number | null;
  ci_95_high_bootstrap: number | null;
  ci_95_low_t: number | null;
  ci_95_high_t: number | null;
  n_states: number | null;
  ev_mae: number | null;
  ev_rmse: number | null;
  high_regret_rate: number | null;
  hand_categories: Record<string, HandCategoryBenchmark>;
  suite_id?: string | null;
}

export interface BenchmarkSuiteInfo {
  available: boolean;
  suite_id: string | null;
  dataset_id: string | null;
  dataset_split: string | null;
  dataset_seed: number | null;
  eval_seed: number | null;
  n_states: number | null;
  exact_states: number | null;
  hybrid_states: number | null;
}

export interface NextMoveModelPrediction {
  model_id: string;
  display_name: string;
  family: string;
  family_label: string;
  model_version: string;
  status: 'ok' | 'unavailable' | 'error' | 'no_legal_action';
  error: string | null;
  predicted_action: string | null;
  legal_actions: string[];
  agrees_with_oracle: boolean | null;
  output_kind: ModelOutputKind;
  output_label_en: string;
  output_label_zh: string;
  action_outputs: Record<string, number>;
  latency_ms: number | null;
  cached: boolean;
  selection_note_en: string;
  selection_note_zh: string;
  state_meta: Record<string, unknown> | null;
  benchmark: ModelBenchmarkStats | null;
}

export interface NextMoveOracleResult {
  model_id: string;
  display_name: string;
  model_version: string;
  calculation_method: string | null;
  recommended_action: string | null;
  action_evs: Record<string, number>;
  latency_ms: number;
  legal_actions: string[];
  raw_analysis: DecisionAnalyzeResponse;
}

export interface NextMoveSharedPublicState {
  player_cards: string[];
  dealer_upcard: string;
  dealer_hole_card_hidden: boolean;
  player_total: number;
  is_soft: boolean;
  is_pair: boolean;
  is_bust: boolean;
  is_split_hand: boolean;
  hand_category: string;
  legal_actions: string[];
  num_decks: number;
  running_count: number;
  true_count: number;
  stand_on_soft_17: boolean;
  allow_double_after_split: boolean;
  dealer_peek_for_blackjack: boolean;
}

export interface NextMoveCompareRequest {
  player_cards: Rank[];
  dealer_upcard: Rank;
  is_split_hand: boolean;
  num_decks: DecisionDeckCount;
  known_removed_cards: Rank[];
  rules: {
    stand_on_soft_17: boolean;
    blackjack_payout_ratio: number;
    allow_double_after_split: boolean;
    allow_resplit: boolean;
    split_by_value: boolean;
    dealer_peek_for_blackjack: boolean;
  };
  calculation_mode: 'auto' | 'exact' | 'hybrid' | 'monte_carlo';
  num_simulations: number;
  seed: number;
}

export interface NextMoveCompareResponse {
  shared_public_state: NextMoveSharedPublicState;
  oracle: NextMoveOracleResult;
  models: NextMoveModelPrediction[];
  benchmark_suite: BenchmarkSuiteInfo;
  v2_benchmark_suite?: BenchmarkSuiteInfo;
}
