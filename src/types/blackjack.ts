export type Suit = 'Hearts' | 'Diamonds' | 'Clubs' | 'Spades';
export type Rank = 'A' | '2' | '3' | '4' | '5' | '6' | '7' | '8' | '9' | '10' | 'J' | 'Q' | 'K';
export type DealMode = 'face_up' | 'face_down';
export type GamePhase = 'not_started' | 'player_turn' | 'dealer_turn' | 'settled';
export type PlayerAction = 'hit' | 'stand' | 'double_down' | 'split';
export type HandOutcome = 'natural_blackjack' | 'win' | 'loss' | 'push' | 'bust';
export type StrategyMode = 'basic_strategy' | 'hilo_spread' | 'mimic_dealer' | 'never_bust';
export type AIType = 'basic_strategy' | 'ev_maximizer' | 'random';
export type SeatAgentType = 'human' | AIType;
export type TablePlayMode = 'solo' | 'dual' | 'player_vs_ai' | 'ai_vs_ai';

export interface CardView {
  hidden: boolean;
  rank: Rank | null;
  suit: Suit | null;
}

export interface HandSettlement {
  outcome: HandOutcome;
  bet: number;
  payout: number;
  net_profit: number;
}

export interface PublicHandView {
  cards: CardView[];
  bet: number;
  is_split_hand: boolean;
  is_split_aces: boolean;
  is_doubled: boolean;
  is_stood: boolean;
  total: number | null;
  is_soft: boolean | null;
  is_bust: boolean | null;
  is_natural_blackjack: boolean | null;
  settlement: HandSettlement | null;
}

export interface PublicPlayerView {
  player_id: string;
  hands: PublicHandView[];
}

export interface PublicDealerView {
  cards: CardView[];
  hole_card_revealed: boolean;
  visible_total: number;
  total: number | null;
  is_soft: boolean | null;
  is_bust: boolean | null;
  is_natural_blackjack: boolean | null;
}

export interface PublicGameState {
  phase: GamePhase;
  deal_mode: DealMode;
  viewer_id: string | null;
  active_player_id: string | null;
  active_hand_index: number | null;
  players: PublicPlayerView[];
  dealer: PublicDealerView;
  deck_remaining: number;
  num_decks: number;
  needs_reshuffle: boolean;
  running_count: number;
  true_count: number;
}

export interface StrategyAdvice {
  recommended_action: PlayerAction;
  ideal_action: PlayerAction;
  hand_category: string;
  player_key: string;
  dealer_upcard: string;
  rationale: string;
}

export interface StrategyAdviceRequest {
  player_ranks: Rank[];
  dealer_upcard: Rank;
  stand_on_soft_17: boolean;
  allow_double_after_split: boolean;
  is_split_hand: boolean;
}

export interface DecisionFeedback {
  chosen_action: PlayerAction;
  recommended_action: PlayerAction;
  is_optimal: boolean;
  hand_category: string;
  player_key: string;
  dealer_upcard: string;
  player_cards: string[];
  estimated_ev_loss_percent: number;
  rationale: string;
}

export interface SeatConfig {
  player_id: string;
  seat_type: SeatAgentType;
  name?: string;
}

export interface SeatMeta {
  player_id: string;
  seat_type: SeatAgentType;
  name: string;
}

export interface AIDecisionRecord {
  round_number: number;
  player_id: string;
  ai_name: string;
  ai_type: string;
  hand_index: number;
  hand_cards: string[];
  hand_total: number;
  hand_is_soft: boolean;
  dealer_upcard: string;
  legal_actions: string[];
  chosen_action: string;
  rationale: string;
  action_evs: Record<string, number> | null;
  outcome: string | null;
  net_profit: number | null;
}

export interface CreateGameRequest {
  player_ids: string[];
  seat_configs?: SeatConfig[];
  deal_mode: DealMode;
  num_decks: number;
  penetration: number;
  auto_reshuffle_shoe: boolean;
  stand_on_soft_17: boolean;
  blackjack_payout_ratio: number;
  allow_double_after_split: boolean;
  split_by_value: boolean;
  dealer_peek_for_blackjack: boolean;
  initial_bet: number | null;
  seed?: number | null;
}

export interface CreateGameResponse {
  game_id: string;
  seat_tokens: Record<string, string>;
  state: PublicGameState;
  strategy_hint: StrategyAdvice | null;
  seat_meta: SeatMeta[];
  ai_decision_log: AIDecisionRecord[];
  round_number: number;
}

export interface GameStateResponse {
  game_id: string;
  state: PublicGameState;
  strategy_hint: StrategyAdvice | null;
  decision_feedback?: DecisionFeedback | null;
  seat_meta: SeatMeta[];
  ai_decision_log: AIDecisionRecord[];
  round_number: number;
}

export interface AISimulateRequest {
  num_rounds: number;
  bet_amount: number;
}

export interface AISimulateSeatStat {
  player_id: string;
  ai_name: string;
  ai_type: string;
  total_rounds: number;
  total_hands: number;
  wins: number;
  losses: number;
  pushes: number;
  busts: number;
  blackjacks: number;
  win_rate: number;
  net_profit: number;
  total_wagered: number;
  avg_ev_percent: number;
  std_dev_percent: number;
}

export interface AISimulateResponse {
  game_id: string;
  rounds_completed: number;
  stopped_reason: string | null;
  state: PublicGameState;
  seat_meta: SeatMeta[];
  ai_decision_log: AIDecisionRecord[];
  round_number: number;
  seat_stats: AISimulateSeatStat[];
}

export interface AIComparisonRequest {
  num_rounds: number;
  num_decks: number;
  penetration: number;
  stand_on_soft_17: boolean;
  blackjack_payout_ratio: number;
  allow_double_after_split: boolean;
  bet_unit: number;
  seed: number | null;
}

export interface AIStrategyBenchmarkRow {
  ai_type: string;
  ai_name: string;
  total_rounds: number;
  total_hands: number;
  win_rate: number;
  loss_rate: number;
  push_rate: number;
  bust_rate: number;
  blackjack_rate: number;
  average_ev_percent: number;
  ev_per_unit: number;
  std_dev_percent: number;
  std_error_percent: number;
  total_net_profit: number;
  total_wagered: number;
}

export interface AIComparisonResponse {
  num_rounds: number;
  num_decks: number;
  penetration: number;
  stand_on_soft_17: boolean;
  blackjack_payout_ratio: number;
  allow_double_after_split: boolean;
  seed: number | null;
  paired_shoes: boolean;
  strategies: AIStrategyBenchmarkRow[];
  approximation_note: string;
}

export interface MonteCarloRequest {
  num_trials: number;
  num_decks: number;
  penetration: number;
  stand_on_soft_17: boolean;
  blackjack_payout_ratio: number;
  allow_double_after_split: boolean;
  strategy_mode: StrategyMode;
  bet_unit: number;
  seed: number | null;
  hilo_max_spread?: number;
  initial_bankroll?: number;
  kelly_fraction?: number;
}

export interface ConvergencePoint {
  trial: number;
  ev_percent: number;
  win_rate_percent: number;
  bankroll: number;
}

export interface DealerUpcardBreakdown {
  upcard: string;
  trials: number;
  hands: number;
  ev_percent: number;
  win_rate_percent: number;
}

export interface MonteCarloResponse {
  num_trials: number;
  total_hands: number;
  num_decks: number;
  penetration: number;
  stand_on_soft_17: boolean;
  blackjack_payout_ratio: number;
  strategy_mode: string;
  bet_unit: number;
  ev_per_unit: number;
  ev_percent: number;
  std_error_percent: number;
  ci_95_low_percent: number;
  ci_95_high_percent: number;
  win_rate: number;
  loss_rate: number;
  push_rate: number;
  blackjack_rate: number;
  bust_rate: number;
  total_wagered: number;
  total_net_profit: number;
  convergence: ConvergencePoint[];
  by_dealer_upcard: DealerUpcardBreakdown[];
  roi_percent: number;
  avg_bet: number;
  initial_bankroll: number;
  final_bankroll: number;
  peak_bankroll: number;
  min_bankroll: number;
  max_drawdown_percent: number;
  risk_of_ruin_percent: number;
  kelly_full_percent: number;
  kelly_recommended_bet: number;
  bankroll_ruined: boolean;
  hilo_max_spread: number;
  kelly_fraction: number;
}

export interface SpotAnalysisRequest {
  player_ranks: [string, string];
  dealer_upcard_rank: string;
  num_decks: number;
  stand_on_soft_17: boolean;
  blackjack_payout_ratio: number;
  allow_double_after_split: boolean;
  num_trials: number;
  seed: number | null;
}

export interface ActionEvaluation {
  action: string;
  ev_per_unit: number;
  ev_percent: number;
  win_rate: number;
  push_rate: number;
  loss_rate: number;
  bust_rate: number;
}

export interface SpotAnalysisResponse {
  player_cards: string[];
  player_total: number;
  player_is_soft: boolean;
  dealer_upcard: string;
  num_trials: number;
  recommended_action: string;
  rationale: string;
  action_evaluations: ActionEvaluation[];
  dealer_outcomes: Record<string, number>;
}

export interface StrategyMatrixResponse {
  stand_on_soft_17: boolean;
  allow_double_after_split: boolean;
  dealer_upcards: string[];
  hard: Record<string, Record<string, string>>;
  soft: Record<string, Record<string, string>>;
  pairs: Record<string, Record<string, string>>;
}

export type DecisionDeckCount = 1 | 2 | 6 | 8;

export interface DecisionRulesV11 {
  stand_on_soft_17: boolean;
  blackjack_payout_ratio: number;
  allow_double_after_split: boolean;
  allow_resplit: false;
  split_by_value: boolean;
  dealer_peek_for_blackjack: boolean;
}

export interface DecisionAnalyzeRequest {
  player_cards: Rank[];
  dealer_upcard: Rank;
  num_decks: DecisionDeckCount;
  known_removed_cards: Rank[];
  rules: DecisionRulesV11;
  calculation_mode?: 'auto' | 'monte_carlo';
  num_simulations?: number;
  seed?: number;
}

export interface ActionEvaluationV11 {
  action: string;
  ev_per_unit: number;
  ev_percent: number;
  expected_wager_units: number;
  win_prob: number;
  push_prob: number;
  loss_prob: number;
  bust_prob: number;
  method: 'exact' | 'monte_carlo';
  simulation_count: number | null;
  std_error_per_unit: number;
  std_error_percent: number;
  ci_95_low_percent: number | null;
  ci_95_high_percent: number | null;
}

export interface DecisionExplanation {
  why_recommended: string;
  why_alternatives_worse: string[];
  dealer_upcard_impact: string;
  player_hand_characteristics: string;
}

export interface UncertaintySummary {
  seed: number;
  simulation_count: number;
  max_std_error_per_unit: number;
  max_std_error_percent: number;
  recommended_action_std_error_percent: number;
  recommended_action_ci_95_low_percent: number | null;
  recommended_action_ci_95_high_percent: number | null;
}

export interface DecisionAnalyzeResponse {
  model_name: string;
  player_cards: Rank[];
  dealer_upcard: Rank;
  num_decks: DecisionDeckCount;
  known_removed_cards: Rank[];
  rules: DecisionRulesV11;
  hand_type: 'hard' | 'soft' | 'pair' | 'natural_blackjack' | 'bust';
  player_total: number;
  is_soft: boolean;
  is_pair: boolean;
  is_natural_blackjack: boolean;
  is_bust: boolean;
  legal_actions: string[];
  recommended_action: string | null;
  action_ev: Record<string, number>;
  probabilities: Record<
    string,
    {
      win: number;
      push: number;
      loss: number;
      bust: number;
    }
  >;
  action_evaluations: ActionEvaluationV11[];
  dealer_distribution: Record<string, number>;
  explanation: DecisionExplanation;
  calculation_method: 'exact_combinatorial' | 'hybrid_exact_and_monte_carlo' | 'monte_carlo';
  simulation_count: number | null;
  seed: number | null;
  uncertainty: UncertaintySummary | null;
  ev_formula: string;
  ev_basis_note: string;
  remaining_cards_count: number;
  remaining_rank_counts: Record<string, number>;
  assumptions_and_limits: string[];
}

export type RoomRole = 'player' | 'dealer';
export type RoomStatus = 'waiting' | 'in_round' | 'dealer_thinking' | 'settled';

export interface RoomConfig {
  deal_mode: DealMode;
  num_decks: number;
  penetration: number;
  auto_reshuffle_shoe: boolean;
  stand_on_soft_17: boolean;
  blackjack_payout_ratio: number;
  allow_double_after_split: boolean;
  split_by_value: boolean;
  dealer_peek_for_blackjack: boolean;
}

export interface RoomPlayerPublic {
  player_id: string;
  player_name: string;
  role: RoomRole;
  avatar_id: string;
  is_host: boolean;
  connected: boolean;
  bet: number;
  bankroll: number;
  starting_bankroll: number;
  net_profit: number;
}

export interface RoomSnapshot {
  room_code: string;
  host_player_id: string;
  host_role: RoomRole;
  my_player_id: string | null;
  max_players: number;
  round_number: number;
  room_status: RoomStatus;
  dealer_thinking: boolean;
  config: RoomConfig;
  players: RoomPlayerPublic[];
  game_state: PublicGameState | null;
  deck_remaining: number;
  total_deck_cards: number;
  needs_reshuffle: boolean;
}

export interface RoomJoinResponse {
  room_code: string;
  player_id: string;
  player_token: string;
  room: RoomSnapshot;
}

export interface CreateRoomRequest {
  player_name: string;
  host_role: RoomRole;
  avatar_id?: string | null;
  initial_bankroll: number;
  initial_bet: number;
  deal_mode: DealMode;
  num_decks: number;
  penetration?: number;
  auto_reshuffle_shoe?: boolean;
  stand_on_soft_17: boolean;
  blackjack_payout_ratio?: number;
  allow_double_after_split?: boolean;
  split_by_value?: boolean;
  dealer_peek_for_blackjack?: boolean;
}

export interface JoinRoomRequest {
  player_name: string;
  avatar_id?: string | null;
  initial_bankroll: number;
  initial_bet: number;
}

export type RoomWsServerMessage =
  | {
      type: 'room_state';
      event: string;
      room: RoomSnapshot;
      actor_player_id?: string;
      detail?: string;
    }
  | {
      type: 'error';
      code: string;
      message: string;
    };

