export type Suit = 'Hearts' | 'Diamonds' | 'Clubs' | 'Spades';
export type Rank = 'A' | '2' | '3' | '4' | '5' | '6' | '7' | '8' | '9' | '10' | 'J' | 'Q' | 'K';
export type DealMode = 'face_up' | 'face_down';
export type GamePhase = 'not_started' | 'player_turn' | 'dealer_turn' | 'settled';
export type PlayerAction = 'hit' | 'stand' | 'double_down' | 'split';
export type HandOutcome = 'natural_blackjack' | 'win' | 'loss' | 'push' | 'bust';
export type StrategyMode = 'basic_strategy' | 'hilo_spread' | 'mimic_dealer' | 'never_bust';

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

export interface CreateGameRequest {
  player_ids: string[];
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
}

export interface CreateGameResponse {
  game_id: string;
  seat_tokens: Record<string, string>;
  state: PublicGameState;
  strategy_hint: StrategyAdvice | null;
}

export interface GameStateResponse {
  game_id: string;
  state: PublicGameState;
  strategy_hint: StrategyAdvice | null;
  decision_feedback?: DecisionFeedback | null;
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
