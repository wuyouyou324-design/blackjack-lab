export type ModelFamilyId =
  | 'supervised_nn'
  | 'deep_rl'
  | 'tabular_rl'
  | 'math_dp_approx'
  | 'rule_based'
  | 'random_baseline';

export interface NamedOption {
  id: string;
  label: string;
}

export interface DatasetMetadata {
  dataset_id: string;
  schema_version: string | null;
  seed: number | null;
  split_seed: number | null;
  num_samples: number | null;
  split_counts: Record<string, number> | null;
  calculation_method_counts: Record<string, number> | null;
  oracle_model: string | null;
  oracle_mode: string | null;
  oracle_num_simulations: number | null;
  leakage_verified: boolean;
  sampling_strategy: string | null;
  purpose: string | null;
  env_config: Record<string, unknown> | null;
}

export interface LatestTrainingRunSummary {
  run_id: string;
  model_family: ModelFamilyId;
  family_label: string;
  model_version: string;
  display_name: string;
  seed: number | null;
  created_at_utc: string | null;
  training_time_sec: number | null;
  notes: string | null;
}

export interface LatestEvaluationSummary {
  run_id: string;
  model_version: string;
  created_at_utc: string | null;
  dataset_id: string | null;
  dataset_split: string | null;
  n_states: number | null;
  model_mean_regrets: Record<string, number> | null;
  notes: string | null;
}

export interface ModelLabOverview {
  registry_schema_version: string;
  total_registry_entries: number;
  trained_model_artifacts: number;
  evaluation_suite_artifacts: number;
  model_family_count_trained: number;
  model_family_count_total: number;
  trained_model_version_count: number;
  total_checkpoints_indexed: number;
  available_checkpoints: number;
  missing_checkpoints: number;
  dataset_count: number;
  evaluation_report_count: number;
  latest_training_run: LatestTrainingRunSummary | null;
  latest_evaluation: LatestEvaluationSummary | null;
  families: NamedOption[];
  versions: NamedOption[];
  seeds: number[];
  datasets: DatasetMetadata[];
  read_only: boolean;
}

export interface EvalPreview {
  suite_id: string;
  suite_label: string;
  dataset_id: string | null;
  dataset_split: string | null;
  eval_seed: number | null;
  mean_regret: number | null;
  p95_regret: number | null;
  oracle_agreement_rate: number | null;
  ev_mae: number | null;
  ev_rmse: number | null;
  avg_reward_units: number | null;
  avg_inference_latency_ms: number | null;
}

export interface ModelSummary {
  model_id: string;
  display_name: string;
  model_family: ModelFamilyId;
  family_label: string;
  model_version: string;
  seed: number | null;
  source_type: 'registry' | 'evaluation_reference';
  is_reference_model: boolean;
  has_checkpoint: boolean;
  primary_checkpoint_id: string | null;
  checkpoint_count: number;
  checkpoint_size_bytes: number | null;
  dataset_id: string | null;
  created_at_utc: string | null;
  training_time_sec: number | null;
  notes: string | null;
  eval_preview: EvalPreview | null;
}

export interface PaginatedResponse<T> {
  total: number;
  page: number;
  page_size: number;
  items: T[];
}

export interface LayerSpec {
  name: string;
  layer_type: string;
  input_dim: number;
  output_dim: number;
  activation: string | null;
  weight_shape: number[] | null;
  bias_shape: number[] | null;
  parameters: number;
  trainable: boolean;
}

export interface SupervisedArchitecture {
  kind: 'supervised_mlp';
  has_neural_network: true;
  has_learned_parameters: true;
  class_name: string;
  feature_schema_version: string;
  input_dim: number;
  hidden_dims: number[];
  output_dim: number;
  output_heads: string[];
  action_order: string[];
  dropout: number;
  task_mode: string;
  action_masking: string;
  total_parameters: number;
  trainable_parameters: number;
  non_trainable_parameters: number;
  layers: LayerSpec[];
  feature_names: string[] | null;
}

export interface DQNArchitecture {
  kind: 'dqn';
  has_neural_network: true;
  has_learned_parameters: true;
  class_name: string;
  feature_schema_version: string;
  input_dim: number;
  hidden_dims: number[];
  output_dim: number;
  action_order: string[];
  use_double_dqn: boolean;
  target_network: {
    enabled: boolean;
    trainable: boolean;
    parameter_count: number;
    update_mode: string;
    target_update_freq: number;
    tau: number;
    target_sync_count: number | null;
  };
  replay_buffer: {
    capacity: number;
    min_replay_size: number;
    final_size: number | null;
    replay_saved: boolean | null;
    coverage: Record<string, unknown> | null;
  };
  exploration: {
    strategy: string;
    eps_start: number;
    eps_end: number;
    eps_decay_steps: number;
    final_epsilon: number | null;
  };
  initialized_from: Record<string, unknown> | null;
  action_masking: string;
  total_parameters: number;
  trainable_parameters: number;
  non_trainable_parameters: number;
  online_parameters: number;
  layers: LayerSpec[];
}

export interface VisitationBucket {
  bucket: string;
  count: number;
  ratio: number;
}

export interface TabularArchitecture {
  kind: 'tabular_q';
  has_neural_network: false;
  has_learned_parameters: true;
  class_name: string;
  tabular_schema_version: string;
  key_mode: string | null;
  default_action_strategy: string | null;
  num_states_visited: number | null;
  q_table_entries: number | null;
  q_value_cells: number | null;
  unvisited_state_count_note: string;
  unseen_eval_unvisited_states: number | null;
  visitation_distribution: VisitationBucket[];
  eval_visit_buckets: Record<string, { n: number; error_rate: number; mean_regret: number }> | null;
  pair_legal_states: number | null;
  double_legal_states: number | null;
  split_subhand_states: number | null;
  tabular_limitations: string[];
  action_order: string[];
}

export interface AlgorithmicReferenceArchitecture {
  kind: 'algorithmic_reference';
  has_neural_network: false;
  has_learned_parameters: false;
  algorithm_summary: string;
  algorithm_steps: string[];
  complexity_notes: string;
  known_limitations: string[];
}

export type ModelArchitecture =
  | SupervisedArchitecture
  | DQNArchitecture
  | TabularArchitecture
  | AlgorithmicReferenceArchitecture;

export interface TrainingConfiguration {
  dataset_id: string | null;
  dataset_version: string | null;
  seed: number | null;
  epochs: number | null;
  epochs_completed?: number | null;
  best_epoch?: number | null;
  episodes: number | null;
  env_steps?: number | null;
  grad_steps?: number | null;
  total_updates?: number | null;
  learning_rate: number | null;
  min_learning_rate?: number | null;
  use_visit_decay_alpha?: boolean | null;
  batch_size: number | null;
  weight_decay?: number | null;
  optimizer: string | null;
  loss_function: string | null;
  loss_variant?: string | null;
  policy_loss_weight?: number | null;
  se_weight_scale?: number | null;
  early_stopping_patience?: number | null;
  max_grad_norm?: number | null;
  train_freq?: number | null;
  target_update_freq?: number | null;
  tau?: number | null;
  use_double_dqn?: boolean | null;
  regret_weight_alpha?: number | null;
  regret_weight_max?: number | null;
  soft_regret_weight?: number | null;
  soft_regret_temperature?: number | null;
  discount_factor: number | null;
  initial_q?: number | null;
  key_mode?: string | null;
  default_action_strategy?: string | null;
  exploration: {
    eps_start?: number | null;
    eps_end?: number | null;
    eps_decay_steps?: number | null;
    eps_decay_episodes?: number | null;
    final_epsilon?: number | null;
  } | null;
  replay_buffer: {
    capacity?: number | null;
    min_replay_size?: number | null;
    replay_saved?: boolean | null;
  } | null;
  training_duration_sec: number | null;
  status: string | null;
  test_split_accessed_during_training?: boolean | null;
  test_seed_accessed_during_training?: boolean | null;
  initialized_from?: Record<string, unknown> | null;
}

export interface CheckpointSummary {
  checkpoint_id: string;
  name: string;
  artifact_label: string;
  source_group: string;
  model_id: string | null;
  model_family: ModelFamilyId;
  family_label: string;
  model_version: string;
  seed: number | null;
  role: 'best' | 'latest' | 'experiment' | 'unknown';
  kind: 'supervised_pt' | 'dqn_online_pt' | 'dqn_target_pt' | 'tabular_json';
  created_at_utc: string | null;
  file_size_bytes: number | null;
  status: 'available' | 'missing';
  dataset_id: string | null;
  training_status: string | null;
  registered_in_registry: boolean;
  read_only: boolean;
}

export interface TensorStat {
  name: string;
  shape: number[];
  dtype: string;
  num_parameters: number;
  trainable: boolean;
  mean: number | null;
  std: number | null;
  min: number | null;
  max: number | null;
  l2_norm: number | null;
  zero_ratio: number | null;
  has_non_finite: boolean;
}

export interface NeuralWeightsInspection {
  model_id?: string;
  model_family?: ModelFamilyId;
  model_version?: string;
  checkpoint_id?: string;
  checkpoint_name?: string;
  parameter_kind: 'neural_weights';
  network?: 'online' | 'target';
  status: 'ok' | 'missing' | 'corrupted' | 'unavailable';
  error?: string;
  file_size_bytes?: number;
  cached?: boolean;
  tensor_source?: string;
  tensor_count?: number;
  total_parameters?: number;
  combined_total_parameters?: number;
  trainable_parameters?: number;
  non_trainable_parameters?: number;
  has_target_network?: boolean;
  weight_mean?: number | null;
  weight_std?: number | null;
  weight_min?: number | null;
  weight_max?: number | null;
  zero_ratio?: number | null;
  has_non_finite?: boolean;
  tensors?: TensorStat[];
}

export interface TabularQInspection {
  model_id?: string;
  model_family?: ModelFamilyId;
  model_version?: string;
  checkpoint_id?: string;
  checkpoint_name?: string;
  parameter_kind: 'tabular_q_table';
  status: 'ok' | 'missing' | 'corrupted' | 'unavailable';
  error?: string;
  file_size_bytes?: number;
  cached?: boolean;
  key_mode?: string;
  tabular_schema_version?: string;
  default_action_strategy?: string;
  num_states_visited?: number;
  q_table_entries?: number;
  q_value_cells?: number;
  non_zero_q_cells?: number;
  zero_q_ratio?: number | null;
  q_mean?: number | null;
  q_std?: number | null;
  q_min?: number | null;
  q_max?: number | null;
  action_q_means?: Record<string, number | null>;
  total_visits?: number;
  visits_mean?: number | null;
  visits_median?: number | null;
  visits_max?: number;
  visits_le_3_count?: number;
  visits_le_3_ratio?: number | null;
  visits_ge_11_count?: number;
  visits_ge_11_ratio?: number | null;
  pair_legal_states?: number;
  double_legal_states?: number;
  split_subhand_states?: number;
  soft_states?: number;
  hard_states?: number;
  visitation_distribution?: VisitationBucket[];
  tabular_limitations?: string[];
  metadata_header?: Record<string, unknown>;
}

export interface NonParametricInspection {
  model_id: string;
  model_family: ModelFamilyId;
  model_version: string;
  parameter_kind: 'none';
  status: 'not_applicable';
  message: string;
}

export type ModelParametersResponse =
  | NeuralWeightsInspection
  | TabularQInspection
  | NonParametricInspection;

export interface CheckpointDetailResponse extends CheckpointSummary {
  parameter_kind: 'neural_weights' | 'tabular_q_table';
  inspection: NeuralWeightsInspection | TabularQInspection;
  metadata: Record<string, unknown> | null;
}

export interface RegretSummaryMetrics {
  n_states: number | null;
  mean_regret: number | null;
  median_regret: number | null;
  p95_regret: number | null;
  p99_regret: number | null;
  max_regret: number | null;
  std_regret: number | null;
  se_regret: number | null;
  ci_95_low_t: number | null;
  ci_95_high_t: number | null;
  ci_95_low_bootstrap: number | null;
  ci_95_high_bootstrap: number | null;
  oracle_agreement_rate: number | null;
  noise_adjusted_agreement_rate: number | null;
  zero_regret_rate: number | null;
  high_regret_rate: number | null;
  disagreement_count: number | null;
  ev_mae: number | null;
  ev_rmse: number | null;
}

export interface LiveRewardMetrics {
  eval_episodes: number | null;
  total_hands: number | null;
  avg_reward_units: number | null;
  ev_percent: number | null;
  std_dev_units: number | null;
  std_error_units: number | null;
  ci_95_low_units: number | null;
  ci_95_high_units: number | null;
  win_rate: number | null;
  loss_rate: number | null;
  push_rate: number | null;
  bust_rate: number | null;
  illegal_action_count: number | null;
  avg_inference_latency_ms: number | null;
  p95_inference_latency_ms: number | null;
}

export interface ModePerformanceMetrics {
  n_states: number | null;
  mean_regret: number | null;
  p95_regret: number | null;
  oracle_agreement_rate: number | null;
  ev_mae: number | null;
  ev_rmse: number | null;
}

export interface EvaluationModelEntry {
  model_name: string;
  model_family: ModelFamilyId;
  model_version: string;
  training_time_sec: number | null;
  dataset_eval_modes: string[];
  regret_summary: RegretSummaryMetrics;
  live_reward_validation: LiveRewardMetrics | null;
  exact_vs_hybrid: {
    exact: ModePerformanceMetrics | null;
    hybrid_or_mc: ModePerformanceMetrics | null;
  };
  extra: Record<string, unknown> | null;
}

export interface ModelEvaluationRecord extends EvaluationModelEntry {
  suite_id: string;
  suite_label: string;
  dataset_id: string | null;
  dataset_split: string | null;
  dataset_seed: number | null;
  eval_seed: number | null;
  eval_episodes: number | null;
  n_states: number | null;
  exact_states: number | null;
  hybrid_states: number | null;
}

export interface ModelDetail extends ModelSummary {
  env_config: Record<string, unknown> | null;
  registry_metrics?: Record<string, unknown>;
  dataset: DatasetMetadata | null;
  architecture: ModelArchitecture;
  training_config: TrainingConfiguration | null;
  training_curve: Array<Record<string, unknown>>;
  checkpoints: CheckpointSummary[];
  evaluation_results: ModelEvaluationRecord[];
}

export interface EvaluationSuiteSummary {
  suite_id: string;
  label: string;
  evaluation_schema: string | null;
  dataset_id: string | null;
  dataset_split: string | null;
  dataset_seed: number | null;
  eval_seed: number | null;
  eval_episodes: number | null;
  oracle_model: string | null;
  oracle_mode: string | null;
  oracle_num_simulations: number | null;
  leakage_verified: boolean | null;
  n_states: number | null;
  exact_states: number | null;
  hybrid_states: number | null;
  model_count: number;
  created_at_utc: string | null;
  env_config: Record<string, unknown> | null;
}

export interface ModelComparisonResponse {
  suite_id: string;
  suite_label: string;
  conditions: {
    dataset_id: string | null;
    dataset_split: string | null;
    dataset_seed: number | null;
    eval_seed: number | null;
    eval_episodes: number | null;
    oracle_model: string | null;
    oracle_mode: string | null;
    oracle_num_simulations: number | null;
    leakage_verified: boolean | null;
    n_states: number | null;
    exact_states: number | null;
    hybrid_states: number | null;
    env_config: Record<string, unknown> | null;
  };
  fair_comparison: boolean;
  condition_differences: string[];
  models: EvaluationModelEntry[];
  paired_regret_comparisons: Array<Record<string, unknown>>;
}
