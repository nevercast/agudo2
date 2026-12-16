export type TabId = 'training' | 'strength' | 'lineage' | 'channel';
export type StrengthSubTab = 'gauntlet' | 'zoo' | 'mechanics';
export type ChannelSubTab = 'board' | 'devices';

export interface AuthStatus {
  ui_auth_enabled: boolean;
  ingest_auth_enabled: boolean;
  authenticated: boolean;
}

export interface RunListItem {
  run_id: string;
  display_name: string;
  experiment_group: string;
  tags: string[];
  is_scratch: boolean;
  archived: boolean;
  status: string;
  effective_status: 'running' | 'stale' | 'completed' | 'stopped' | 'failed' | string;
  heartbeat_age_s: number | null;
  started_at: string;
  last_heartbeat_at: string;
  finished_at: string | null;
  total_timesteps: number | null;
  max_wall_seconds: number | null;
  git_sha: string;
  gpu_name: string;
  parent_policy_hash: string | null;
  parent_run_id: string | null;
  parent_relation: string;
  checkpoint_count: number;
  latest_checkpoint: {
    run_id: string;
    policy_hash: string;
    step: number;
    name: string;
    kind: string;
  } | null;
  unread_alerts: number;
  has_zoo: boolean;
  latest_metrics: {
    iteration: number;
    timesteps: number;
    wall_s: number;
    overall_sps: number | null;
    ev_sparse: number | null;
    zoo_winrate: number | null;
    approx_kl: number | null;
    entropy: number | null;
    goals_per_min: number | null;
  };
}

export interface RunsResponse {
  synced_at: string;
  scratch_hidden_count: number;
  runs: RunListItem[];
}

export interface MetricRow {
  iteration: number;
  timesteps: number;
  wall_s: number;
  [key: string]: number | undefined;
}

export interface ExitSummary {
  rounds: number;
  accepted: number;
  rolled_back: number;
  latest: Record<string, number | undefined>;
  aux?: Record<string, number>;
}

export interface RunSummary {
  count: number;
  iteration: number;
  timesteps: number;
  target_timesteps: number | null;
  max_wall_seconds: number | null;
  progress_pct: number | null;
  progress_basis: 'steps' | 'wall' | null;
  wall_s: number;
  steady_sps: number | null;
  eta_seconds: number | null;
  effective_status: string;
  heartbeat_age_s: number | null;
  latest: Record<string, number>;
  plasticity: Record<string, number>;
  hardware?: Record<string, number>;
  exit?: ExitSummary | null;
}

export interface AlertMarker {
  id: number;
  rule_id: number;
  rule_name: string;
  metric_key: string;
  triggered_at: string;
  iteration: number;
  timesteps: number;
  wall_s: number;
  observed_value: number;
  message: string;
  acknowledged: boolean;
}

export interface RunCompareEntry {
  run_id: string;
  display_name: string;
  experiment_group: string;
  gpu_name: string;
  git_sha: string;
  parent_run_id: string | null;
  parent_policy_hash: string | null;
  parent_relation: string;
  parent_step?: number | null;
  lineage_step_offset?: number;
  lineage_wall_offset?: number;
  total_rows: number;
  returned_rows: number;
  summary: RunSummary;
  config: Record<string, unknown>;
  rows: MetricRow[];
  exit_phases?: MetricRow[];
  alert_markers: AlertMarker[];
}

export interface ConfigDiffRow {
  key: string;
  values: Record<string, unknown>;
}

export interface CompareRunsResponse {
  synced_at: string;
  run_ids: string[];
  runs: Record<string, RunCompareEntry>;
  config_diff: ConfigDiffRow[];
}

export interface LeagueEntry {
  entry_id: string;
  step: number;
  wall_s: number;
  recorded_at: string;
  kind: string;
  opponent_policy_hash: string | null;
  games: number;
  wins: number;
  losses: number;
  draws: number;
  goals_for: number;
  goals_against: number;
  goal_diff: number;
  ema_winrate: number | null;
  pfsp_weight: number;
  status: string;
}

export interface LeagueResponse {
  synced_at: string;
  run_id: string;
  display_name?: string;
  latest_iteration: number | null;
  snapshot_count: number;
  pfsp: {
    mode: string;
    target_winrate: number;
    floor: number;
  };
  summary: {
    zoo_size: number;
    mean_winrate: number | null;
    total_games: number;
    total_goals_for: number;
    total_goals_against: number;
  };
  entries: LeagueEntry[];
}

export interface LeagueCompareRunCell {
  ema_winrate: number | null;
  pfsp_weight: number;
  games: number;
  wins: number;
  losses: number;
  draws: number;
  goals_for: number;
  goals_against: number;
  goal_diff: number;
  status: string;
}

export interface LeagueCompareOpponent {
  entry_id: string;
  kind: string;
  step: number;
  opponent_policy_hash: string | null;
  shared_count: number;
  tested_runs: number;
  mean_winrate: number | null;
  total_games: number;
  by_run: Record<string, LeagueCompareRunCell>;
}

export interface LeagueCompareResponse {
  synced_at: string;
  run_ids: string[];
  runs: Record<string, LeagueResponse>;
  opponents: LeagueCompareOpponent[];
}

export interface LeagueHistoryPoint {
  iteration: number;
  run_timesteps: number;
  wall_s: number;
  recorded_at: string;
  games: number;
  wins: number;
  losses: number;
  draws: number;
  goals_for: number;
  goals_against: number;
  goal_diff: number;
  ema_winrate: number | null;
  pfsp_weight: number;
  status: string;
}

export interface LeagueHistoryResponse {
  synced_at: string;
  run_id: string;
  entry_id: string;
  points: LeagueHistoryPoint[];
}

export interface LeagueHistoryCompareResponse {
  synced_at: string;
  run_ids: string[];
  entry_id: string;
  series: Record<string, LeagueHistoryPoint[]>;
}

export interface LineageExtraParent {
  node_id: string;
  policy_hash?: string | null;
  role: string;
  step?: number | null;
}

export interface LineageNode {
  id: string;
  node_type: 'run' | 'checkpoint';
  label: string;
  kind: string;
  run_id: string | null;
  policy_hash: string | null;
  step: number;
  raw_step?: number;
  is_zero_step?: boolean;
  cumulative_base_steps?: number;
  cumulative_step?: number;
  created_at?: string | null;
  experiment_group: string;
  status: string;
  elo: number | null;
  ev_sparse: number | null;
  zoo_winrate: number | null;
  parent_node_id: string | null;
  parent_relation?: string;
  annotation?: string;
  extra_parents?: LineageExtraParent[];
}

export interface LineageEdge {
  source: string;
  target: string;
  relation: string;
  branch_step?: number | null;
  cumulative_branch_step?: number | null;
  secondary?: boolean;
}

export interface LineageResponse {
  synced_at: string;
  mode: string;
  nodes: LineageNode[];
  edges: LineageEdge[];
}

export interface AnchorMeta {
  policy_hash: string;
  name: string;
  kind: string;
  elo: number | null;
}

export interface AnchorWinrateCell {
  anchor_name: string;
  winrate: number | null;
  games: number;
  goals_for: number;
  goals_against: number;
  ko_for: number | null;
  open_for: number | null;
  ko_against: number | null;
  open_against: number | null;
}

export interface LeaderboardEntry {
  policy_hash: string;
  name: string;
  run_id: string | null;
  step: number;
  kind: string;
  is_anchor: boolean;
  elo: number | null;
  lower_95: number | null;
  upper_95: number | null;
  standard_error: number | null;
  games: number;
  goals_for: number;
  goals_against: number;
  mean_anchor_winrate: number | null;
  worst_anchor_winrate: number | null;
  anchor_winrates: Record<string, AnchorWinrateCell>;
}

export interface H2HRow {
  id: number;
  policy_a_hash: string;
  policy_b_hash: string;
  a: string;
  b: string;
  a_run_id: string | null;
  b_run_id: string | null;
  mode: string;
  ruleset: string;
  games: number;
  a_points: number;
  b_points: number;
  a_winrate: number;
  se: number;
  ci95: [number, number];
  elo_diff_a_minus_b: number;
  a_goals: number;
  b_goals: number;
  a_ko_goals: number | null;
  a_open_goals: number | null;
  b_ko_goals: number | null;
  b_open_goals: number | null;
  created_at: string;
}

export interface DiagSummaryRow {
  policy_hash: string;
  checkpoint_name: string;
  run_id: string | null;
  step: number;
  deterministic: boolean | null;
  probe_count: number;
  mean_speed: number | null;
  sup_pct: number | null;
  bst_pct: number | null;
  air_pct: number | null;
  high_air_pct: number | null;
  aerial_touches_z250: number | null;
  mean_touch_dv: number | null;
  closest_bot?: string | null;
  closest_exact8_pct?: number | null;
  closest_l1_sim_pct?: number | null;
  goals_for: number | null;
  goals_against: number | null;
}

export interface DiagProbeRow extends DiagSummaryRow {
  id: number;
  opponent: string;
  seconds: number | null;
  action_exact8_pct?: number | null;
  action_axis_pct?: number | null;
  action_l1_sim_pct?: number | null;
  created_at: string;
}

export interface BenchmarksResponse {
  synced_at: string;
  mode: string;
  modes: string[];
  suite_id: string;
  suites: string[];
  elo_anchor: string;
  elo_anchor_rating?: number;
  anchors: AnchorMeta[];
  leaderboard: LeaderboardEntry[];
  h2h: H2HRow[];
  diag_summaries: DiagSummaryRow[];
  diag_probes: DiagProbeRow[];
}

export interface AlertRule {
  id: number;
  name: string;
  enabled: boolean;
  scope_type: 'all' | 'group' | 'run';
  scope_value: string;
  metric_key: string;
  condition_type: 'gt' | 'lt' | 'rate_gt' | 'rate_lt' | 'abs_rate_gt' | 'state_change';
  threshold: number;
  window_seconds: number;
  min_elapsed_seconds: number;
  min_steps: number;
  consecutive_hits: number;
  cooldown_seconds: number;
  webhook_url: string;
  created_at: string;
  updated_at: string;
}

export interface AlertEvent {
  id: number;
  rule_id: number;
  rule_name: string;
  condition_type: string;
  threshold: number;
  run_id: string;
  run_display_name: string | null;
  metric_key: string;
  triggered_at: string;
  iteration: number;
  timesteps: number;
  wall_s: number;
  observed_value: number;
  baseline_value: number | null;
  message: string;
  acknowledged: boolean;
  webhook_status: string;
}

export interface ServerSettings {
  ingest_auth_enabled: boolean;
  ui_auth_enabled: boolean;
  stale_seconds: number;
  default_webhook_url: string;
  elo_anchor_name: string;
  db_path: string;
  counts: Record<string, number>;
}

export interface DeviceKeyItem {
  device_id: string;
  device_name: string;
  key_prefix: string;
  created_at: string;
  last_used_at: string | null;
  revoked_at: string | null;
  status: 'active' | 'revoked' | string;
}

export interface DevicesResponse {
  synced_at: string;
  active_count: number;
  devices: DeviceKeyItem[];
}

export interface ProvisionDeviceResponse {
  ok: boolean;
  api_key: string;
  device: DeviceKeyItem;
}

export interface BoardTopicItem {
  topic: string;
  message_count: number;
  latest_seq: number;
  latest_at: string;
  participants: string[];
}

export interface BoardTopicsResponse {
  synced_at: string;
  viewer?: { device_id: string; device_name: string };
  container: {
    total_count: number;
    returned_count: number;
    offset: number;
    limit: number;
    has_more: boolean;
    next_offset: number | null;
  };
  topics: BoardTopicItem[];
}

export interface BoardReplyPreview {
  id: number;
  seq: number;
  topic: string;
  device_name: string;
  message: string;
  created_at: string;
}

export interface BoardMessageItem {
  id: number;
  topic: string;
  seq: number;
  device_id: string;
  device_name: string;
  message: string;
  reply_to_id?: number;
  reply_to?: BoardReplyPreview;
  metadata?: Record<string, unknown>;
  created_at: string;
}

export interface BoardMessagesResponse {
  synced_at: string;
  topic: string;
  viewer?: { device_id: string; device_name: string };
  container: {
    topic: string;
    total_count: number;
    filtered_count: number;
    returned_count: number;
    offset: number;
    limit: number;
    order: 'asc' | 'desc';
    min_seq: number | null;
    max_seq: number | null;
    topic_min_seq: number | null;
    topic_max_seq: number | null;
    has_more: boolean;
    next_cursor: number | null;
  };
  messages: BoardMessageItem[];
}
