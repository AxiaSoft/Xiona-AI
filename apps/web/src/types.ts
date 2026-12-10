export type Provenance =
  | 'EXTERNAL_PRETRAINED'
  | 'FINE_TUNED_EXTERNAL'
  | 'XIONA_FINE_TUNED'
  | 'XIONA_FROM_SCRATCH';

export type MemoryKind = 'episodic' | 'semantic' | 'personal' | 'summary';
export type MemoryStatus = 'pending' | 'approved' | 'rejected';
export type Role = 'system' | 'user' | 'assistant' | 'tool';

export interface CapabilityStatus {
  name: string;
  available: boolean;
  backend: string | null;
  detail: string;
  requires_download: boolean;
  install_hint: string | null;
}

export interface HealthReport {
  component: string;
  status: 'ok' | 'degraded' | 'unavailable' | 'stopped';
  details: Record<string, any>;
}

export interface HardwareSnapshot {
  platform: string;
  os_release: string;
  python: string;
  cpu: {
    arch: string;
    brand: string;
    vendor: string;
    logical_cores: number;
    physical_cores: number;
    effective_cores: number;
    simd_level: string;
    supports_avx2: boolean;
    supports_avx512: boolean;
    supports_vnni: boolean;
    l3_cache_mb: number | null;
  };
  memory: {
    total_mb: number;
    available_mb: number;
    used_mb: number;
    host_total_mb: number;
    cgroup_limit_mb: number | null;
    swap_total_mb: number;
    available_ratio: number;
  };
  gpus: { name: string; vendor: string; vram_total_mb: number | null; backend: string }[];
  process_rss_mb: number;
}

export interface ActiveProfile {
  spec: {
    name: 'low_end' | 'standard' | 'high_performance';
    label: string;
    n_ctx: number;
    max_new_tokens: number;
    max_recommended_model_params_b: number;
    reasoning_passes: number;
    allow_local_image_gen: boolean;
    image_max_side: number;
    preferred_quantizations: string[];
  };
  auto_selected: boolean;
  reasons: string[];
  degraded: boolean;
  effective_n_ctx: number;
  effective_threads: number;
  model_ram_budget_mb: number;
  pressure_level: 'normal' | 'warn' | 'critical';
}

export interface MemoryStats {
  memories: Record<string, number>;
  total_vectors: number;
  sessions: number;
  messages: number;
  approved_for_learning_messages: number;
  embedder: string;
  semantic_neural_embedder: boolean;
  embedding_dim: number;
  vector_backend: string;
  encrypted_at_rest: boolean;
  sqlite_integrity: string;
}

export interface SystemStatus {
  name: string;
  version: string;
  started: boolean;
  uptime_seconds: number;
  network_mode: string;
  auth_enabled: boolean;
  hardware: HardwareSnapshot;
  profile: ActiveProfile;
  models: {
    active_model_id: string | null;
    active_provenance: Provenance | null;
    load_info: Record<string, any>;
    installed_count: number;
  };
  memory: MemoryStats;
}

export interface ModelDescriptor {
  id: string;
  name: string;
  path: string | null;
  format: string;
  backend: string;
  provenance: Provenance;
  publisher: string;
  license: string;
  base_model: string | null;
  dataset_version: string | null;
  params_b: number | null;
  quantization: string | null;
  size_bytes: number;
  estimated_ram_mb: number;
  min_profile: string;
  languages: string[];
  sha256: string | null;
  installed: boolean;
  loaded: boolean;
  fits_current_budget: boolean;
  disclaimer: string;
  eval_metrics?: Record<string, any>;
}

export interface RetrievedMemory {
  id: string;
  kind: MemoryKind;
  content: string;
  score: number;
  language: string | null;
  created_at: number;
  metadata: Record<string, any>;
}

export interface MemoryItem {
  id: string;
  kind: MemoryKind;
  status: MemoryStatus;
  content: string;
  language: string | null;
  session_id: string | null;
  created_at: number;
  updated_at: number;
  encrypted: number;
  metadata: Record<string, any>;
}

export interface StoredMessage {
  id: string;
  session_id: string;
  role: Role;
  content: string;
  language: string | null;
  created_at: number;
  token_count: number;
  model_id: string | null;
  usage: Record<string, any>;
  approved_for_learning: number;
  metadata: Record<string, any>;
}

export interface SessionItem {
  id: string;
  title: string;
  created_at: number;
  updated_at: number;
  language: string | null;
  summary: string;
  message_count: number;
}

export interface StreamMeta {
  session_id: string;
  model_id: string | null;
  provenance: Provenance | null;
  generated_by?: string | null;
  language: string;
  rtl: boolean;
  detection: { language: string; confidence: number; script: string; rtl: boolean; method: string };
  memories_used: RetrievedMemory[];
  pending_memory_candidates: string[];
  approved_memory_ids: string[];
  reasoning_steps: string[];
  warnings: string[];
}

export interface ChatTurnResult {
  session_id: string;
  user_message_id: string;
  message_id: string;
  text: string;
  model_id: string | null;
  provenance: Provenance | null;
  generated_by: string;
  finish_reason: string;
  language: string;
  rtl: boolean;
  memories_used: RetrievedMemory[];
  pending_memory_candidates: string[];
  approved_memory_ids: string[];
  reasoning_steps: string[];
  usage: { prompt_tokens?: number; completion_tokens?: number; tokens_per_second?: number; generation_seconds?: number };
  warnings: string[];
}

export interface DatasetInfo {
  id: string;
  version: string;
  created_at: number;
  sha256: string;
  sample_count: number;
  train_count: number;
  val_count: number;
  summary: { sources?: Record<string, number>; languages?: Record<string, number>; pii?: Record<string, number> };
}

export interface TrainingJob {
  job_id: string;
  status: string;
  mode: string;
  dataset_version: string;
  progress?: {
    step: number;
    train_loss: number;
    val_loss: number;
    val_perplexity: number;
    tokens_per_second: number;
    elapsed_s: number;
  }[];
  result?: any;
  error?: string | null;
}

export interface UILanguage {
  code: string;
  native: string;
  rtl: boolean;
}
