/** TypeScript types mirroring the MindVault AI v1 FastAPI schemas. */

export interface User {
  id: string;
  email: string;
  display_name: string | null;
  is_active: boolean;
  settings: Record<string, unknown>;
  created_at: string;
  updated_at: string;
}

export interface DocumentItem {
  id: string;
  title: string;
  original_filename: string;
  mime_type: string;
  size_bytes: number;
  sha256: string;
  source_type: string;
  status: string;
  active_version: number | null;
  error_message: string | null;
  latest_job_status: string | null;
  latest_job_stage: string | null;
  latest_job_error_code: string | null;
  latest_job_error_message: string | null;
  chunk_count?: number;
  indexed_chunk_count?: number;
  is_indexed?: boolean;
  created_at: string;
  updated_at: string;
}

export interface IngestionJobItem {
  id: string;
  document_id: string;
  version: number;
  status: string;
  stage: string;
  attempt_count: number;
  max_attempts: number;
  dispatch_count: number;
  continuation_count?: number;
  embedded_chunks?: number;
  total_chunks?: number | null;
  last_dispatched_at: string | null;
  error_code: string | null;
  error_message: string | null;
  extractor_name: string | null;
  extractor_version: string | null;
  cleaner_version: string | null;
  embedding_model?: string | null;
  started_at: string | null;
  finished_at: string | null;
  created_at: string;
  updated_at: string;
}

export interface ChunkItem {
  id: string;
  document_id: string;
  version: number;
  chunk_index: number;
  content: string;
  token_count: number;
  char_start: number;
  char_end: number;
  page_start: number | null;
  page_end: number | null;
  section_path: string[];
  created_at: string;
}

export interface ChunkListResponse {
  items: ChunkItem[];
  total: number;
  version: number | null;
  active_version: number | null;
  extractor_name: string | null;
  extractor_version: string | null;
  cleaner_version: string | null;
}

export interface DocumentListResponse {
  items: DocumentItem[];
  next_cursor: string | null;
}

export interface CollectionItem {
  id: string;
  name: string;
  description: string | null;
  created_at: string;
  updated_at: string;
}

export interface CollectionListResponse {
  items: CollectionItem[];
  next_cursor: string | null;
}

export interface ApiErrorEnvelope {
  error?: {
    code?: string;
    message?: string;
    request_id?: string;
    details?: Record<string, unknown> | Array<Record<string, unknown>>;
  };
}

export type SearchMode = "vector" | "keyword";

export interface SearchFilters {
  document_ids?: string[];
  collection_id?: string;
  page_start?: number;
  page_end?: number;
}

export interface SearchRequest {
  query: string;
  mode: SearchMode;
  top_k: number;
  filters?: SearchFilters;
}

export interface SearchResultItem {
  chunk_id: string;
  document_id: string;
  document_title: string;
  page_start: number | null;
  page_end: number | null;
  char_start: number;
  char_end: number;
  score: number;
  snippet: string;
}

export interface SearchResponse {
  mode: SearchMode;
  total_returned: number;
  items: SearchResultItem[];
}

// --- Chat & Conversations (Phase 4) ---

export type CitationSourceStatus = "active" | "updated" | "removed";
export type MessageRole = "user" | "assistant";
export type MessageStatus = "complete" | "failed" | "truncated" | "refused" | "streaming";
export type MessageVerdict = "answerable" | "unanswerable" | "malformed";

export interface MessageCitation {
  document_id: string;
  document_title_snapshot: string;
  document_version: number | null;
  page_start: number | null;
  page_end: number | null;
  marker: string;
  source_status: CitationSourceStatus;
}

export interface ChatMessageItem {
  id: string;
  seq: number;
  conversation_id: string;
  role: MessageRole;
  content: string;
  status: MessageStatus;
  verdict: MessageVerdict | null;
  model_id: string | null;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  thinking_tokens: number | null;
  latency_ms: number | null;
  citations: MessageCitation[];
  created_at: string;
}

export interface MessageListResponse {
  items: ChatMessageItem[];
  next_cursor: string | null;
}

export interface MessageExchangeResponse {
  user_message: ChatMessageItem;
  assistant_message: ChatMessageItem;
}

export interface ConversationItem {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
}

export interface ConversationListResponse {
  items: ConversationItem[];
  next_cursor: string | null;
}
