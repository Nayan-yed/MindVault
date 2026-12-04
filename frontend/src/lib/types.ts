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
  created_at: string;
  updated_at: string;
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
