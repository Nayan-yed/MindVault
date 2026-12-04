/** Client-side file pre-checks for immediate UX feedback.
 *
 * The backend remains strictly authoritative (validating magic bytes, DOCX
 * structure, incremental UTF-8, and exact byte size). These browser checks
 * prevent >30 MB uploads from hitting a raw proxy connection reset with an
 * unclear network error.
 */

export const MAX_UPLOAD_BYTES = 25 * 1024 * 1024; // 25 MiB (matches backend default)

export const ALLOWED_EXTENSIONS = [".pdf", ".docx", ".txt", ".md", ".html", ".htm"] as const;

export const ACCEPT_ATTR = ALLOWED_EXTENSIONS.join(",");

export function validateFileForUpload(file: File): string | null {
  if (file.size === 0) {
    return "This file is empty. Please choose a non-empty file.";
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    const mb = (file.size / (1024 * 1024)).toFixed(1);
    return `File is ${mb} MB, which exceeds the 25 MB upload limit.`;
  }
  const lower = file.name.toLowerCase();
  const hasAllowedExt = ALLOWED_EXTENSIONS.some((ext) => lower.endsWith(ext));
  if (!hasAllowedExt) {
    return "Unsupported file type. Allowed formats: PDF, DOCX, TXT, MD, HTML.";
  }
  return null;
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}
