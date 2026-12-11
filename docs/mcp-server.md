# MindVault AI — Read-Only MCP Server (Phase 7.1)

MindVault exposes a **read-only Model Context Protocol (MCP)** server over `stdio` using the official MCP Python SDK (`mcp`), allowing MCP clients such as **Claude Desktop** and **Claude Code** to list, search, and ask grounded questions over a single MindVault account.

---

## Important Privacy & Security Notice (Client Egress)

> **Second Cloud Hop Warning:** Every MCP tool result — including outputs from `list_documents` and `search_documents` (document titles and passage snippets), not just `ask_documents` — is returned to the AI model behind your MCP client (for example, **Anthropic** when using Claude Desktop or Claude Code).
>
> This is a **second cloud hop** that MindVault's `llm_cloud_consent` flag does **not** cover (`llm_cloud_consent` governs only `ask_documents` calls from MindVault's `api` container to Google's Gemini API).
>
> For this reason:
> - The server **refuses to start** unless you explicitly pass `--acknowledge-client-egress`.
> - When it starts, it prints a notice to `stderr` reminding you of client egress.
> - **The demo walkthrough below uses synthetic sample documents only.** Do not point an external MCP client at private documents unless you accept sending those titles and excerpts to your MCP client's provider.

### Read-Only Guarantee & Prompt-Injection Risk

- **No write or delete tools exist:** The server registers ONLY three read-only tools (`list_documents`, `search_documents`, `ask_documents`). No tool can create, edit, or delete documents, collections, conversations, or messages, so the *"no write without approval"* invariant holds trivially.
- **Single-user scoping:** The server is bound at startup to one explicit account via `--user-email`. No tool accepts a `user_id` or `email` parameter from the MCP client.
- **Prompt injection:** Every tool payload includes an `untrusted_data_notice` field reminding the host model that uploaded document titles, snippets, and answers are untrusted data. Indirect prompt injection inside uploaded documents remains a residual risk at the MCP host layer; avoid connecting untrusted files alongside write-capable third-party MCP servers in the same client session.

---

## Exposed Tools

| Tool | Parameters | External Calls from MindVault | Notes |
|---|---|---|---|
| `list_documents` | `limit` (`1–50`, default `20`) | None (`SET TRANSACTION READ ONLY`) | Returns `id`, `title`, `status`, `page_count` for active, non-deleted documents only. |
| `search_documents` | `query` (`1–500` chars), `top_k` (`1–10`, default `5`) | None (`SET TRANSACTION READ ONLY`) | Vector search via `execute_search`; snippets capped at `400` chars. |
| `ask_documents` | `question` (`1–2000` chars) | Gemini API (if configured) | Enforces `llm_cloud_consent` and `llm_daily_usage` daily cap; returns citations or refusal (`isError=false`); sets `truncated: true` if output exceeds `8,000` chars. |

---

## Startup & First-Search Latency Note

- Starting the container via `docker compose run` takes ~1–2 seconds for container creation + Python startup.
- The local ONNX query embedding model (`BAAI/bge-small-en-v1.5`) is **lazy-loaded on the first `search_documents` or `ask_documents` call**, so the first search in a fresh MCP session is slower (~1–3 seconds extra) while subsequent calls reuse the cached ONNX session in memory.
- Use `-i --rm --no-deps --quiet-pull` (or `-T` if your Compose version allocates a TTY) so Docker Compose keeps status lines off `stdout` and leaves `stdout` strictly for JSON-RPC frames.

---

## Configuration (Windows + Docker Compose)

Ensure the MindVault stack (`postgres` and `valkey`) is running (`docker compose up -d`).

### Claude Desktop (`claude_desktop_config.json`)

Add the following entry to `%APPDATA%\Claude\claude_desktop_config.json` (replace `<REPO_PATH>` and `<YOUR_EMAIL>`):

```json
{
  "mcpServers": {
    "mindvault": {
      "command": "docker",
      "args": [
        "compose",
        "--project-directory",
        "C:\\path\\to\\MindVault",
        "run",
        "-i",
        "--rm",
        "--no-deps",
        "--quiet-pull",
        "api",
        "python",
        "-m",
        "app.mcp.server",
        "--user-email",
        "demo-synthetic@example.com",
        "--acknowledge-client-egress"
      ]
    }
  }
}
```

### Claude Code (`claude mcp add`)

```powershell
claude mcp add mindvault -- `
  docker compose --project-directory C:\path\to\MindVault `
  run -i --rm --no-deps --quiet-pull api `
  python -m app.mcp.server `
  --user-email demo-synthetic@example.com `
  --acknowledge-client-egress
```

---

## Synthetic Demo Walkthrough (PowerShell)

Use a throwaway demo account with synthetic sample documents only (never private data). You can test the JSON-RPC handshake directly over stdio without an external client:

```powershell
# 1. Verify the server refuses to start without --acknowledge-client-egress:
docker compose run -i --rm --no-deps api `
  python -m app.mcp.server --user-email demo-synthetic@example.com

# 2. Send an initialize + tools/list handshake over real stdio:
$payload = @(
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"demo","version":"1.0"}}}'
  '{"jsonrpc":"2.0","method":"notifications/initialized"}'
  '{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}'
) -join "`n"

$payload | docker compose run -i --rm --no-deps --quiet-pull api `
  python -m app.mcp.server `
  --user-email demo-synthetic@example.com `
  --acknowledge-client-egress
```

Expected result: `stderr` prints the client-egress notice, and `stdout` emits **only** the two JSON-RPC response lines (`id: 1` initialize result and `id: 2` listing `list_documents`, `search_documents`, and `ask_documents`).
