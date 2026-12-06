import { expect, test } from "@playwright/test";

const PASSWORD = "Playwright-Strong-Password-2026!";

function uniqueEmail(prefix: string): string {
  return `${prefix}-${Date.now()}-${Math.floor(Math.random() * 100_000)}@example.com`;
}

/** Minimal valid single-page PDF with an empty text stream (triggers NO_EXTRACTABLE_TEXT). */
function buildEmptyPdfBuffer(): Buffer {
  const objects = [
    "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
    "2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
    "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>\nendobj\n",
    "4 0 obj\n<< /Length 0 >>\nstream\nendstream\nendobj\n",
  ];
  let out = "%PDF-1.4\n";
  const offsets: number[] = [0];
  for (const obj of objects) {
    offsets.push(Buffer.byteLength(out, "ascii"));
    out += obj;
  }
  const xrefPos = Buffer.byteLength(out, "ascii");
  out += `xref\n0 ${offsets.length}\n0000000000 65535 f \n`;
  for (const off of offsets.slice(1)) {
    out += `${String(off).padStart(10, "0")} 00000 n \n`;
  }
  out += `trailer\n<< /Size ${offsets.length} /Root 1 0 R >>\nstartxref\n${xrefPos}\n%%EOF\n`;
  return Buffer.from(out, "ascii");
}

test.describe("Phase 2.5 Ingestion UI, Chunk Viewer & Reprocess", () => {
  test("upload polls to ready, chunk viewer accessibility, reprocess to v2, scanned PDF failure, and cross-user 404", async ({
    browser,
  }) => {
    const contextA = await browser.newContext();
    const pageA = await contextA.newPage();

    // 1. Register User A.
    const emailA = uniqueEmail("ingest-a");
    await pageA.goto("/register");
    await pageA.getByLabel("Email").fill(emailA);
    await pageA.getByLabel("Password").fill(PASSWORD);
    await pageA.getByRole("button", { name: "Create account" }).click();
    await expect(pageA).toHaveURL(/\/documents$/);

    // 2. Upload a small Markdown document with headings.
    await pageA.locator("#doc-file").setInputFiles({
      name: "architecture.md",
      mimeType: "text/markdown",
      buffer: Buffer.from(
        "# Architecture\n\nMindVault uses Postgres and Valkey.\n\n## Storage\n\nUploads are validated safely.\n",
        "utf-8",
      ),
    });
    await pageA.getByLabel("Title (optional)").fill("Architecture Guide");
    await pageA.getByRole("button", { name: "Upload" }).click();

    const docRow = pageA.locator("li", { hasText: "Architecture Guide" });
    await expect(docRow).toBeVisible();

    // Wait on visible status text (auto-polled by UI, no fixed sleeps).
    await expect(docRow.getByText("Ready · v1")).toBeVisible({ timeout: 30_000 });

    // Capture doc ID for cross-user 404 check later.
    const docsList = await pageA.evaluate(async () => {
      const r = await fetch("/api/v1/documents", { credentials: "same-origin" });
      return (await r.json()) as { items: Array<{ id: string; title: string }> };
    });
    const docId = docsList.items.find((d) => d.title === "Architecture Guide")?.id;
    expect(docId).toBeTruthy();

    // 3. Open Chunk Viewer and verify accessible dialog, provenance, and Escape focus return.
    const viewChunksBtn = docRow.getByRole("button", { name: "View chunks" });
    await viewChunksBtn.click();

    const dialog = pageA.getByRole("dialog", { name: /chunks: architecture guide/i });
    await expect(dialog).toBeVisible();
    await expect(dialog.getByText("Version v1")).toBeVisible();
    await expect(dialog.getByText(/\/ 512 tokens/)).toBeVisible();
    await expect(dialog.getByText("Architecture").first()).toBeVisible();
    await expect(dialog.getByText(/MindVault uses Postgres and Valkey/)).toBeVisible();

    await pageA.keyboard.press("Escape");
    await expect(dialog).toBeHidden();
    await expect(viewChunksBtn).toBeFocused();

    // 4. Reprocess document and wait for visible "Ready · v2".
    await docRow.getByRole("button", { name: "Reprocess" }).click();
    await expect(docRow.getByText("Ready · v2")).toBeVisible({ timeout: 30_000 });

    // 5. Upload a scanned/empty PDF and wait for deterministic failure + readable error.
    await pageA.locator("#doc-file").setInputFiles({
      name: "scanned-empty.pdf",
      mimeType: "application/pdf",
      buffer: buildEmptyPdfBuffer(),
    });
    await pageA.getByLabel("Title (optional)").fill("Scanned Empty PDF");
    await pageA.getByRole("button", { name: "Upload" }).click();

    const scanRow = pageA.locator("li", { hasText: "Scanned Empty PDF" });
    await expect(scanRow).toBeVisible();
    await expect(scanRow.getByText("Failed", { exact: true })).toBeVisible({ timeout: 30_000 });
    await expect(scanRow.getByRole("alert")).toContainText("NO_EXTRACTABLE_TEXT");

    // 6. Cross-user isolation: User B gets 404 on User A's /chunks and /reprocess.
    const contextB = await browser.newContext();
    const pageB = await contextB.newPage();
    const emailB = uniqueEmail("ingest-b");
    await pageB.goto("/register");
    await pageB.getByLabel("Email").fill(emailB);
    await pageB.getByLabel("Password").fill(PASSWORD);
    await pageB.getByRole("button", { name: "Create account" }).click();
    await expect(pageB).toHaveURL(/\/documents$/);

    const crossStatuses = await pageB.evaluate(async (targetId: string) => {
      const cRes = await fetch(`/api/v1/documents/${targetId}/chunks`, {
        credentials: "same-origin",
      });
      const rRes = await fetch(`/api/v1/documents/${targetId}/reprocess`, {
        method: "POST",
        credentials: "same-origin",
      });
      return { chunks: cRes.status, reprocess: rRes.status };
    }, docId as string);
    expect(crossStatuses.chunks).toBe(404);
    expect(crossStatuses.reprocess).toBe(404);

    await contextA.close();
    await contextB.close();
  });
});
