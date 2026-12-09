import { expect, test } from "@playwright/test";

const PASSWORD = "Playwright-Strong-Password-2026!";

function uniqueEmail(prefix: string): string {
  return `${prefix}-${Date.now()}-${Math.floor(Math.random() * 100_000)}@example.com`;
}

test.describe("Phase 3.5 Search UI & E2E", () => {
  test("ingest synthetic doc, semantic & keyword search, XSS escaping, filters, privacy, and error states", async ({
    browser,
  }) => {
    const context = await browser.newContext();
    const page = await context.newPage();

    const consoleMessages: string[] = [];
    page.on("console", (msg) => {
      consoleMessages.push(msg.text());
    });

    // 1. Register an ephemeral user.
    const email = uniqueEmail("search-ui");
    await page.goto("/register");
    await page.getByLabel("Email").fill(email);
    await page.getByLabel("Password").fill(PASSWORD);
    await page.getByRole("button", { name: "Create account" }).click();
    await expect(page).toHaveURL(/\/documents$/);

    // 2. Upload a tiny synthetic text doc containing HTML/script tags to test plain-text escaping.
    const syntheticBody = [
      "Quantum photonics calibration protocol for MindVault search testing.",
      "Literal tags: <script>alert('xss')</script> and <b>bold-tag</b> must render escaped.",
    ].join("\n\n");

    await page.locator("#doc-file").setInputFiles({
      name: "search-fixture.txt",
      mimeType: "text/plain",
      buffer: Buffer.from(syntheticBody, "utf-8"),
    });
    await page.getByLabel("Title (optional)").fill("Search E2E Fixture");
    await page.getByRole("button", { name: "Upload" }).click();

    const docRow = page.locator("li", { hasText: "Search E2E Fixture" });
    await expect(docRow).toBeVisible();
    await expect(docRow).toContainText("Ready · v1", { timeout: 60_000 });

    // 3. Navigate to /search via top nav.
    await page.getByRole("link", { name: "Search" }).click();
    await expect(page).toHaveURL(/\/search$/);

    // Track POST /api/v1/search requests to verify explicit-submit-only (no search-as-you-type).
    let searchRequestCount = 0;
    page.on("request", (req) => {
      if (req.url().includes("/api/v1/search") && req.method() === "POST") {
        searchRequestCount += 1;
      }
    });

    const secretQuery = "quantum photonics calibration";
    const queryInput = page.getByLabel("Search your documents");
    await queryInput.fill(secretQuery);
    await page.waitForTimeout(300);
    expect(searchRequestCount).toBe(0);

    // 4. Submit Semantic search (default mode).
    await page.getByRole("button", { name: "Search" }).click();
    await expect(page.getByTestId("search-results-list")).toBeVisible({ timeout: 30_000 });
    expect(searchRequestCount).toBe(1);

    // Static semantic helper is shown.
    await expect(
      page.getByText("Closest matching passages, not guaranteed answers."),
    ).toBeVisible();

    const firstResult = page.getByTestId("search-result-item").first();
    await expect(firstResult.getByTestId("search-result-rank")).toHaveText("#1");
    await expect(firstResult.getByRole("link", { name: "Search E2E Fixture" })).toBeVisible();

    // Plain-text escaping check: literal <script> and <b> appear as text, NOT DOM elements.
    const snippetEl = firstResult.getByTestId("search-result-snippet");
    await expect(snippetEl).toContainText("<script>alert('xss')</script>");
    await expect(snippetEl).toContainText("<b>bold-tag</b>");
    expect(await snippetEl.locator("script").count()).toBe(0);
    expect(await snippetEl.locator("b").count()).toBe(0);

    // Privacy: URL must NEVER contain the query text.
    expect(page.url().toLowerCase()).not.toContain("quantum");
    expect(page.url().toLowerCase()).not.toContain("photonics");

    // 5. Page-range filter is visible ONLY when a single document is selected.
    await expect(page.locator("#search-filter-page-start")).toHaveCount(0);
    await expect(page.locator("#search-filter-page-end")).toHaveCount(0);

    await page.getByLabel("Document (optional)").selectOption({ label: "Search E2E Fixture" });
    await expect(page.locator("#search-filter-page-start")).toBeVisible();
    await expect(page.locator("#search-filter-page-end")).toBeVisible();

    await page.getByLabel("Document (optional)").selectOption("");
    await expect(page.locator("#search-filter-page-start")).toHaveCount(0);

    // 6. Keyword (exact words) mode: hit + empty state with tailored hint.
    await page.getByLabel("Keyword (exact words)").check();
    await expect(
      page.getByText("Matches passages containing all words; use quotes for exact phrases."),
    ).toBeVisible();

    await queryInput.fill('"quantum photonics"');
    await page.getByRole("button", { name: "Search" }).click();
    await expect(page.getByTestId("search-results-list")).toBeVisible();
    await expect(
      page.getByTestId("search-result-item").first().getByRole("link", { name: "Search E2E Fixture" }),
    ).toBeVisible();

    await queryInput.fill("quantum nonexistenttermxyz999");
    await page.getByRole("button", { name: "Search" }).click();
    await expect(page.getByTestId("search-empty")).toBeVisible();
    await expect(page.getByTestId("search-empty")).toContainText("No matching passages found.");
    await expect(page.getByTestId("search-empty")).toContainText(
      "Keyword mode requires all words to appear in a single passage",
    );

    // 7. Click result link -> opens /documents?doc=... with ChunkViewerDrawer.
    await page.getByLabel("Semantic").check();
    await queryInput.fill(secretQuery);
    await page.getByRole("button", { name: "Search" }).click();
    await expect(page.getByTestId("search-results-list")).toBeVisible();

    await page
      .getByTestId("search-result-item")
      .first()
      .getByRole("link", { name: "Search E2E Fixture" })
      .click();
    await expect(page).toHaveURL(/\/documents\?doc=/);
    expect(page.url().toLowerCase()).not.toContain("quantum");
    await expect(page.getByRole("dialog")).toBeVisible({ timeout: 15_000 });
    await expect(page.getByRole("heading", { name: /Chunks: Search E2E Fixture/ })).toBeVisible();

    // 8. Error states on /search (422 query_too_long, 503 model_unavailable, 403, network error).
    await page.getByRole("button", { name: "Close" }).click();
    await page.getByRole("link", { name: "Search" }).click();
    await expect(page).toHaveURL(/\/search$/);

    // 422 query_too_long
    await page.route("**/api/v1/search", (route) =>
      route.fulfill({
        status: 422,
        contentType: "application/json",
        body: JSON.stringify({
          error: {
            code: "query_too_long",
            message: "Query exceeds the maximum embedding token limit of 512 tokens",
          },
        }),
      }),
    );
    await queryInput.fill(secretQuery);
    await page.getByRole("button", { name: "Search" }).click();
    await expect(page.locator("main [role='alert']")).toContainText("too long");
    await expect(queryInput).toHaveValue(secretQuery);
    await page.unroute("**/api/v1/search");

    // 503 model_unavailable
    await page.route("**/api/v1/search", (route) =>
      route.fulfill({
        status: 503,
        contentType: "application/json",
        body: JSON.stringify({
          error: {
            code: "model_unavailable",
            message: "Embedding model is unavailable for vector search",
          },
        }),
      }),
    );
    await page.getByRole("button", { name: "Search" }).click();
    await expect(page.locator("main [role='alert']")).toContainText(
      "Semantic search model is currently unavailable",
    );
    await expect(page.getByRole("button", { name: "Retry" })).toBeVisible();
    await page.unroute("**/api/v1/search");

    // 403 rejected
    await page.route("**/api/v1/search", (route) =>
      route.fulfill({
        status: 403,
        contentType: "application/json",
        body: JSON.stringify({
          error: { code: "origin_not_allowed", message: "Origin not allowed" },
        }),
      }),
    );
    await page.getByRole("button", { name: "Search" }).click();
    await expect(page.locator("main [role='alert']")).toContainText("403");
    await page.unroute("**/api/v1/search");

    // Network error
    await page.route("**/api/v1/search", (route) => route.abort("failed"));
    await page.getByRole("button", { name: "Search" }).click();
    await expect(page.locator("main [role='alert']")).toBeVisible();
    await expect(page.getByRole("button", { name: "Retry" })).toBeVisible();
    await page.unroute("**/api/v1/search");

    // Final privacy assertion: no console message ever contained the query text.
    for (const msg of consoleMessages) {
      expect(msg.toLowerCase()).not.toContain("quantum photonics");
      expect(msg.toLowerCase()).not.toContain("nonexistenttermxyz999");
    }

    await context.close();
  });
});
