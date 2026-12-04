import fs from "node:fs";
import path from "node:path";
import { expect, test } from "@playwright/test";

const PASSWORD = "Playwright-Strong-Password-2026!";
const SCREENSHOT_DIR = process.env.E2E_SCREENSHOT_DIR ?? "";

function uniqueEmail(prefix: string): string {
  return `${prefix}-${Date.now()}-${Math.floor(Math.random() * 100_000)}@example.com`;
}

async function saveShot(page: import("@playwright/test").Page, filename: string): Promise<void> {
  if (!SCREENSHOT_DIR) return;
  fs.mkdirSync(SCREENSHOT_DIR, { recursive: true });
  await page.screenshot({ path: path.join(SCREENSHOT_DIR, filename), fullPage: true });
}

test.describe("MindVault AI Minimal UI", () => {
  test("full two-user flow, HttpOnly cookies, download, collections, and isolation", async ({
    browser,
  }) => {
    const contextA = await browser.newContext();
    const pageA = await contextA.newPage();

    // 1. Visit login & register pages (capture screenshots).
    await pageA.goto("/login");
    await expect(pageA.getByRole("heading", { name: /sign in to mindvault/i })).toBeVisible();
    await saveShot(pageA, "01-login.png");

    await pageA.goto("/register");
    await expect(pageA.getByRole("heading", { name: /create your mindvault/i })).toBeVisible();
    await saveShot(pageA, "02-register.png");

    // 2. Register User A.
    const emailA = uniqueEmail("user-a");
    await pageA.getByLabel("Email").fill(emailA);
    await pageA.getByLabel("Display name (optional)").fill("Alice");
    await pageA.getByLabel("Password").fill(PASSWORD);
    await pageA.getByRole("button", { name: "Create account" }).click();

    await expect(pageA).toHaveURL(/\/documents$/);
    await expect(pageA.getByTestId("current-user-email")).toContainText(emailA);

    // 3. Verify no auth tokens are readable via document.cookie.
    const jsCookies = await pageA.evaluate(() => document.cookie);
    expect(jsCookies).not.toContain("mv_access");
    expect(jsCookies).not.toContain("mv_refresh");

    // 4. Client-side pre-check rejects unsupported extension immediately.
    await pageA.locator("#doc-file").setInputFiles({
      name: "bad.exe",
      mimeType: "application/octet-stream",
      buffer: Buffer.from("MZ"),
    });
    await pageA.getByRole("button", { name: "Upload" }).click();
    await expect(pageA.locator("main [role='alert']")).toContainText("Unsupported file type");

    // 5. Upload a valid text file.
    const fileContent = "MindVault E2E document content\nLine 2";
    await pageA.locator("#doc-file").setInputFiles({
      name: "notes.txt",
      mimeType: "text/plain",
      buffer: Buffer.from(fileContent, "utf-8"),
    });
    await pageA.getByLabel("Title (optional)").fill("Architecture Notes");
    await pageA.getByRole("button", { name: "Upload" }).click();

    await expect(pageA.getByText("Architecture Notes", { exact: true })).toBeVisible();
    await saveShot(pageA, "03-documents.png");

    // 6. Duplicate upload returns 409 error banner.
    await pageA.locator("#doc-file").setInputFiles({
      name: "notes-copy.txt",
      mimeType: "text/plain",
      buffer: Buffer.from(fileContent, "utf-8"),
    });
    await pageA.getByRole("button", { name: "Upload" }).click();
    await expect(pageA.locator("main [role='alert']")).toContainText("Duplicate document");

    // 7. Rename document.
    await pageA.getByRole("button", { name: "Rename" }).click();
    await pageA.getByLabel("New title").fill("Updated Architecture Notes");
    await pageA.getByRole("button", { name: "Save" }).click();
    await expect(pageA.getByText("Updated Architecture Notes", { exact: true })).toBeVisible();

    // 8. Download document and verify exact byte content.
    const downloadPromise = pageA.waitForEvent("download");
    await pageA.getByRole("button", { name: "Download" }).click();
    const download = await downloadPromise;
    expect(download.suggestedFilename()).toBe("notes.txt");
    const downloadedPath = await download.path();
    expect(downloadedPath).toBeTruthy();
    expect(fs.readFileSync(downloadedPath!, "utf-8")).toBe(fileContent);

    // 9. Collections: create, edit, add doc, screenshot, remove doc, delete.
    await pageA.getByRole("link", { name: "Collections" }).click();
    await expect(pageA).toHaveURL(/\/collections$/);

    await pageA.getByLabel("Name", { exact: true }).fill("Core Reading");
    await pageA.getByLabel("Description (optional)").fill("System design notes");
    await pageA.getByRole("button", { name: "Create" }).click();
    await expect(pageA.getByText("Core Reading", { exact: true })).toBeVisible();

    await pageA.getByRole("button", { name: "Edit" }).click();
    await pageA.getByLabel("Collection name").fill("Core Architecture");
    await pageA.getByRole("button", { name: "Save" }).click();
    await expect(pageA.getByText("Core Architecture", { exact: true })).toBeVisible();

    await pageA.getByLabel("Add document").selectOption({ index: 1 });
    await pageA.getByRole("button", { name: "Add", exact: true }).click();
    await expect(pageA.getByText("Added document to collection.")).toBeVisible();
    await saveShot(pageA, "04-collections.png");

    await pageA.getByRole("button", { name: "Remove" }).click();
    await expect(pageA.getByText("No documents in this collection yet.")).toBeVisible();

    await pageA.getByRole("button", { name: "Delete" }).click();
    await expect(pageA.getByText("No collections yet.")).toBeVisible();

    // 10. Delete document, log out, and confirm protected route redirects to /login.
    await pageA.getByRole("link", { name: "Documents" }).click();
    await pageA.getByRole("button", { name: "Delete" }).click();
    await expect(pageA.getByText("No documents yet.")).toBeVisible();

    await pageA.getByRole("button", { name: "Log out" }).click();
    await expect(pageA).toHaveURL(/\/login$/);

    await pageA.goto("/documents");
    await expect(pageA).toHaveURL(/\/login$/);
    await contextA.close();

    // 11. User B in an isolated browser context sees zero data from User A.
    const contextB = await browser.newContext();
    const pageB = await contextB.newPage();
    await pageB.goto("/register");
    const emailB = uniqueEmail("user-b");
    await pageB.getByLabel("Email").fill(emailB);
    await pageB.getByLabel("Password").fill(PASSWORD);
    await pageB.getByRole("button", { name: "Create account" }).click();
    await expect(pageB).toHaveURL(/\/documents$/);
    await expect(pageB.getByText("No documents yet.")).toBeVisible();
    await contextB.close();
  });

  test("two tabs refreshing at once send exactly one /refresh and both succeed", async ({
    browser,
  }) => {
    const context = await browser.newContext();
    const tab1 = await context.newPage();
    const tab2 = await context.newPage();

    await tab1.goto("/register");
    await tab1.getByLabel("Email").fill(uniqueEmail("two-tab"));
    await tab1.getByLabel("Password").fill(PASSWORD);
    await tab1.getByRole("button", { name: "Create account" }).click();
    await expect(tab1).toHaveURL(/\/documents$/);

    await tab2.goto("/documents");
    await expect(tab2.getByRole("heading", { name: "Documents", exact: true })).toBeVisible();

    // Expire ONLY mv_access so both tabs hit 401 and need a refresh.
    await context.clearCookies({ name: "mv_access" });

    let refreshCount = 0;
    await context.route("**/api/v1/auth/refresh", async (route) => {
      refreshCount += 1;
      // Delay refresh slightly so both tabs overlap deterministically.
      await new Promise((r) => setTimeout(r, 200));
      await route.continue();
    });

    const [res1, res2] = await Promise.all([
      tab1.waitForResponse((r) => r.url().includes("/api/v1/documents") && r.status() === 200),
      tab2.waitForResponse((r) => r.url().includes("/api/v1/documents") && r.status() === 200),
      tab1.getByRole("button", { name: "Refresh list" }).click(),
      tab2.getByRole("button", { name: "Refresh list" }).click(),
    ]);

    expect(res1.status()).toBe(200);
    expect(res2.status()).toBe(200);
    expect(refreshCount).toBe(1);
    await expect(tab1).toHaveURL(/\/documents$/);
    await expect(tab2).toHaveURL(/\/documents$/);

    await context.close();
  });

  test("logout during refresh serializes cleanly and logs out both tabs", async ({ browser }) => {
    const context = await browser.newContext();
    const tab1 = await context.newPage();
    const tab2 = await context.newPage();

    await tab1.goto("/register");
    await tab1.getByLabel("Email").fill(uniqueEmail("logout-race"));
    await tab1.getByLabel("Password").fill(PASSWORD);
    await tab1.getByRole("button", { name: "Create account" }).click();
    await expect(tab1).toHaveURL(/\/documents$/);

    await tab2.goto("/documents");
    await expect(tab2.getByRole("heading", { name: "Documents", exact: true })).toBeVisible();

    await context.clearCookies({ name: "mv_access" });

    let refreshStarted!: () => void;
    const refreshStartedPromise = new Promise<void>((resolve) => {
      refreshStarted = resolve;
    });

    await context.route("**/api/v1/auth/refresh", async (route) => {
      refreshStarted();
      await new Promise((r) => setTimeout(r, 250));
      await route.continue();
    });

    // Tab 1 triggers refresh (holding the Web Lock); as soon as refresh starts, Tab 2 logs out.
    const refreshClick = tab1.getByRole("button", { name: "Refresh list" }).click();
    await refreshStartedPromise;
    await tab2.getByRole("button", { name: "Log out" }).click();
    await refreshClick;

    await expect(tab1).toHaveURL(/\/login$/);
    await expect(tab2).toHaveURL(/\/login$/);
    await context.close();
  });

  test("temporary 503 during refresh keeps session and allows retry", async ({ browser }) => {
    const context = await browser.newContext();
    const page = await context.newPage();

    await page.goto("/register");
    await page.getByLabel("Email").fill(uniqueEmail("temp-503"));
    await page.getByLabel("Password").fill(PASSWORD);
    await page.getByRole("button", { name: "Create account" }).click();
    await expect(page).toHaveURL(/\/documents$/);

    await context.clearCookies({ name: "mv_access" });

    // Intercept /refresh once with 503 Service Unavailable.
    let failOnce = true;
    await context.route("**/api/v1/auth/refresh", async (route) => {
      if (failOnce) {
        failOnce = false;
        await route.fulfill({
          status: 503,
          contentType: "application/json",
          body: JSON.stringify({
            error: { code: "service_unavailable", message: "Temporary outage" },
          }),
        });
        return;
      }
      await route.continue();
    });

    await page.getByRole("button", { name: "Refresh list" }).click();
    await expect(page.locator("main [role='alert']")).toContainText("Temporary outage");
    // Session must be kept — user stays on /documents and can click Retry.
    await expect(page).toHaveURL(/\/documents$/);

    await page.getByRole("button", { name: "Retry" }).click();
    await expect(page.locator("main [role='alert']")).toHaveCount(0);
    await expect(page).toHaveURL(/\/documents$/);

    await context.close();
  });

  test("switching users in one tab clears stale data and reloads user in the other tab", async ({
    browser,
  }) => {
    const context = await browser.newContext();
    const tab1 = await context.newPage();
    const tab2 = await context.newPage();

    const emailA = uniqueEmail("switch-a");
    await tab1.goto("/register");
    await tab1.getByLabel("Email").fill(emailA);
    await tab1.getByLabel("Password").fill(PASSWORD);
    await tab1.getByRole("button", { name: "Create account" }).click();
    await expect(tab1).toHaveURL(/\/documents$/);

    // Upload a doc as User A.
    await tab1.locator("#doc-file").setInputFiles({
      name: "secret-a.txt",
      mimeType: "text/plain",
      buffer: Buffer.from("User A private note", "utf-8"),
    });
    await tab1.getByLabel("Title (optional)").fill("User A Private Note");
    await tab1.getByRole("button", { name: "Upload" }).click();
    await expect(tab1.getByText("User A Private Note", { exact: true })).toBeVisible();

    // Open Tab 2 as User A, then log out and register User B.
    await tab2.goto("/documents");
    await expect(tab2.getByText("User A Private Note", { exact: true })).toBeVisible();

    await tab2.getByRole("button", { name: "Log out" }).click();
    await expect(tab2).toHaveURL(/\/login$/);
    await expect(tab1).toHaveURL(/\/login$/);

    const emailB = uniqueEmail("switch-b");
    await tab2.goto("/register");
    await tab2.getByLabel("Email").fill(emailB);
    await tab2.getByLabel("Password").fill(PASSWORD);
    await tab2.getByRole("button", { name: "Create account" }).click();
    await expect(tab2).toHaveURL(/\/documents$/);

    // Tab 1 receives login broadcast, redirects/loads User B, and NEVER shows User A's doc.
    await expect(tab1).toHaveURL(/\/documents$/);
    await expect(tab1.getByTestId("current-user-email")).toContainText(emailB);
    await expect(tab1.getByText("User A Private Note")).toHaveCount(0);
    await expect(tab1.getByText("No documents yet.")).toBeVisible();

    await context.close();
  });

  test("long document titles and filenames stay within cards at 1920px and 375px mobile", async ({
    browser,
  }) => {
    const context = await browser.newContext({ viewport: { width: 1920, height: 1080 } });
    const page = await context.newPage();

    await page.goto("/register");
    await page.getByLabel("Email").fill(uniqueEmail("long-title"));
    await page.getByLabel("Password").fill(PASSWORD);
    await page.getByRole("button", { name: "Create account" }).click();
    await expect(page).toHaveURL(/\/documents$/);

    const longFilename =
      "very_long_research_paper_on_distributed_vector_retrieval_and_knowledge_graphs_2026_final_v2.pdf";
    const longTitle =
      "Comprehensive Architectural Analysis of Distributed Hybrid Search, Knowledge Graphs, and Multi-Agent Retrieval Pipelines (2026 Edition)";

    await page.locator("#doc-file").setInputFiles({
      name: longFilename,
      mimeType: "application/pdf",
      buffer: Buffer.from("%PDF-1.7\n%Long title overflow regression test\n", "utf-8"),
    });
    await page.getByLabel("Title (optional)").fill(longTitle);
    await page.getByRole("button", { name: "Upload" }).click();
    await expect(page.getByText(longTitle, { exact: true })).toBeVisible();

    // Verify no horizontal overflow on /documents at 1920px.
    const docsOverflow1920 = await page.evaluate(
      () => document.documentElement.scrollWidth > window.innerWidth,
    );
    expect(docsOverflow1920).toBe(false);

    // Go to /collections, create a collection, and check the "Add document" select stays inside the card.
    await page.getByRole("link", { name: "Collections" }).click();
    await expect(page).toHaveURL(/\/collections$/);
    await page.getByLabel("Name", { exact: true }).fill("Long Titles Reading List");
    await page.getByRole("button", { name: "Create" }).click();
    await expect(page.getByText("Long Titles Reading List", { exact: true })).toBeVisible();

    const card = page.getByTestId("collection-members-card");
    const select = page.locator("#add-doc-select");
    await expect(select).toBeVisible();

    const cardBox1920 = await card.boundingBox();
    const selectBox1920 = await select.boundingBox();
    expect(cardBox1920).not.toBeNull();
    expect(selectBox1920).not.toBeNull();
    expect(selectBox1920!.x + selectBox1920!.width).toBeLessThanOrEqual(
      cardBox1920!.x + cardBox1920!.width + 1,
    );

    const colsOverflow1920 = await page.evaluate(
      () => document.documentElement.scrollWidth > window.innerWidth,
    );
    expect(colsOverflow1920).toBe(false);
    await saveShot(page, "05-collections-long-title-1920.png");

    // Add the long-titled document to the collection and verify member item also stays inside.
    await select.selectOption({ index: 1 });
    await page.getByRole("button", { name: "Add", exact: true }).click();
    await expect(page.getByText("Added document to collection.")).toBeVisible();

    // Check narrow mobile viewport (375x812) on both /collections and /documents.
    await page.setViewportSize({ width: 375, height: 812 });
    await expect(card).toBeVisible();
    const colsOverflowMobile = await page.evaluate(
      () => document.documentElement.scrollWidth > window.innerWidth,
    );
    expect(colsOverflowMobile).toBe(false);
    await saveShot(page, "06-collections-long-title-mobile.png");

    await page.getByRole("link", { name: "Documents" }).click();
    await expect(page).toHaveURL(/\/documents$/);
    await expect(
      page
        .locator("section[aria-labelledby='documents-list-heading']")
        .getByText(longTitle, { exact: true }),
    ).toBeVisible();
    const docsOverflowMobile = await page.evaluate(
      () => document.documentElement.scrollWidth > window.innerWidth,
    );
    expect(docsOverflowMobile).toBe(false);

    await context.close();
  });
});
