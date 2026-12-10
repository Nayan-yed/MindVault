import { expect, test } from "@playwright/test";

const PASSWORD = "Playwright-Strong-Password-2026!";

function uniqueEmail(prefix: string): string {
  return `${prefix}-${Date.now()}-${Math.floor(Math.random() * 100_000)}@example.com`;
}

test.describe("Phase 4.6 Chat UI (non-streaming)", () => {
  test("consent flow, grounded answer with citation link, follow-up, error+retry, refusal, XSS escaping, and delete", async ({
    browser,
  }) => {
    const context = await browser.newContext();
    const page = await context.newPage();

    // 1. Register an ephemeral user and ingest one tiny synthetic document.
    const email = uniqueEmail("chat-ui");
    await page.goto("/register");
    await page.getByLabel("Email").fill(email);
    await page.getByLabel("Password").fill(PASSWORD);
    await page.getByRole("button", { name: "Create account" }).click();
    await expect(page).toHaveURL(/\/documents$/);

    const syntheticDoc =
      "MindVault synthetic handbook: Raft elects a leader using randomized election timeouts.";
    await page.locator("#doc-file").setInputFiles({
      name: "chat-fixture.txt",
      mimeType: "text/plain",
      buffer: Buffer.from(syntheticDoc, "utf-8"),
    });
    await page.getByLabel("Title (optional)").fill("Chat E2E Handbook");
    await page.getByRole("button", { name: "Upload" }).click();

    const docRow = page.locator("li", { hasText: "Chat E2E Handbook" });
    await expect(docRow).toBeVisible();
    await expect(docRow).toContainText("Ready · v1", { timeout: 60_000 });

    // 2. Navigate to /chat via main nav.
    await page.getByRole("link", { name: "Chat" }).click();
    await expect(page).toHaveURL(/\/chat$/);
    await expect(page.getByTestId("consent-toggle-button")).toHaveText("Cloud AI: Off");

    // 3. Consent flow: first submit opens explicit consent dialog; Cancel preserves draft.
    const composer = page.getByTestId("chat-composer");
    await composer.fill("How does Raft elect a leader?");
    await page.getByTestId("chat-send-button").click();

    const consentDialog = page.getByTestId("consent-dialog");
    await expect(consentDialog).toBeVisible();
    await expect(consentDialog).toContainText("Google's free-tier Gemini API");
    await expect(consentDialog).toContainText("human reviewers");

    await consentDialog.getByRole("button", { name: "Cancel" }).click();
    await expect(consentDialog).toBeHidden();
    await expect(composer).toHaveValue("How does Raft elect a leader?");

    // 4. Enable consent -> PATCH /users/me -> sends real question to FakeLLMProvider -> grounded answer.
    await page.getByTestId("chat-send-button").click();
    await expect(consentDialog).toBeVisible();
    await page.getByTestId("consent-enable-button").click();
    await expect(consentDialog).toBeHidden();
    await expect(page.getByTestId("consent-toggle-button")).toHaveText("Cloud AI: On");

    await expect(page.getByTestId("chat-message-assistant").first()).toBeVisible({
      timeout: 30_000,
    });
    await expect(page.getByTestId("active-conversation-title")).toContainText(
      "How does Raft elect a leader?",
    );

    // Citation chip and Sources link are present and navigate to /documents?doc=...
    await expect(page.getByTestId("citation-chip-c1").first()).toBeVisible();
    const sourceLink = page.getByTestId("citation-source-c1").first();
    await expect(sourceLink).toContainText("Chat E2E Handbook");
    await sourceLink.click();
    await expect(page).toHaveURL(/\/documents\?doc=/);
    await expect(page.getByRole("dialog", { name: /Chunks: Chat E2E Handbook/ })).toBeVisible({
      timeout: 15_000,
    });
    await page.getByRole("button", { name: "Close" }).click();

    // 5. Return to /chat and send a follow-up in the same conversation.
    await page.getByRole("link", { name: "Chat" }).click();
    await expect(page).toHaveURL(/\/chat$/);
    await expect(page.getByTestId("chat-message-assistant")).toHaveCount(1, { timeout: 15_000 });

    await page.getByTestId("chat-composer").fill("What timeout mechanism is used?");
    await page.getByTestId("chat-send-button").click();
    await expect(page.getByTestId("chat-message-assistant")).toHaveCount(2, { timeout: 30_000 });
    await expect(page.getByTestId("chat-message-user")).toHaveCount(2);

    // 6. Error -> Retry flow (503 once, then real success; zero duplicate user messages).
    let failNext503 = true;
    await page.route("**/api/v1/conversations/*/messages", async (route) => {
      if (route.request().method() === "POST" && failNext503) {
        failNext503 = false;
        await route.fulfill({
          status: 503,
          contentType: "application/json",
          body: JSON.stringify({
            error: { code: "llm_unavailable", message: "Upstream unavailable" },
          }),
        });
        return;
      }
      await route.continue();
    });

    await page.getByTestId("chat-composer").fill("Trigger transient 503 then retry");
    await page.getByTestId("chat-send-button").click();
    await expect(page.getByTestId("chat-error-panel")).toBeVisible();
    await expect(page.getByTestId("chat-loading-indicator")).toHaveCount(0);
    await expect(page.getByTestId("chat-retry-button")).toBeVisible();

    await page.getByTestId("chat-retry-button").click();
    await expect(page.getByTestId("chat-error-panel")).toHaveCount(0);
    await expect(page.getByTestId("chat-message-assistant")).toHaveCount(3, { timeout: 30_000 });
    await expect(page.getByTestId("chat-message-user")).toHaveCount(3);
    await page.unroute("**/api/v1/conversations/*/messages");

    // 7. Truncation retry cap: first 502 shows Retry; second 502 shows 'Try rephrasing' without Retry.
    await page.route("**/api/v1/conversations/*/messages", async (route) => {
      if (route.request().method() === "POST") {
        await route.fulfill({
          status: 502,
          contentType: "application/json",
          body: JSON.stringify({
            error: { code: "llm_output_truncated", message: "Truncated" },
          }),
        });
        return;
      }
      await route.continue();
    });

    await page.getByTestId("chat-composer").fill("Long truncated question");
    await page.getByTestId("chat-send-button").click();
    await expect(page.getByTestId("chat-retry-button")).toBeVisible();
    await page.getByTestId("chat-retry-button").click();
    await expect(page.getByTestId("chat-error-panel")).toContainText(/rephras/i);
    await expect(page.getByTestId("chat-retry-button")).toHaveCount(0);
    await page.unroute("**/api/v1/conversations/*/messages");

    // 8. Refusal rendering (calm card, no citations) + XSS payload + removed citation.
    let mockStep = 0;
    await page.route("**/api/v1/conversations/*/messages", async (route) => {
      if (route.request().method() !== "POST") {
        await route.continue();
        return;
      }
      mockStep += 1;
      const now = new Date().toISOString();
      if (mockStep === 1) {
        await route.fulfill({
          status: 201,
          contentType: "application/json",
          body: JSON.stringify({
            user_message: {
              id: "u-refusal",
              seq: 90,
              conversation_id: "c",
              role: "user",
              content: "Unanswerable topic?",
              status: "complete",
              verdict: null,
              model_id: null,
              prompt_tokens: null,
              completion_tokens: null,
              thinking_tokens: null,
              latency_ms: null,
              citations: [],
              created_at: now,
            },
            assistant_message: {
              id: "a-refusal",
              seq: 91,
              conversation_id: "c",
              role: "assistant",
              content:
                "The retrieved passages do not contain enough information to answer this question.",
              status: "refused",
              verdict: "unanswerable",
              model_id: "fake-llm-v1",
              prompt_tokens: 50,
              completion_tokens: 12,
              thinking_tokens: 0,
              latency_ms: 15,
              citations: [],
              created_at: now,
            },
          }),
        });
        return;
      }

      await route.fulfill({
        status: 201,
        contentType: "application/json",
        body: JSON.stringify({
          user_message: {
            id: "u-xss",
            seq: 92,
            conversation_id: "c",
            role: "user",
            content: "Render XSS safely?",
            status: "complete",
            verdict: null,
            model_id: null,
            prompt_tokens: null,
            completion_tokens: null,
            thinking_tokens: null,
            latency_ms: null,
            citations: [],
            created_at: now,
          },
          assistant_message: {
            id: "a-xss",
            seq: 93,
            conversation_id: "c",
            role: "assistant",
            content:
              '<script>window.__mvXss=1;</script><img src=x onerror="window.__mvXss=2"> Safe answer [c1].',
            status: "complete",
            verdict: "answerable",
            model_id: "fake-llm-v1",
            prompt_tokens: 50,
            completion_tokens: 15,
            thinking_tokens: 0,
            latency_ms: 12,
            citations: [
              {
                document_id: "00000000-0000-0000-0000-000000000001",
                document_title_snapshot: "Deleted Doc",
                document_version: 1,
                page_start: 4,
                page_end: 4,
                marker: "c1",
                source_status: "removed",
              },
            ],
            created_at: now,
          },
        }),
      });
    });

    await page.getByTestId("chat-composer").fill("Unanswerable topic?");
    await page.getByTestId("chat-send-button").click();
    const refusedCard = page.getByTestId("chat-message-refused");
    await expect(refusedCard).toBeVisible();
    await expect(refusedCard).toContainText("Not answered from your documents");
    await expect(refusedCard.getByTestId("citation-sources")).toHaveCount(0);

    await page.getByTestId("chat-composer").fill("Render XSS safely?");
    await page.getByTestId("chat-send-button").click();
    const lastAssistant = page.getByTestId("chat-message-assistant").last();
    await expect(lastAssistant).toContainText("<script>window.__mvXss=1;</script>");
    await expect(lastAssistant).toContainText('<img src=x onerror="window.__mvXss=2">');
    await expect(lastAssistant.getByTestId("citation-removed-c1")).toContainText(
      "document removed",
    );
    await expect(lastAssistant.locator("script")).toHaveCount(0);
    await expect(lastAssistant.locator("img")).toHaveCount(0);
    const xssFlag = await page.evaluate(
      () => (window as unknown as { __mvXss?: unknown }).__mvXss,
    );
    expect(xssFlag).toBeUndefined();
    await page.unroute("**/api/v1/conversations/*/messages");

    // 9. Turn consent off again and delete the conversation.
    await page.getByTestId("consent-toggle-button").click();
    await expect(page.getByTestId("consent-toggle-button")).toHaveText("Cloud AI: Off");

    const deleteBtn = page.locator('[data-testid^="delete-conversation-"]').first();
    await deleteBtn.click();
    await expect(page.getByTestId("conversation-list")).toHaveCount(0);

    await context.close();
  });
});
