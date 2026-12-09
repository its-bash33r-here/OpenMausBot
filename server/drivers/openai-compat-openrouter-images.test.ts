import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { recordEvents } from "../testing/events.ts";
import { TEXT_ONLY_ATTACHMENT_NOTE } from "./openai-chat-prompts.ts";
import { rejectsImageInput } from "./openai-chat-refusals.ts";
import { OpenAICompatDriver } from "./openai-compat.ts";

afterEach(() => { vi.unstubAllGlobals(); });

const PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jBv0AAAAASUVORK5CYII=";

function sseDone(text = "Seen") {
  return new Response(`data: {"choices":[{"delta":{"content":${JSON.stringify(text)}},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n`,
    { headers: { "content-type": "text/event-stream" } });
}

function makeTempImage(prefix: string) {
  const directory = mkdtempSync(join(tmpdir(), prefix));
  const path = join(directory, "input.png");
  const bytes = Buffer.from(PNG, "base64");
  writeFileSync(path, bytes);
  return { directory, image: { path, mime: "image/png" as const, bytes: bytes.length } };
}

describe("OpenRouter image input", () => {
  it("sends images only to models whose OpenRouter listing takes image input", async () => {
    const { directory, image } = makeTempImage("openrouter-images-");
    let request: RequestInit | undefined;
    vi.stubGlobal("fetch", vi.fn(async (url: string | URL | Request, init?: RequestInit) => {
      if (String(url).endsWith("/models")) return Response.json({ data: [
        { id: "text/free:free", architecture: { input_modalities: ["text"] } },
        { id: "vision/model", architecture: { input_modalities: ["text", "image"] } },
        { id: "unlisted/model" },
      ] });
      if (String(url).endsWith("/key")) return Response.json({ data: { is_free_tier: false } });
      request = init;
      return sseDone();
    }));
    const instance = await OpenAICompatDriver.create({
      instanceId: "openrouter-images", displayName: "OpenRouter", enabled: true,
      config: { url: "https://openrouter.ai/api/v1", apiKeyEnv: "TEST_KEY", model: "vision/model" },
      environment: { TEST_KEY: "secret" },
    });
    try {
      await instance.refreshModels?.();
      for (const [index, { model, sees }] of [
        { model: "text/free:free", sees: false },
        { model: "vision/model", sees: true },
        { model: "unlisted/model", sees: true },
      ].entries()) {
        const recorder = recordEvents(instance.adapter);
        try {
          await instance.adapter.sendTurn({ threadId: `image-${index}`, text: "Describe", model, images: [image] });
          expect(await recorder.until((event) => event.type === "turn.completed")).toMatchObject({ ok: true });
          const content = JSON.parse(String(request?.body)).messages.at(-1).content;
          if (sees) expect(content).toContainEqual({ type: "image_url", image_url: { url: `data:image/png;base64,${PNG}` } });
          else expect(content).toEqual(expect.stringContaining("Describe\n\n"));
        } finally { recorder.stop(); }
      }
    } finally {
      await instance.dispose();
      rmSync(directory, { recursive: true, force: true });
    }
  });

  it("falls back to text-only and caches the model when a pinned OpenRouter provider rejects image input with HTTP 404", async () => {
    const { directory, image } = makeTempImage("openrouter-pinned-404-");
    const bodies: Array<Record<string, unknown> & { messages: Array<{ content: unknown }> }> = [];
    vi.stubGlobal("fetch", vi.fn(async (url: string | URL | Request, init?: RequestInit) => {
      if (String(url).endsWith("/models")) return Response.json({ data: [
        { id: "amazon/ergo-1.0", architecture: { input_modalities: ["text", "image"] } },
        { id: "vision/model", architecture: { input_modalities: ["text", "image"] } },
      ] });
      if (String(url).endsWith("/key")) return Response.json({ data: { is_free_tier: false } });
      const body = JSON.parse(String(init?.body)) as Record<string, unknown> & { messages: Array<{ content: unknown }> };
      bodies.push(body);
      if (body.model === "amazon/ergo-1.0" && Array.isArray(body.messages.at(-1)?.content)) {
        return Response.json({ error: { message: "No endpoints found that support image input", code: 404 } }, { status: 404 });
      }
      return sseDone();
    }));
    const instance = await OpenAICompatDriver.create({
      instanceId: "openrouter-pinned", displayName: "OpenRouter", enabled: true,
      config: { url: "https://openrouter.ai/api/v1", apiKeyEnv: "TEST_KEY", model: "amazon/ergo-1.0", provider: "amazon-bedrock" },
      environment: { TEST_KEY: "secret" },
    });
    try {
      await instance.refreshModels?.();
      const t1 = recordEvents(instance.adapter);
      try {
        await instance.adapter.sendTurn({ threadId: "ergo-1", text: "What is in this screenshot?", model: "amazon/ergo-1.0", images: [image] });
        expect(await t1.until((event) => event.type === "turn.completed")).toMatchObject({ ok: true });
        expect(t1.events).toContainEqual(expect.objectContaining({ type: "turn.retrying", reason: "image_input" }));
        expect(t1.events.some((event) => event.type === "runtime.error")).toBe(false);
      } finally { t1.stop(); }
      expect(bodies).toHaveLength(2);
      expect(bodies[0]!.provider).toEqual({ order: ["amazon-bedrock"], allow_fallbacks: false });
      expect(bodies[0]!.messages.at(-1)!.content).toContainEqual({ type: "image_url", image_url: { url: `data:image/png;base64,${PNG}` } });
      expect(bodies[1]!.messages.at(-1)!.content).toBe(`What is in this screenshot?\n\n${TEXT_ONLY_ATTACHMENT_NOTE}`);

      const t2 = recordEvents(instance.adapter);
      try {
        await instance.adapter.sendTurn({ threadId: "ergo-2", text: "Second image", model: "amazon/ergo-1.0", images: [image] });
        expect(await t2.until((event) => event.type === "turn.completed")).toMatchObject({ ok: true });
        expect(t2.events.some((event) => event.type === "turn.retrying")).toBe(false);
      } finally { t2.stop(); }
      expect(bodies).toHaveLength(3);
      expect(bodies[2]!.messages.at(-1)!.content).toBe(`Second image\n\n${TEXT_ONLY_ATTACHMENT_NOTE}`);

      const t3 = recordEvents(instance.adapter);
      try {
        await instance.adapter.sendTurn({ threadId: "ergo-3", text: "Just text", model: "amazon/ergo-1.0" });
        expect(await t3.until((event) => event.type === "turn.completed")).toMatchObject({ ok: true });
      } finally { t3.stop(); }
      expect(bodies).toHaveLength(4);
      expect(bodies[3]!.messages.at(-1)!.content).toBe("Just text");

      const t4 = recordEvents(instance.adapter);
      try {
        await instance.adapter.sendTurn({ threadId: "vision-1", text: "See this", model: "vision/model", images: [image] });
        expect(await t4.until((event) => event.type === "turn.completed")).toMatchObject({ ok: true });
      } finally { t4.stop(); }
      expect(bodies).toHaveLength(5);
      expect(bodies[4]!.messages.at(-1)!.content).toContainEqual({ type: "image_url", image_url: { url: `data:image/png;base64,${PNG}` } });
    } finally {
      await instance.dispose();
      rmSync(directory, { recursive: true, force: true });
    }
  });

  it("waits for the OpenRouter catalog before sending an image on a text-only model at startup", async () => {
    const { directory, image } = makeTempImage("openrouter-startup-");
    const bodies: Array<{ messages: Array<{ content: unknown }> }> = [];
    vi.stubGlobal("fetch", vi.fn(async (url: string | URL | Request, init?: RequestInit) => {
      if (String(url).endsWith("/models")) {
        await new Promise((resolve) => setTimeout(resolve, 30));
        return Response.json({ data: [{ id: "text/only", architecture: { input_modalities: ["text"] } }] });
      }
      if (String(url).endsWith("/key")) return Response.json({ data: { is_free_tier: false } });
      bodies.push(JSON.parse(String(init?.body)));
      return sseDone();
    }));
    const instance = await OpenAICompatDriver.create({
      instanceId: "openrouter-startup", displayName: "OpenRouter", enabled: true,
      config: { url: "https://openrouter.ai/api/v1", apiKeyEnv: "TEST_KEY", model: "text/only" },
      environment: { TEST_KEY: "secret" },
    });
    const recorder = recordEvents(instance.adapter);
    try {
      await instance.adapter.sendTurn({ threadId: "startup-race", text: "Describe", model: "text/only", images: [image] });
      expect(await recorder.until((event) => event.type === "turn.completed")).toMatchObject({ ok: true });
      expect(bodies).toHaveLength(1);
      expect(bodies[0]!.messages.at(-1)!.content).toBe(`Describe\n\n${TEXT_ONLY_ATTACHMENT_NOTE}`);
    } finally {
      recorder.stop();
      await instance.dispose();
      rmSync(directory, { recursive: true, force: true });
    }
  });

  it("recovers and caches on direct OpenAI-compatible image-input refusals while failing unrelated image errors", async () => {
    const { directory, image } = makeTempImage("compat-image-refusal-");
    const directBodies: Array<{ messages: Array<{ content: unknown }> }> = [];
    vi.stubGlobal("fetch", vi.fn(async (url: string | URL | Request, init?: RequestInit) => {
      if (String(url).endsWith("/models")) return Response.json({ data: [{ id: "global.amazon.ergo-1.0" }] });
      const body = JSON.parse(String(init?.body)) as { messages: Array<{ content: unknown }> };
      directBodies.push(body);
      if (Array.isArray(body.messages.at(-1)?.content)) {
        return Response.json({ error: { message: "This model does not support image input" } }, { status: 400 });
      }
      return sseDone();
    }));
    const direct = await OpenAICompatDriver.create({
      instanceId: "bedrock-direct", displayName: "Bedrock", enabled: true,
      config: { url: "https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1", apiKeyEnv: "TEST_KEY", model: "global.amazon.ergo-1.0" },
      environment: { TEST_KEY: "secret" },
    });
    try {
      const r1 = recordEvents(direct.adapter);
      try {
        await direct.adapter.sendTurn({ threadId: "b-1", text: "Check image", model: "global.amazon.ergo-1.0", images: [image] });
        expect(await r1.until((event) => event.type === "turn.completed")).toMatchObject({ ok: true });
        expect(r1.events).toContainEqual(expect.objectContaining({ type: "turn.retrying", reason: "image_input" }));
      } finally { r1.stop(); }
      const r2 = recordEvents(direct.adapter);
      try {
        await direct.adapter.sendTurn({ threadId: "b-2", text: "Check image again", model: "global.amazon.ergo-1.0", images: [image] });
        expect(await r2.until((event) => event.type === "turn.completed")).toMatchObject({ ok: true });
        expect(r2.events.some((event) => event.type === "turn.retrying")).toBe(false);
      } finally { r2.stop(); }
      expect(directBodies).toHaveLength(3);
      expect(directBodies[2]!.messages.at(-1)!.content).toBe(`Check image again\n\n${TEXT_ONLY_ATTACHMENT_NOTE}`);
    } finally {
      await direct.dispose();
    }

    const unrelatedBodies: Array<{ messages: Array<{ content: unknown }> }> = [];
    vi.stubGlobal("fetch", vi.fn(async (url: string | URL | Request, init?: RequestInit) => {
      if (String(url).endsWith("/models")) return Response.json({ data: [{ id: "vision/model" }] });
      unrelatedBodies.push(JSON.parse(String(init?.body)));
      return Response.json({ error: { message: "Invalid image format" } }, { status: 400 });
    }));
    const other = await OpenAICompatDriver.create({
      instanceId: "vision-other", displayName: "Other", enabled: true,
      config: { url: "https://gateway.example.test/v1", apiKeyEnv: "TEST_KEY", model: "vision/model" },
      environment: { TEST_KEY: "secret" },
    });
    try {
      for (const id of ["u-1", "u-2"]) {
        const rec = recordEvents(other.adapter);
        try {
          await other.adapter.sendTurn({ threadId: id, text: "Bad format", model: "vision/model", images: [image] });
          expect(await rec.until((event) => event.type === "turn.completed")).toMatchObject({ ok: false });
          expect(rec.events.some((event) => event.type === "runtime.error")).toBe(true);
          expect(rec.events.some((event) => event.type === "turn.retrying")).toBe(false);
        } finally { rec.stop(); }
      }
      expect(unrelatedBodies).toHaveLength(2);
      expect(Array.isArray(unrelatedBodies[1]!.messages.at(-1)!.content)).toBe(true);
    } finally {
      await other.dispose();
      rmSync(directory, { recursive: true, force: true });
    }

    expect(rejectsImageInput(400, JSON.stringify({ error: { message: "This model does not support image generation" } }))).toBe(false);
    expect(rejectsImageInput(404, JSON.stringify({ error: { message: "No endpoints found that support tool use" } }))).toBe(false);
    expect(rejectsImageInput(404, JSON.stringify({ error: { message: "No endpoints found for amazon/ergo-1.0" } }))).toBe(false);
  });
});
