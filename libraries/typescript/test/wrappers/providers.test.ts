import { beforeEach, describe, expect, it } from "vitest";
import { flush, init } from "../../src/index.js";
import { wrapAnthropic } from "../../src/wrappers/anthropic/index.js";
import { wrapBedrock } from "../../src/wrappers/bedrock/index.js";
import { wrapGemini } from "../../src/wrappers/gemini/index.js";
import { wrapMistral } from "../../src/wrappers/mistral/index.js";
import { requestsTo } from "../helpers.js";

beforeEach(() => {
  init({ apiKey: "sk_test", projectName: "proj", flushInterval: 60 });
});

function llmSpan(): Record<string, unknown> {
  const body = requestsTo("/traces").at(-1)?.body as Record<string, unknown>;
  const spans = body.spans as Array<Record<string, unknown>>;
  return spans.find((s) => s.kind === "LLM") as Record<string, unknown>;
}

describe("wrapAnthropic", () => {
  it("normalizes system + messages and extracts text/usage", async () => {
    const client: any = {
      messages: {
        create: async () => ({
          model: "claude-sonnet-4",
          content: [{ type: "text", text: "Hello!" }],
          usage: { input_tokens: 8, output_tokens: 3 },
        }),
      },
    };
    wrapAnthropic(client);
    await client.messages.create({
      model: "claude-sonnet-4",
      system: "Be brief.",
      messages: [{ role: "user", content: "hi" }],
      max_tokens: 100,
    });
    await flush();

    const span = llmSpan();
    expect(span.model).toBe("claude-sonnet-4");
    expect(span.input).toEqual({
      messages: [
        { role: "system", content: "Be brief." },
        { role: "user", content: "hi" },
      ],
    });
    expect(span.output).toEqual({ messages: [{ role: "assistant", content: "Hello!" }] });
    expect(span.token_usage).toEqual({ prompt_tokens: 8, completion_tokens: 3 });
    expect(span.model_parameters).toEqual({ max_tokens: 100 });
  });
});

describe("wrapMistral", () => {
  it("extracts message and usage from chat.complete", async () => {
    const client: any = {
      chat: {
        complete: async () => ({
          model: "mistral-large",
          choices: [{ message: { role: "assistant", content: "bonjour" } }],
          usage: { promptTokens: 4, completionTokens: 2, totalTokens: 6 },
        }),
      },
    };
    wrapMistral(client);
    await client.chat.complete({ model: "mistral-large", messages: [{ role: "user", content: "salut" }] });
    await flush();

    const span = llmSpan();
    expect(span.model).toBe("mistral-large");
    expect(span.output).toEqual({ messages: [{ role: "assistant", content: "bonjour" }] });
    expect(span.token_usage).toEqual({ prompt_tokens: 4, completion_tokens: 2, total_tokens: 6 });
  });
});

describe("wrapGemini", () => {
  it("normalizes contents and splits answer vs thought", async () => {
    const client: any = {
      models: {
        generateContent: async () => ({
          candidates: [
            {
              content: {
                role: "model",
                parts: [{ text: "thinking...", thought: true }, { text: "42" }],
              },
            },
          ],
          usageMetadata: { promptTokenCount: 6, candidatesTokenCount: 1, totalTokenCount: 7, thoughtsTokenCount: 2 },
        }),
      },
    };
    wrapGemini(client);
    await client.models.generateContent({
      model: "gemini-2.5-flash",
      contents: "what is 6*7?",
      config: { temperature: 0.2 },
    });
    await flush();

    const span = llmSpan();
    expect(span.model).toBe("gemini-2.5-flash");
    expect(span.input).toEqual({ messages: [{ role: "user", content: "what is 6*7?" }] });
    expect(span.output).toEqual({ messages: [{ role: "assistant", content: "42" }] });
    expect(span.token_usage).toMatchObject({ prompt_tokens: 6, completion_tokens: 1, reasoning_tokens: 2 });
    expect((span.metadata as Record<string, unknown>).reasoning_summary).toBe("thinking...");
    expect(span.model_parameters).toEqual({ temperature: 0.2 });
  });
});

describe("wrapBedrock", () => {
  it("instruments a ConverseCommand via client.send", async () => {
    class ConverseCommand {
      input: unknown;
      constructor(input: unknown) {
        this.input = input;
      }
    }
    const image = { format: "png", source: { s3Location: { uri: "s3://example/image.png" } } };
    const reasoningContent = { reasoningText: { text: "Think about the prompt.", signature: "proof" } };
    const client: any = {
      send: async () => ({
        output: { message: { role: "assistant", content: [{ text: "hi from bedrock" }, { reasoningContent }] } },
        usage: { inputTokens: 12, outputTokens: 5, totalTokens: 17 },
      }),
    };
    wrapBedrock(client);
    await client.send(
      new ConverseCommand({
        modelId: "anthropic.claude-3-5-sonnet",
        system: [{ text: "Be concise." }],
        messages: [{ role: "user", content: [{ text: "hello" }, { image }] }],
        inferenceConfig: { temperature: 0.7, maxTokens: 256 },
      }),
    );
    await flush();

    const span = llmSpan();
    expect(span.model).toBe("anthropic.claude-3-5-sonnet");
    expect(span.input).toEqual({
      messages: [
        { role: "system", content: [{ type: "text", text: "Be concise." }] },
        {
          role: "user",
          content: [
            { type: "text", text: "hello" },
            { type: "input_image", image },
          ],
        },
      ],
    });
    expect(span.output).toEqual({
      messages: [
        {
          role: "assistant",
          content: [
            { type: "text", text: "hi from bedrock" },
            { type: "reasoning", reasoningContent },
          ],
        },
      ],
    });
    expect(span.token_usage).toEqual({ prompt_tokens: 12, completion_tokens: 5, total_tokens: 17 });
    expect(span.model_parameters).toEqual({ temperature: 0.7, maxTokens: 256 });
  });

  it("reduces a ConverseStreamCommand", async () => {
    class ConverseStreamCommand {
      input: unknown;
      constructor(input: unknown) {
        this.input = input;
      }
    }
    const start = (contentBlockIndex: number, start: unknown) => ({ contentBlockStart: { contentBlockIndex, start } });
    const delta = (contentBlockIndex: number, delta: unknown) => ({ contentBlockDelta: { contentBlockIndex, delta } });
    const citation = {
      title: "Source",
      source: "source-1",
      location: { documentChar: { documentIndex: 0, start: 10, end: 24 } },
      sourceContent: [{ text: "Evidence here." }],
    };
    const secondCitation = {
      title: "Source",
      source: "source-1",
      location: { documentChar: { documentIndex: 0, start: 30, end: 36 } },
      sourceContent: [{ text: "More." }],
    };
    const thirdCitation = { title: "Another source", source: "source-2", sourceContent: [{ text: "Other." }] };
    const events = [
      delta(0, { reasoningContent: { text: "Think." } }),
      delta(0, { reasoningContent: { signature: "signed" } }),
      delta(1, { reasoningContent: { redactedContent: Uint8Array.of(0, 255) } }),
      delta(1, { reasoningContent: { redactedContent: Uint8Array.of(2) } }),
      delta(2, { text: "Hel" }),
      delta(2, { citation: { title: "Source", location: { documentChar: { documentIndex: 0, start: 10 } } } }),
      delta(2, { citation: { sourceContent: [{ text: "Evidence " }] } }),
      delta(2, {
        citation: {
          source: "source-1",
          location: { documentChar: { end: 24 } },
          sourceContent: [{ text: "here." }],
        },
      }),
      delta(2, { citation: secondCitation }),
      delta(2, { citation: thirdCitation }),
      delta(2, { text: "lo" }),
      start(3, { toolUse: { toolUseId: "call-1", name: "lookup" } }),
      delta(3, { toolUse: { input: '{"id":' } }),
      delta(3, { toolUse: { input: "7}" } }),
      start(4, { toolResult: { toolUseId: "call-1", status: "error" } }),
      delta(4, { toolResult: [{ text: "Fai" }, { text: "led" }] }),
      delta(4, { toolResult: [{ text: "." }, { json: { detail: "not found" } }, { text: "Check" }] }),
      delta(4, { toolResult: [{ text: " ID." }] }),
      start(5, { image: { format: "png" } }),
      delta(5, { image: { source: { bytes: Uint8Array.of(137, 80) } } }),
      delta(5, { image: { source: { bytes: Uint8Array.of(78, 71) } } }),
      { metadata: { usage: { inputTokens: 2, outputTokens: 1, totalTokens: 3 } } },
    ];
    async function* stream() {
      yield* events;
    }
    const client: any = {
      send: async () => ({ stream: stream() }),
    };
    wrapBedrock(client);
    const res = await client.send(
      new ConverseStreamCommand({
        modelId: "amazon.nova-pro",
        messages: [{ role: "user", content: [{ text: "hi" }] }],
      }),
    );
    const received = [];
    for await (const event of res.stream) {
      received.push(event);
    }
    expect(received).toHaveLength(events.length);
    for (const [index, event] of received.entries()) {
      expect(event).toBe(events[index]);
    }
    await flush();

    const span = llmSpan();
    expect(span.output).toEqual({
      messages: [
        {
          role: "assistant",
          content: [
            { type: "reasoning", reasoningContent: { reasoningText: { text: "Think.", signature: "signed" } } },
            { type: "reasoning", reasoningContent: { redactedContent: { 0: 0, 1: 255, 2: 2 } } },
            {
              type: "text",
              text: "Hello",
              citationsContent: { content: [{ text: "Hello" }], citations: [citation, secondCitation, thirdCitation] },
            },
            { type: "function_call", toolUse: { toolUseId: "call-1", name: "lookup", input: { id: 7 } } },
            {
              type: "function_call_output",
              toolResult: {
                toolUseId: "call-1",
                status: "error",
                content: [{ text: "Failed." }, { json: { detail: "not found" } }, { text: "Check ID." }],
              },
            },
            { type: "image", image: { format: "png", source: { bytes: { 0: 137, 1: 80, 2: 78, 3: 71 } } } },
          ],
        },
      ],
    });
    expect(span.metadata).toMatchObject({ reasoning_summary: "Think." });
    expect(span.token_usage).toEqual({ prompt_tokens: 2, completion_tokens: 1, total_tokens: 3 });
  });
});
