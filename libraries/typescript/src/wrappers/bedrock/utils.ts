/** AWS Bedrock-specific utilities for the wrapBedrock instrumentation. */

import type { SpanContext } from "../../tracing/span.js";
import { openLlmSpan, safeSerialize, tokenUsage } from "../base.js";

type Any = any;

export const SAFE_BEDROCK_PARAMS = new Set([
  "temperature",
  "topP",
  "maxTokens",
  "stopSequences",
  "guardrailConfig",
  "additionalModelRequestFields",
  "toolConfig",
]);

function normalizeRole(role: string): string {
  return role === "model" ? "assistant" : role;
}

function flattenContentBlocks(content: Any): Any {
  if (typeof content === "string") {
    return content;
  }
  if (!Array.isArray(content)) {
    return safeSerialize(content);
  }
  const textOnly: string[] = [];
  for (const block of content) {
    if (block && typeof block === "object" && Object.keys(block).length === 1 && typeof block.text === "string") {
      textOnly.push(block.text);
    } else {
      return safeSerialize(content);
    }
  }
  return textOnly.join("");
}

function flattenSystemBlocks(system: Any): Any {
  if (typeof system === "string") {
    return system;
  }
  if (!Array.isArray(system)) {
    return safeSerialize(system);
  }
  const textOnly: string[] = [];
  for (const block of system) {
    if (block && typeof block === "object" && typeof block.text === "string") {
      textOnly.push(block.text);
    } else {
      return safeSerialize(system);
    }
  }
  return textOnly.join("\n");
}

// Converse uses single-key blocks. Retain the AWS payload under that key.
const CONVERSE_TYPES: ReadonlyMap<string, string> = new Map([
  ["document", "input_file"],
  ["toolUse", "function_call"],
  ["toolResult", "function_call_output"],
  ["reasoningContent", "reasoning"],
]);

/** Tag Converse blocks for traces while preserving native fields. */
export function normalizeConverseContent(content: unknown, direction: "input" | "output"): unknown {
  const data = safeSerialize(content);
  if (typeof data === "string") {
    return [{ type: "text", text: data }];
  }
  if (!Array.isArray(data)) {
    return data;
  }

  return data.map((block) => {
    if (!block || typeof block !== "object" || Array.isArray(block)) {
      return block;
    }
    const [key, extraKey] = Object.keys(block);
    if (key === undefined || extraKey !== undefined) {
      return block;
    }
    if (key === "text") {
      return { type: "text", ...block };
    }
    if (key === "image") {
      return { type: direction === "input" ? "input_image" : "image", ...block };
    }
    if (key === "citationsContent" && Array.isArray(block.citationsContent?.content)) {
      const texts = block.citationsContent.content
        .map((part: Any) => part?.text)
        .filter((text: unknown): text is string => typeof text === "string");
      if (texts.length > 0) {
        return { type: "text", text: texts.join(""), ...block };
      }
    }
    return { type: CONVERSE_TYPES.get(key) ?? key, ...block };
  });
}

function joinConverseBytes(chunks: Uint8Array[]): Uint8Array {
  const bytes = new Uint8Array(chunks.reduce((size, chunk) => size + chunk.byteLength, 0));
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return bytes;
}

function assembleToolUse(chunks: Any[]): Record<string, unknown> {
  const toolUse = Object.assign({}, ...chunks);
  const inputs = chunks.map((chunk) => chunk.input).filter((input): input is string => typeof input === "string");
  if (inputs.length > 0) {
    const raw = inputs.join("");
    try {
      toolUse.input = JSON.parse(raw);
    } catch {
      toolUse.input = raw;
    }
  }
  return toolUse;
}

function assembleImage(chunks: Any[]): Record<string, unknown> {
  const image = Object.assign({}, ...chunks);
  const sources = chunks.map((chunk) => chunk.source).filter(Boolean);
  if (sources.length > 0) {
    const source = Object.assign({}, ...sources);
    const bytes = sources
      .map((item) => item.bytes)
      .filter((value): value is Uint8Array => value instanceof Uint8Array);
    if (bytes.length > 0) {
      source.bytes = joinConverseBytes(bytes);
    }
    image.source = source;
  }
  return image;
}

function joinAdjacentText(parts: Any[]): Any[] {
  const result: Any[] = [];
  let text: string[] = [];
  for (const part of parts) {
    if (part && typeof part === "object" && Object.keys(part).length === 1 && typeof part.text === "string") {
      text.push(part.text);
      continue;
    }
    if (text.length > 0) {
      result.push({ text: text.join("") });
      text = [];
    }
    result.push(part);
  }
  if (text.length > 0) {
    result.push({ text: text.join("") });
  }
  return result;
}

function mergeCitationLocation(previous: Any, delta: Any): Any {
  // AWS locations are a union.
  const [previousKind] = Object.keys(previous);
  const [kind] = Object.keys(delta);
  if (previousKind === undefined) {
    return delta;
  }
  if (kind === undefined) {
    return previous;
  }
  if (kind !== previousKind) {
    return null;
  }
  const current = previous[kind];
  const fields = delta[kind];
  if (!current || typeof current !== "object" || Array.isArray(current)) {
    return null;
  }
  if (!fields || typeof fields !== "object" || Array.isArray(fields)) {
    return null;
  }
  if (Object.entries(fields).some(([key, value]) => Object.hasOwn(current, key) && current[key] !== value)) {
    return null;
  }
  return { [kind]: { ...current, ...fields } };
}

/** Merge a block's citation fragments until their source or location changes. */
function assembleCitations(chunks: Any[]): Record<string, Any>[] {
  const citations: Record<string, Any>[] = [];
  let citation: Record<string, Any> = {};
  for (const chunk of chunks) {
    if (!chunk || typeof chunk !== "object") {
      continue;
    }
    const { sourceContent, ...fields } = chunk;
    const previousLocation = citation.location;
    const location = fields.location;
    const mergedLocation = previousLocation && location ? mergeCitationLocation(previousLocation, location) : location;
    const locationChanged = location != null && mergedLocation === null;
    const sourceChanged = ["title", "source"].some(
      (key) => Object.hasOwn(citation, key) && Object.hasOwn(fields, key) && citation[key] !== fields[key],
    );
    if (locationChanged || sourceChanged) {
      citations.push(citation);
      citation = {};
    } else if (mergedLocation != null) {
      fields.location = mergedLocation;
    }
    Object.assign(citation, fields);
    if (Array.isArray(sourceContent)) {
      citation.sourceContent ??= [];
      for (const part of sourceContent) {
        citation.sourceContent.push(part);
      }
    }
  }
  if (Object.keys(citation).length > 0) {
    citations.push(citation);
  }
  for (const citation of citations) {
    if (citation.sourceContent) {
      citation.sourceContent = joinAdjacentText(citation.sourceContent);
    }
  }
  return citations;
}

/** Reassemble AWS start and delta events into Converse message blocks. */
export function assembleConverseStreamContent(
  contentParts: Map<number, Map<string, Any[]>>,
): Record<string, unknown>[] {
  const content: Record<string, unknown>[] = [];
  for (const [, parts] of Array.from(contentParts.entries()).sort(([a], [b]) => a - b)) {
    for (const [key, chunks] of parts) {
      if (key === "text") {
        if (!parts.has("citation")) {
          content.push({ text: chunks.join("") });
        }
      } else if (key === "citation") {
        const text = parts.get("text");
        content.push({
          citationsContent: {
            citations: assembleCitations(chunks),
            ...(text && { content: [{ text: text.join("") }] }),
          },
        });
      } else if (key === "reasoningContent") {
        const reasoningText: Record<string, string> = {};
        for (const field of ["text", "signature"]) {
          const values = chunks.map((chunk) => chunk[field]).filter((value) => typeof value === "string");
          if (values.length > 0) {
            reasoningText[field] = values.join("");
          }
        }
        if (Object.keys(reasoningText).length > 0) {
          content.push({ reasoningContent: { reasoningText } });
        }
        const redacted = chunks
          .map((chunk) => chunk.redactedContent)
          .filter((value): value is Uint8Array => value instanceof Uint8Array);
        if (redacted.length > 0) {
          content.push({ reasoningContent: { redactedContent: joinConverseBytes(redacted) } });
        }
      } else if (key === "toolUse") {
        content.push({ toolUse: assembleToolUse(chunks) });
      } else if (key === "toolResult") {
        const toolResult = Object.assign(
          {},
          ...chunks.filter((chunk) => chunk && typeof chunk === "object" && !Array.isArray(chunk)),
        );
        const results = chunks.filter(Array.isArray).flat();
        if (results.length > 0) {
          toolResult.content = joinAdjacentText(results);
        }
        content.push({ toolResult });
      } else if (key === "image") {
        content.push({ image: assembleImage(chunks) });
      } else {
        for (const chunk of chunks) {
          content.push({ [key]: chunk });
        }
      }
    }
  }
  return content;
}

/** Convert Converse API `system` + `messages` into the universal schema. */
export function normalizeConverseInput(input: Record<string, unknown>): { messages: unknown[] } {
  const messages: unknown[] = [];
  const system = (input as Any).system;
  if (system != null) {
    messages.push({ role: "system", content: normalizeConverseContent(system, "input") });
  }
  const raw = (input as Any).messages;
  if (Array.isArray(raw)) {
    for (const msg of raw) {
      if (!msg || typeof msg !== "object") {
        continue;
      }
      messages.push({
        role: normalizeRole(msg.role ?? "user"),
        content: normalizeConverseContent(msg.content, "input"),
      });
    }
  }
  return { messages };
}

/** Decode an InvokeModel body (Uint8Array | string | object) to a value. */
export function decodeBody(body: Any): Any {
  if (body == null) {
    return null;
  }
  let text: string | undefined;
  if (body instanceof Uint8Array) {
    text = new TextDecoder().decode(body);
  } else if (typeof body === "string") {
    text = body;
  } else {
    return body;
  }
  try {
    return JSON.parse(text);
  } catch {
    return text;
  }
}

/** Best-effort universal-schema normalization for InvokeModel input bodies. */
export function normalizeInvokeModelInput(input: Record<string, unknown>): { messages: unknown[] } {
  const parsed = decodeBody((input as Any).body);
  if (parsed == null) {
    return { messages: [] };
  }
  if (typeof parsed === "string") {
    return { messages: [{ role: "user", content: parsed }] };
  }
  if (parsed && typeof parsed === "object") {
    const messages: unknown[] = [];
    const system = parsed.system;
    if (system) {
      messages.push({ role: "system", content: flattenSystemBlocks(system) });
    }
    if (Array.isArray(parsed.messages)) {
      for (const msg of parsed.messages) {
        if (!msg || typeof msg !== "object") {
          continue;
        }
        messages.push({ role: normalizeRole(msg.role ?? "user"), content: flattenContentBlocks(msg.content) });
      }
      return { messages };
    }
    for (const key of ["prompt", "inputText", "input"]) {
      if (typeof parsed[key] === "string") {
        messages.push({ role: "user", content: parsed[key] });
        return { messages };
      }
    }
    messages.push({ role: "user", content: safeSerialize(parsed) });
    return { messages };
  }
  return { messages: [{ role: "user", content: safeSerialize(parsed) }] };
}

export function extractBedrockParams(input: Record<string, unknown>): Record<string, unknown> {
  const params: Record<string, unknown> = {};
  const inferenceConfig = (input as Any).inferenceConfig;
  if (inferenceConfig && typeof inferenceConfig === "object") {
    for (const [k, v] of Object.entries(inferenceConfig)) {
      if (SAFE_BEDROCK_PARAMS.has(k) && v !== undefined) {
        params[k] = safeSerialize(v);
      }
    }
  }
  for (const [k, v] of Object.entries(input)) {
    if (SAFE_BEDROCK_PARAMS.has(k) && v !== undefined) {
      params[k] = safeSerialize(v);
    }
  }
  return params;
}

export type BedrockApi = "converse" | "invoke_model";

/** Open an LLM span for an AWS Bedrock command. */
export function enterBedrockSpan(
  input: Record<string, unknown>,
  methodName: string,
  api: BedrockApi,
): SpanContext | null {
  return openLlmSpan({
    methodName,
    inputData: api === "invoke_model" ? normalizeInvokeModelInput(input) : normalizeConverseInput(input),
    modelParams: extractBedrockParams(input),
    model: ((input as Any).modelId as string | undefined) ?? null,
  });
}

// ---------------------------------------------------------------------------
// Usage mapping
// ---------------------------------------------------------------------------

export function mapConverseUsage(usage: Any): Record<string, number> | null {
  if (!usage || typeof usage !== "object") {
    return null;
  }
  return tokenUsage({
    prompt_tokens: usage.inputTokens || undefined,
    completion_tokens: usage.outputTokens || undefined,
    total_tokens: usage.totalTokens || undefined,
    cache_read_tokens: usage.cacheReadInputTokens || undefined,
    cache_creation_tokens: usage.cacheWriteInputTokens || undefined,
  });
}

export function mapInvokeModelUsage(parsed: Any): Record<string, number> | null {
  if (!parsed || typeof parsed !== "object") {
    return null;
  }
  const usage = parsed.usage;
  if (usage && typeof usage === "object") {
    const out: Record<string, number> = {};
    const prompt = usage.input_tokens ?? usage.prompt_tokens;
    const completion = usage.output_tokens ?? usage.completion_tokens;
    if (typeof prompt === "number" && prompt > 0) {
      out.prompt_tokens = prompt;
    }
    if (typeof completion === "number" && completion > 0) {
      out.completion_tokens = completion;
    }
    if (typeof usage.total_tokens === "number" && usage.total_tokens > 0) {
      out.total_tokens = usage.total_tokens;
    }
    if (typeof usage.cache_read_input_tokens === "number" && usage.cache_read_input_tokens > 0) {
      out.cache_read_tokens = usage.cache_read_input_tokens;
    }
    if (typeof usage.cache_creation_input_tokens === "number" && usage.cache_creation_input_tokens > 0) {
      out.cache_creation_tokens = usage.cache_creation_input_tokens;
    }
    if (Object.keys(out).length > 0) {
      return out;
    }
  }
  if (typeof parsed.inputTextTokenCount === "number" && parsed.inputTextTokenCount > 0) {
    const out: Record<string, number> = { prompt_tokens: parsed.inputTextTokenCount };
    const tc = parsed.results?.[0]?.tokenCount;
    if (typeof tc === "number" && tc > 0) {
      out.completion_tokens = tc;
    }
    return out;
  }
  const billed = parsed.meta?.billed_units;
  if (billed && typeof billed === "object") {
    return tokenUsage({ prompt_tokens: billed.input_tokens, completion_tokens: billed.output_tokens });
  }
  return null;
}
