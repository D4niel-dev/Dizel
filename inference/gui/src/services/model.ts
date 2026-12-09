import type { ChatStatus } from "../types";

const PROVIDER_NAMES: Record<string, string> = {
  local: "Local",
  openai: "OpenAI",
  anthropic: "Anthropic",
  google: "Google",
  groq: "Groq",
  mistral: "Mistral AI",
  xai: "xAI",
  cohere: "Cohere",
  ollama: "Ollama",
  azure: "Azure OpenAI",
  ai21: "AI21 Labs",
  meta: "Meta (Llama)",
  custom: "Custom",
};

/** Display name for the active provider slug, with a safe prettifier fallback. */
export function providerName(status: ChatStatus | null): string {
  const slug = (status?.provider || "local").toLowerCase();
  const known = PROVIDER_NAMES[slug];
  if (known) return known;
  return slug
    .split(/[-_]/)
    .filter(Boolean)
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
    .join(" ");
}

/** Vendor words that are always written one way, whatever the tag says. */
const BRANDS: Record<string, string> = {
  ai21: "AI21",
  bakllava: "BakLLaVA",
  claude: "Claude",
  codestral: "Codestral",
  command: "Command",
  deepseek: "DeepSeek",
  devstral: "Devstral",
  gemini: "Gemini",
  gemma: "Gemma",
  glm: "GLM",
  gpt: "GPT",
  granite: "Granite",
  kimi: "Kimi",
  lfm: "LFM",
  llama: "Llama",
  llava: "LLaVA",
  magistral: "Magistral",
  minimax: "MiniMax",
  mistral: "Mistral",
  mixtral: "Mixtral",
  moondream: "Moondream",
  nemotron: "Nemotron",
  nomic: "Nomic",
  phi: "Phi",
  qwen: "Qwen",
  smollm: "SmolLM",
  starcoder: "StarCoder",
  tinyllama: "TinyLlama",
  yi: "Yi",
};

/**
 * `deepseek-r1:7b` → "DeepSeek R1 7B", `qwen2.5-coder:7b` → "Qwen 2.5 Coder 7B".
 *
 * Provider catalogues hand back machine ids — the tag is a slug, not a name.
 * Printed raw they read like filenames next to Dizel's own "Dizel 1.5 Distill",
 * so the picker and the header pill show this instead and keep the exact id in
 * a tooltip. Anything already human ("Gemini 2.5 Flash") is left untouched by
 * the callers, which only prettify when the name equals the id.
 */
export function prettyModelName(raw: string): string {
  const value = (raw || "").trim();
  if (!value) return "";

  const [base, ...tags] = value.split(":");
  const words: string[] = [];

  for (const token of base.split(/[-_]/)) {
    if (!token) continue;
    // Drop the date stamp Anthropic and others append to a snapshot id.
    if (/^\d{8}$/.test(token)) continue;

    // claude-3-5-sonnet → 3.5, not "3 5".
    const previous = words[words.length - 1] ?? "";
    if (/^\d+$/.test(token) && /^\d+$/.test(previous)) {
      words[words.length - 1] = `${previous}.${token}`;
      continue;
    }

    const brand = BRANDS[token.toLowerCase()];
    if (brand) {
      words.push(brand);
      continue;
    }

    // gemma4, qwen3.5, llama3.2 → brand + version, not "Gemma4".
    const glued = /^([a-z]+)(\d[\d.]*)$/i.exec(token);
    const head = glued ? BRANDS[glued[1].toLowerCase()] : undefined;
    if (glued && head) {
      words.push(head, glued[2]);
      continue;
    }

    // Sizes and quantisation tags are acronyms: 7b → 7B, e2b → E2B, q4_k_m.
    if (/^(e?\d+(\.\d+)?b|q\d.*|fp\d+|f\d+|bf\d+)$/i.test(token)) {
      words.push(token.toUpperCase());
      continue;
    }

    words.push(token.charAt(0).toUpperCase() + token.slice(1));
  }

  // `latest` says nothing; a size or quant tag is still worth showing.
  const tag = tags.filter((part) => part && part.toLowerCase() !== "latest").join(":");
  if (tag) {
    words.push(
      /^(e?\d+(\.\d+)?b|q\d.*|fp\d+|f\d+|bf\d+)$/i.test(tag)
        ? tag.toUpperCase()
        : tag.charAt(0).toUpperCase() + tag.slice(1),
    );
  }

  return words.join(" ") || value;
}

/** 131072 → "128k", 1048576 → "1M". */
export function formatWindow(value: number): string {
  if (!Number.isFinite(value) || value <= 0) return "";
  if (value >= 1_000_000) {
    const millions = value / 1_048_576;
    return `${millions >= 2 ? millions.toFixed(1).replace(/\.0$/, "") : "1"}M`;
  }
  return `${Math.round(value / 1024)}k`;
}

/** Human-readable model name from whatever the backend currently reports. */
export function modelName(status: ChatStatus | null): string {
  const displayName = status?.load?.display_name;
  if (displayName) return displayName;

  const checkpoint = status?.load?.checkpoint ?? "";
  if (checkpoint) {
    const file = checkpoint.split(/[\\/]/).pop() ?? "";
    return file.replace(/\.(gguf|pt|safetensors)$/i, "");
  }
  return status?.api_model || "Model";
}
