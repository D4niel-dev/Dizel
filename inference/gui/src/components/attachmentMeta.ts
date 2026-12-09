import type { IconName } from "./Icon";

/** Bytes → "12.4 KB". Small numbers stay in bytes so "812 B" does not read as "0 KB". */
export function formatBytes(size: number): string {
  if (!Number.isFinite(size) || size <= 0) return "0 B";
  if (size < 1024) return `${size} B`;
  if (size < 1024 * 1024) return `${(size / 1024).toFixed(1)} KB`;
  return `${(size / (1024 * 1024)).toFixed(1)} MB`;
}

export interface AttachmentKind {
  label: string;
  icon: IconName;
  lang?: string;
}

/** Extension → what the panel calls it, and how to highlight it. */
const KINDS: Record<string, AttachmentKind> = {
  ts: { label: "TypeScript", icon: "code", lang: "typescript" },
  tsx: { label: "TypeScript JSX", icon: "code", lang: "typescript" },
  js: { label: "JavaScript", icon: "code", lang: "javascript" },
  jsx: { label: "JavaScript JSX", icon: "code", lang: "javascript" },
  mjs: { label: "JavaScript", icon: "code", lang: "javascript" },
  cjs: { label: "JavaScript", icon: "code", lang: "javascript" },
  py: { label: "Python", icon: "code", lang: "python" },
  rs: { label: "Rust", icon: "code", lang: "rust" },
  go: { label: "Go", icon: "code", lang: "go" },
  java: { label: "Java", icon: "code", lang: "java" },
  c: { label: "C", icon: "code", lang: "c" },
  h: { label: "C header", icon: "code", lang: "c" },
  cpp: { label: "C++", icon: "code", lang: "cpp" },
  cs: { label: "C#", icon: "code", lang: "csharp" },
  rb: { label: "Ruby", icon: "code", lang: "ruby" },
  php: { label: "PHP", icon: "code", lang: "php" },
  swift: { label: "Swift", icon: "code", lang: "swift" },
  kt: { label: "Kotlin", icon: "code", lang: "kotlin" },
  sh: { label: "Shell", icon: "code", lang: "bash" },
  bash: { label: "Shell", icon: "code", lang: "bash" },
  ps1: { label: "PowerShell", icon: "code", lang: "powershell" },
  cmd: { label: "Batch", icon: "code", lang: "dos" },
  sql: { label: "SQL", icon: "code", lang: "sql" },
  html: { label: "HTML", icon: "code", lang: "xml" },
  css: { label: "CSS", icon: "code", lang: "css" },
  scss: { label: "SCSS", icon: "code", lang: "scss" },
  json: { label: "JSON", icon: "code", lang: "json" },
  yaml: { label: "YAML", icon: "code", lang: "yaml" },
  yml: { label: "YAML", icon: "code", lang: "yaml" },
  toml: { label: "TOML", icon: "code", lang: "ini" },
  ini: { label: "INI", icon: "code", lang: "ini" },
  md: { label: "Markdown", icon: "book", lang: "markdown" },
  markdown: { label: "Markdown", icon: "book", lang: "markdown" },
  txt: { label: "Text", icon: "file" },
  log: { label: "Log", icon: "file" },
  csv: { label: "CSV", icon: "file" },
  png: { label: "PNG image", icon: "image" },
  jpg: { label: "JPEG image", icon: "image" },
  jpeg: { label: "JPEG image", icon: "image" },
  gif: { label: "GIF image", icon: "image" },
  webp: { label: "WebP image", icon: "image" },
  bmp: { label: "Bitmap", icon: "image" },
  svg: { label: "SVG", icon: "image" },
};

export function kindOf(name: string): AttachmentKind {
  const ext = name.split(".").pop()?.toLowerCase() ?? "";
  return KINDS[ext] ?? { label: ext ? `${ext.toUpperCase()} file` : "File", icon: "file" };
}
