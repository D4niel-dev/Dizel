---
name: Dizel Documentation & Model Hub
description: Monochrome obsidian developer platform and model showcase for from-scratch sparse MoE models and local Desktop + TUI clients.
colors:
  obsidian-ground: "#09090b"
  obsidian-surface: "#111114"
  obsidian-surface-elevated: "#18181c"
  obsidian-surface-recessed: "#222228"
  code-well: "#0d0d10"
  pure-chalk: "#fafafa"
  silver-ink: "#b4b4bd"
  slate-muted: "#9494a0"
  cta-hover: "#e4e4e7"
  hairline-dark: "#232329"
  hairline-dark-strong: "#34343d"
  emerald-live: "#22c55e"
  emerald-text: "#4ade80"
  emerald-tint: "rgba(34, 197, 94, 0.12)"
  emerald-line: "rgba(34, 197, 94, 0.30)"
  amber-scaling: "#f59e0b"
  amber-text: "#fbbf24"
  amber-tint: "rgba(245, 158, 11, 0.12)"
  amber-line: "rgba(245, 158, 11, 0.32)"
  bar-secondary: "#a1a1aa"
  bar-v15: "#71717a"
  bar-ref: "#52525b"
  daylight-ground: "#ffffff"
  daylight-surface: "#f8f8fa"
  daylight-surface-elevated: "#f1f1f4"
  daylight-surface-recessed: "#e4e4e9"
  daylight-ink-secondary: "#3f3f46"
  daylight-ink-muted: "#575760"
  daylight-line: "#e4e4e7"
  daylight-line-strong: "#d4d4d8"
  daylight-cta-hover: "#27272a"
  daylight-emerald: "#16a34a"
  daylight-emerald-text: "#15803d"
  daylight-amber: "#d97706"
  daylight-amber-text: "#b45309"
typography:
  display:
    fontFamily: "\"Geist\", -apple-system, BlinkMacSystemFont, \"Segoe UI\", sans-serif"
    fontSize: "clamp(2.35rem, 4.4vw, 3.65rem)"
    fontWeight: 680
    lineHeight: 1.04
    letterSpacing: "-0.035em"
  headline:
    fontFamily: "\"Geist\", -apple-system, BlinkMacSystemFont, \"Segoe UI\", sans-serif"
    fontSize: "clamp(1.65rem, 2.8vw, 2.25rem)"
    fontWeight: 650
    lineHeight: 1.12
    letterSpacing: "-0.03em"
  title:
    fontFamily: "\"Geist\", -apple-system, BlinkMacSystemFont, \"Segoe UI\", sans-serif"
    fontSize: "22px"
    fontWeight: 650
    lineHeight: 1.2
    letterSpacing: "-0.025em"
  body:
    fontFamily: "\"Geist\", -apple-system, BlinkMacSystemFont, \"Segoe UI\", sans-serif"
    fontSize: "15px"
    fontWeight: 400
    lineHeight: 1.6
  deck:
    fontFamily: "\"Geist\", -apple-system, BlinkMacSystemFont, \"Segoe UI\", sans-serif"
    fontSize: "16.5px"
    fontWeight: 400
    lineHeight: 1.58
  label:
    fontFamily: "\"Geist Mono\", \"Cascadia Mono\", Consolas, ui-monospace, monospace"
    fontSize: "11px"
    fontWeight: 400
    letterSpacing: "0.06em"
  mono:
    fontFamily: "\"Geist Mono\", \"Cascadia Mono\", Consolas, ui-monospace, monospace"
    fontSize: "13px"
    fontWeight: 400
    lineHeight: 1.55
  metric:
    fontFamily: "\"Geist Mono\", \"Cascadia Mono\", Consolas, ui-monospace, monospace"
    fontSize: "20px"
    fontWeight: 600
    letterSpacing: "-0.02em"
    fontFeature: "tnum"
rounded:
  xs: "4px"
  cell: "5px"
  sm: "6px"
  md: "10px"
  pill: "999px"
spacing:
  gutter: "clamp(18px, 4vw, 40px)"
  section-y: "clamp(56px, 6vw, 88px)"
  shell: "1200px"
  nav-height: "58px"
  card-pad: "16px"
  hero-gap: "clamp(28px, 4vw, 56px)"
components:
  button-primary:
    backgroundColor: "{colors.pure-chalk}"
    textColor: "{colors.obsidian-ground}"
    rounded: "{rounded.sm}"
    padding: "0 14px"
    height: "36px"
  button-primary-hover:
    backgroundColor: "{colors.cta-hover}"
    textColor: "{colors.obsidian-ground}"
  button-secondary:
    backgroundColor: "{colors.obsidian-surface}"
    textColor: "{colors.pure-chalk}"
    rounded: "{rounded.sm}"
    padding: "0 14px"
    height: "36px"
  button-secondary-hover:
    backgroundColor: "{colors.obsidian-surface-elevated}"
    textColor: "{colors.pure-chalk}"
  icon-button:
    backgroundColor: "transparent"
    textColor: "{colors.silver-ink}"
    rounded: "{rounded.sm}"
    width: "34px"
    height: "34px"
  status-tag-ok:
    backgroundColor: "{colors.emerald-tint}"
    textColor: "{colors.emerald-text}"
    typography: "{typography.label}"
    rounded: "{rounded.pill}"
    padding: "3px 9px"
  status-tag-warn:
    backgroundColor: "{colors.amber-tint}"
    textColor: "{colors.amber-text}"
    typography: "{typography.label}"
    rounded: "{rounded.pill}"
    padding: "3px 9px"
  status-tag-muted:
    backgroundColor: "transparent"
    textColor: "{colors.slate-muted}"
    typography: "{typography.label}"
    rounded: "{rounded.pill}"
    padding: "3px 9px"
  nav-bar:
    backgroundColor: "{colors.obsidian-ground}"
    textColor: "{colors.pure-chalk}"
    height: "{spacing.nav-height}"
    padding: "0 clamp(18px, 4vw, 40px)"
  cmd-bench:
    backgroundColor: "{colors.obsidian-surface}"
    textColor: "{colors.pure-chalk}"
    rounded: "{rounded.md}"
  router-card:
    backgroundColor: "{colors.obsidian-surface}"
    textColor: "{colors.pure-chalk}"
    rounded: "{rounded.md}"
    padding: "{spacing.card-pad}"
  eval-panel:
    backgroundColor: "{colors.obsidian-surface}"
    textColor: "{colors.pure-chalk}"
    rounded: "{rounded.md}"
  callout:
    backgroundColor: "{colors.obsidian-surface}"
    textColor: "{colors.silver-ink}"
    rounded: "{rounded.sm}"
    padding: "13px 15px"
  code-block:
    backgroundColor: "{colors.code-well}"
    textColor: "{colors.pure-chalk}"
    typography: "{typography.mono}"
    rounded: "{rounded.sm}"
    padding: "14px 72px 14px 16px"
---

# Design System: Dizel Documentation & Model Hub

## Overview

**Creative North Star: "The Obsidian Lab Bench"**

The Dizel documentation and model hub (`docs/`) is engineered as an obsidian-first developer platform modeled on the craft bar of Ollama, Vercel, and DeepSeek. Every viewport prioritizes immediate execution and verifiable depth: the primary `ollama run D4niel-dev/Dizel-1.6-Preview` command leads the opening screen alongside a live sparse MoE router explorer, a four-cell ruled evidence ledger, and interactive `core-v4` benchmark scorecards. The tone is engineering-honest and restrained, treating published checkpoints, scaling tiers, and planned work as distinct states rather than marketing promises.

Visually, the system relies on pure monochrome contrast, stepped neutral surfaces, 1px hairline structure, and self-hosted `Geist` + `Geist Mono` typography with tabular numerals. Color is withheld from decoration and branding chrome; emerald and amber exist strictly as semantic telemetry for shipped artifacts, active MoE experts, top benchmark bars, and in-progress scaling states. The system ships in Obsidian Dark by default and flips cleanly to Crisp Daylight Light mode via `data-theme="light"` persisted in `localStorage` (`dizel.site.theme`), while keeping code wells and desktop screenshots anchored on dark surfaces.

Confirmed visual rejections are enforced across every page: zero purple or violet neon accents, zero gradient display text, zero decorative section kickers, zero nested card frames, and zero thick colored left-border callouts.

**Key Characteristics:**
- **Obsidian-first monochrome restraint** with pure inverted primary CTAs and full daylight light-mode parity.
- **Semantic-only chroma** restricted exclusively to emerald (Published, Verified, Live, active MoE experts, top column bar) and amber (Scaling, warning callouts, limitation markers).
- **Instrument-grade typography** pairing tight-tracked `Geist` headings with `Geist Mono` tabular numerals across metrics, tables, code benches, and charts.
- **Flat hairline geometry** using stepped neutral surfaces and crisp 1px borders rather than drop shadows or frosted cards.
- **Zero-dependency static interactivity** powered by vanilla JS for tabbed CLI copy benches, 4E/10E MoE routing simulation, inline SVG scorecard switching, and scrollspy TOCs.

## Colors

The palette is a disciplined monochrome neutral scale anchored in deep obsidian (or pure daylight white in light mode), punctuated only by high-contrast inverted actions and two strictly semantic status hues.

### Primary
- **Pure Chalk Action** (`obsidian-ground` / `pure-chalk` inversion): Primary buttons, active segmented controls, and selected router token pills invert the foreground and background—Pure Chalk (`#fafafa`) fill with Obsidian Ground (`#09090b`) text in dark mode (hovering to `#e4e4e7`), flipping to Obsidian Ground (`#09090b`) fill with Daylight Ground (`#ffffff`) text in light mode (hovering to `#27272a`). Focus outlines follow `--focus` (`#fafafa` dark / `#09090b` light).

### Secondary
- **Emerald Live** (`#22c55e` dark / `#16a34a` light; text `#4ade80` dark / `#15803d` light; soft tint `rgba(34, 197, 94, 0.12)` dark / `rgba(22, 163, 74, 0.10)` light; hairline `rgba(34, 197, 94, 0.30)` dark / `rgba(22, 163, 74, 0.28)` light): Strictly reserved for shipped reality and active state—`Published` and `Verified` status badges, the navbar `1.6 Preview live` pill, active top-k expert cells and progress bars in the MoE Router Lab, highlighted router/SwiGLU nodes in the architecture pipeline, the `$` shell prompt, `"Copied"` clipboard confirmation, positive status callouts, and the single highest-scoring category bar in `Columns` chart mode.

### Tertiary
- **Amber Scaling** (`#f59e0b` dark / `#d97706` light; text `#fbbf24` dark / `#b45309` light; soft tint `rgba(245, 158, 11, 0.12)` dark / `rgba(217, 119, 6, 0.10)` light; hairline `rgba(245, 158, 11, 0.32)` dark / `rgba(217, 119, 6, 0.30)` light): Strictly reserved for in-progress scaling and caution—`Scaling` maturity badges (such as `Dizel 1.6 Flash`), warning callouts, and limitation list markers.

### Neutral
- **Obsidian Dark Scale (Default)**: Obsidian Ground (`#09090b`) for page canvas; Obsidian Surface (`#111114`) for cards, tables, callouts, secondary buttons, and footer; Elevated Surface (`#18181c`) for panel headers, table headers, hover rows, active sidebar/TOC links, and inline code pills; Recessed Surface (`#222228`) for idle MoE expert bar tracks; Hairline Dark (`#232329`) for structural 1px rules; Strong Hairline (`#34343d`) for interactive button, command bench, and scrolled-header borders.
- **Dark Ink Hierarchy**: Pure Chalk (`#fafafa`) for headings, primary values, and active links; Silver Ink (`#b4b4bd`) for body prose and table cells; Slate Muted (`#9494a0`) for metadata, table headers, eyebrows, and idle router states.
- **Permanent Dark Code Well**: Code Well (`#0d0d10`) with `#f4f4f5` foreground and `#71717a` (dark) / `#8a8a96` (light) comments stays dark in both light and dark themes across `.s-cmd-row`, `.s-code`, and `.s-shot-frame`.
- **Benchmark Bar Ramp**: Monochrome four-step series hierarchy—Primary (`#fafafa` dark / `#09090b` light) for `1.6 Preview :latest`, Secondary (`#a1a1aa` dark / `#52525b` light) for `1.6 Preview :old`, V1.5 (`#71717a`) for `1.5 SFT`, and Ref (`#52525b` dark / `#9ca3af` light) for `1.5 Distill`.
- **Daylight Light Scale (`data-theme="light"`)**: Daylight Ground (`#ffffff`), Surface (`#f8f8fa`), Elevated Surface (`#f1f1f4`), Recessed Surface (`#e4e4e9`), Ink (`#09090b`), Secondary Ink (`#3f3f46`), Muted Ink (`#575760`), Hairline (`#e4e4e7`), and Strong Hairline (`#d4d4d8`).

### Named Rules
**The Semantic-Only Chroma Rule.** Never use color for decorative headings, gradients, hero glows, or brand accents; emerald (`#22c55e` / `#16a34a`) and amber (`#f59e0b` / `#d97706`) appear exclusively on truthful status telemetry, active MoE experts, warnings, and the top column benchmark bar—and purple/violet is strictly banned.

**The Inverted Monochrome Action Rule.** Primary interactive commitment is expressed by inverting the canvas and foreground (`#fafafa` on `#09090b` in dark mode; `#09090b` on `#ffffff` in light mode) rather than introducing a colored brand accent button.

**The Permanent Dark Code Well Rule.** Terminal command rows, fenced code blocks, and desktop app frames remain anchored on `#0d0d10` even in daylight light mode so CLI commands and screenshots preserve uniform contrast.

## Typography

**Display Font:** `Geist` (self-hosted variable font `100–900`, with `-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif` fallback)
**Body Font:** `Geist` (with `-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif` fallback)
**Label/Mono Font:** `Geist Mono` (self-hosted weight `400`, with `"Cascadia Mono", Consolas, ui-monospace, monospace` fallback)

**Character:** Tight, high-clarity technical precision. `Geist` handles display headlines and long-form engineering prose with crisp negative tracking on large titles (`-0.035em` to `-0.02em`), while `Geist Mono` enforces tabular alignment across model specs, CLI commands, status badges, SVG axes, and benchmark tables.

### Hierarchy
- **Display** (`680` weight, `clamp(2.35rem, 4.4vw, 3.65rem)`, `1.04` line-height, `-0.035em` letter-spacing, `text-wrap: balance`): Landing hero headline only. Document and guide page `h1` step down to `clamp(1.9rem, 3.2vw, 2.75rem)` (`1.08` line-height) and `clamp(1.85rem, 3vw, 2.4rem)` (`1.1` line-height) at weight `680` and `-0.03em` tracking.
- **Headline** (`650` weight, `clamp(1.65rem, 2.8vw, 2.25rem)`, `1.12` line-height, `-0.03em` letter-spacing, `text-wrap: balance`): Major landing section headers (`.s-section-head h2`).
- **Title** (`650` weight, `22px` on model card / `20px` on docs, `-0.025em` to `-0.02em` letter-spacing): Long-form article `h2` headings with `scroll-margin-top: 80px`; subsection `h3` headings sit at `16px` (`620` weight) on model card and `15.5px` (`600` weight) in docs.
- **Body** (`400` weight, `15px` base, `1.6` line-height): Default reading text across pages and tables (`13.5px` in dense matrices, `13px` in paper tables). Hero deck sits at `16.5px` (`1.58` line-height, `max-width: 56ch`); docs lede and abstract sit at `16px` (`1.6–1.62` line-height). Long-form reading columns cap prose width at `60ch` (section copy), `68ch` (model card paragraphs/callouts), and `72ch` (docs main column).
- **Label** (`400–500` weight, `11px–11.5px`, `0.06em` tracking, uppercase for sidebar/rail/footer column titles; sentence case for table headers, status pills, and chart axes): Monospace metadata, navigation group titles, tags, and breadcrumbs.
- **Mono & Ledger Metric** (`Geist Mono`, `13px` at `1.55` line-height for code blocks and CLI rows; `20px`, `600` weight, `-0.02em` tracking for `.s-ledger-v`): All numerical telemetry, parameter counts, pass rates, and code spans.

### Named Rules
**The Tabular Numerals Rule.** Every benchmark figure, parameter count, ledger value, table numeric column, and MoE weight readout MUST use `Geist Mono` with `font-variant-numeric: tabular-nums` and right alignment in tables so digits align vertically for instant scanning.

**The Zero-Kicker & Zero-Gradient Rule.** Never prepend uppercase eyebrow kickers above headlines and never apply gradient fills to display text; hierarchy is established strictly through scale, weight (`650–680`), negative letter-spacing, and monochrome ink contrast.

## Layout

The site uses a centered single-shell spatial model constrained to `1200px` (`--shell`) with fluid horizontal gutters (`clamp(18px, 4vw, 40px)`). Vertical rhythm separates major landing bands with full-bleed `1px` bottom borders and `clamp(56px, 6vw, 88px)` (`--section-y`) vertical padding; the opening hero band uses `clamp(42px, 5vw, 72px)` top and `clamp(40px, 4.5vw, 64px)` bottom padding so the headline, CLI bench, MoE Router Lab, and ruled evidence ledger fit cleanly in the first viewport.

Page architectures follow four concrete grid topologies:
- **Landing Hero & Ledger:** Two-column asymmetric grid (`minmax(0, 1.04fr) minmax(0, 0.96fr)`, `align-items: stretch`, gap `clamp(28px, 3.8vw, 52px)`) above a four-column ruled evidence ledger (`repeat(4, minmax(0, 1fr))`) separated by internal 1px vertical rules.
- **Editorial Showcase & Sections:** Section headers pair headline and copy in a bottom-aligned split (`1fr` / `1.15fr`, gap `16px 48px`, `32px` bottom margin). The Desktop + TUI showcase splits `1.3fr` screenshot frame to `0.7fr` ruled specification list (`24px` gap).
- **Model Card (3-Column Technical Paper):** `170px` sticky left section nav (`top: 78px`), `minmax(0, 1fr)` main article (prose capped at `68ch`), and `236px` sticky right metadata rail (`32px` gap).
- **Documentation Guides (3-Column Manual):** `215px` sticky left guide nav, `minmax(0, 1fr)` reading column (`max-width: 72ch`), and `195px` sticky right on-page TOC (`44px` gap), preceded by a slim documentation utility bar (`.s-docs-bar`).
- **Footer:** Four-column grid (`1.5fr` brand summary + `3 × 1fr` link columns, `32px` gap) over a bottom flex legal/metadata strip.

### Responsive Breakpoints
- **Tablet & Narrow Desktop (`<= 1060px`):** Hero, section headers, product showcase, index grid, and model card collapse to a single column. The 4-cell evidence ledger reflows into a `2 × 2` hairline grid. The model card's left nav hides and its right metadata rail becomes static. The docs layout drops the right on-page TOC to a 2-column grid (`195px` sidebar + `1fr` main).
- **Mobile Navigation & Docs Collapse (`<= 780px`):** Topbar links, live status pill, and Install CTA hide behind the `34px` menu button opening the fixed full-width `.s-mobile-menu` drawer (`top: 58px`). Docs layout collapses to 1 column, replacing the sticky sidebar with a collapsible `<details>` menu (`.s-docs-mobile`). The 10-expert MoE grid wraps from 5 columns to 2 columns (hiding its 10-track horizontal fanout SVG so wires never misalign), the footer reflows to 2 columns, and prev/next navigation cards stack left-aligned.
- **Compact Phone (`<= 520px`):** The evidence ledger stacks into 1 column with top hairline dividers; the 6-token router selector wraps from 3×2 to 2×3, the 4-expert MoE grid wraps from 4 columns to 2 columns (hiding the horizontal fanout SVG), and the footer stacks to 1 column.
- **Reduced Motion (`prefers-reduced-motion: reduce`):** Disables smooth scrolling (`scroll-behavior: auto`) and sets all transition and animation durations to `0.01ms`.

### Named Rules
**The Hairline-Band Rhythm Rule.** Divide horizontal page sections, ledger cells, specification rows, and footer zones with continuous `1px solid var(--line)` rules rather than floating card margins or alternating colored background blocks.

## Elevation & Depth

This is a deliberately flat, tonal-layering system. At rest, surfaces never lift off the canvas with drop shadows; hierarchy is communicated by stepping through four adjacent neutral surfaces (`#09090b` ground → `#111114` surface → `#18181c` elevated header/hover → `#222228` recessed track) bound by `1px` hairlines (`--line` and `--line-2`).

Three controlled depth treatments exist across the entire CSS:
- **Translucent Sticky Navigation**: The `58px` topbar layers over scrolling content using `background: color-mix(in srgb, var(--bg) 86%, transparent)` with `backdrop-filter: blur(12px)`, deepening its bottom border from `--line` to `--line-2` once `window.scrollY > 4` (`[data-scrolled]`).
- **Active Tab Hairline Ring**: The selected CLI command tab separates from the elevated header strip with a crisp zero-blur ring (`box-shadow: 0 0 0 1px var(--line)`).
- **Reserved Soft Shadow Token** (`--shadow-soft: 0 12px 32px rgba(0, 0, 0, 0.45)` dark / `0 12px 32px rgba(9, 9, 11, 0.08)` light): Defined in `:root` for future floating overlays or popovers, intentionally unused on resting page cards.

### Named Rules
**The Flat-By-Default Rule.** Cards, tables, charts, and panels rest flush on the page with `1px` borders and tonal surface steps—never apply ambient drop shadows to static content containers.

**The No-Nested-Cards Rule.** Never stack bordered rounded cards inside other bordered rounded cards; subdivide an instrument panel (such as the CLI bench, MoE Router Lab, or Scorecard panel) using internal `1px` horizontal rules and `--surface-2` header/footer bands instead.

## Shapes

Form language is crisp, rectangular, and mechanical—avoiding overly soft consumer radii while softening raw sharp corners just enough for dense technical instrumentation:
- **Micro Controls & Inline Tokens (`4px`):** Brand icon mark, CLI tab pills, code block copy buttons, inline `<code>` pills, architecture flow nodes, segmented control inner buttons, and `:focus-visible` outline radius.
- **Instrument Cells (`5px`):** Individual MoE expert routing cells and CLI bench copy buttons.
- **Standard Interactive Controls & Blocks (`6px`, `--radius-sm`):** Primary and secondary buttons, `34px` square icon buttons, nav link highlights, segmented control frames, callouts, code blocks, token selector buttons, sidebar/TOC active pills, and prev/next page cards.
- **Primary Instrument Frames (`10px`, `--radius`):** CLI command bench, MoE Router Lab card, scrollable table containers, `core-v4` scorecard panel, and desktop app screenshot frame.
- **Status Pills & Progress Tracks (`999px`):** Status badges (`.s-tag`), navbar live availability badge (`.s-avail`), version pill (`.s-edition`), model card metadata chips (`.s-doc-meta span`), MoE activation bars, and thin custom scrollbars (`8px` wide).
- **Status Dots (`50%` circle):** `6px` dots inside `.s-tag`, `.s-avail`, and `.s-foot-status`; `7px` dot in `.s-router-title`.
- **SVG Chart Bars:** `4px` corner radius (`rx="4"`) on wide single-model columns and `3px` (`rx="3"`) on grouped multi-series bars.

Borders are uniformly `1px solid` across every element. Callouts use a full-perimeter `1px` border (semantic `--ok-line` or `--warn-line` when tinted, `--line-2` when neutral) and never a thick colored left accent stripe.

## Components

Every component is built for low-latency scannability, crisp `140ms` (`--dur-fast`) hover transitions using `cubic-bezier(0.16, 1, 0.3, 1)`, and high-contrast `:focus-visible` rings (`2px solid var(--focus)`, `2px` offset).

### Buttons
Tactile, compact, and strictly monochrome.
- **Shape:** Gently squared technical rectangle (`6px` radius, `min-height: 36px`, `0 14px` horizontal padding, `7px` icon gap).
- **Primary (`.s-btn.is-primary`):** Inverted fill (`#fafafa` bg / `#09090b` ink in dark; `#09090b` bg / `#ffffff` ink in light) with matching `1px` border, `13.5px` weight `550`, `-0.01em` tracking.
- **Secondary (`.s-btn`):** Surface fill (`--surface`), `--ink` text, `1px solid var(--line-2)`.
- **Hover / Focus:** Primary shifts to `--cta-hover` (`#e4e4e7` dark / `#27272a` light); secondary shifts to `--surface-2` with `--ink-3` border over `140ms`. Keyboard focus draws a `2px` solid `--focus` outline with `2px` offset.
- **Icon Button (`.s-icon-btn`):** Square `34px × 34px`, transparent fill, `1px solid var(--line)`, `--ink-2` `16px` stroke/fill SVG; hovers to `--surface` fill, `--line-2` border, and `--ink` icon.
- **Text Link (`.s-text-link`):** Inline `13.5px` weight `500` in `--ink-2` with a muted `--line-2` underline (`0.26em` offset) sharpening to `--ink` on hover.

### Chips & Status Badges
Honest maturity and state indicators—never decorative tags.
- **Style:** Full pill (`999px` radius), `3px 9px` padding, `Geist Mono` `11.5px` (`1.3` line-height), `1px` hairline border, optional leading `6px` status dot.
- **Published / Verified / Live (`.s-tag.is-ok`, `.s-avail`):** Emerald soft fill (`--ok-soft`), emerald border (`--ok-line`), emerald text (`--ok-text`), and `#22c55e` (`#16a34a` light) dot. Used exclusively for verified live artifacts (`1.6 Preview`, `1.5 Dense`).
- **Scaling / In-Progress (`.s-tag.is-warn`):** Amber soft fill (`--warn-soft`), amber border (`--warn-line`), amber text (`--warn-text`), and `#f59e0b` (`#d97706` light) dot. Used exclusively for active scaling work (`1.6 Flash`).
- **Planned / Untrained (`.s-tag.is-muted`):** Transparent fill, `1px solid var(--line)`, `--ink-3` text, neutral muted dot. Used exclusively for planned tiers with no trained artifact (`1.6 Pro`).
- **Neutral Spec Chip (`.s-tag`, `.s-doc-meta span`):** Neutral muted fill (`--muted-soft` or `--surface`), `--muted-line` / `--line` border, `--ink-2` text for architecture specs (`4E · top-2`, `Apache-2.0 weights`).

### Cards / Containers
Flat hairline enclosures subdivided by internal rules rather than nested boxes.
- **Corner Style:** `10px` (`--radius`) on top-level frames (tables, command bench, router lab, eval panel, screenshot frame); `6px` (`--radius-sm`) on callouts, code blocks, rail lists, and prev/next cards.
- **Background & Border:** `--surface` fill with `1px solid var(--line)` (or `--line-2` on command bench and callouts); header/footer strips step up to `--surface-2` separated by `1px solid var(--line)`.
- **Shadow Strategy:** Flat at rest (see Elevation & Depth).
- **Tables (`.s-table-scroll` + `.s-matrix` / `.s-paper-table`):** Horizontally scrollable `10px` frame; uppercase/mono `11–11.5px` `--surface-2` header; `13px 16px` (matrix) or `11px 12px` (paper) cell padding; subtle `--surface-2` row hover; lead model row highlighted via `.s-row-lead` (`color-mix(in srgb, var(--surface-2) 65%, transparent)`).
- **Callouts (`.s-callout`, `.s-warn`, `.s-status-note`):** `13px 15px` padding, `6px` radius, full `1px` border; tinted via `.is-ok` (emerald) or `.is-warn` (amber) when communicating live availability or cautions.
- **Code Blocks (`.s-code`):** Permanent `#0d0d10` background, `1px solid #26262e`, `6px` radius, `14px 72px 14px 16px` `<pre>` padding to clear the top-right `Copy` button (`4px 9px`, `11px` mono, `#17171c` bg, turning emerald `.is-done` for `1500ms` on copy).

### Navigation
Low-profile, sticky, and keyboard-accessible across landing, model card, and 8 guide pages.
- **Top Bar (`.s-nav`):** Sticky `58px` bar, `backdrop-filter: blur(12px)`, `86%` `--bg` translucent fill, `1px solid var(--line)` bottom rule (darkening to `--line-2` on scroll). Left brand lockup (`24px` Dizel crescent mark + `15px` weight `650` wordmark + `11px` mono version pill); center 4 links (`13.5px` weight `500`, `6px 11px` padding, `6px` radius, `--surface-2` hover/current state); right live emerald pill, primary `Install →` button, theme toggle (`sun`/`moon` icon swap), and GitHub icon link. Includes a skip-to-content link (`.s-site-skip`) revealed on focus.
- **Mobile Drawer (`.s-mobile-menu`):** Triggered at `<= 780px` by the hamburger `.s-menu` button; fixed below the `58px` bar, full-width `--bg` sheet with `10px 12px` stacked links and Escape-key dismissal.
- **Sidebar & On-Page TOC (`.s-docs-side`, `.s-docs-toc`, `.s-paper-side`):** Sticky at `top: 78px`; `11px` uppercase `Geist Mono` group titles (`0.06em` tracking); `13.5px` links with `5px 10px` (docs) or `6px 10px` (paper) padding; active scrollspy state (`.is-active`) switches to `--surface-2`, `--ink`, and weight `600`. On mobile docs (`<= 780px`), replaced by a native `<details class="s-docs-mobile">` accordion.

### CLI Command Bench
The hero's primary execution control (`.s-cmd-box`, `max-width: 560px`).
- **Structure:** `10px`-radius container bordered in `--line-2`, split into a `--surface-2` tab header (`6px 10px` padding) and a permanent `#0d0d10` terminal execution row (`13px 12px 13px 16px` padding).
- **Tabs & Keyboard Behavior:** Three tabs (`Ollama`, `Desktop & TUI`, `llama.cpp`) with `role="tablist"` and Left/Right arrow-key roving focus (`site.js`). Active tab (`aria-selected="true"`) sits on `--surface` with `box-shadow: 0 0 0 1px var(--line)`. Right-aligned mono meta readout displays artifact format and size (`F16 GGUF · 836 MB`).
- **Command & Copy Action:** Displays a non-selectable emerald `$` prompt (`--ok-text`, `8px` right margin), single-line horizontally scrollable `13px` `Geist Mono` command, and a `Copy` button (`5px 10px`, `#18181d` fill, `#2e2e36` border) that copies via `navigator.clipboard` (with textarea fallback) and confirms `"Copied"` in emerald for `1500ms`.

### Interactive MoE Router Lab
The signature architectural instrument (`.s-router-card`) demonstrating sparse top-k routing live in the first viewport, stretched to share exact top/bottom baselines with the left hero column on desktop.
- **Header & Architecture Toggle:** `--surface-2` header (`12px 16px`) with a semantic `7px` status dot (emerald for Preview, amber for Flash), `12px` mono label (`MoE Router`), an explicit `Simulated` / `Simulated · untrained` pill badge, and a segmented switcher (`.s-seg`) toggling `Preview 4E` (`4` experts, top-2) vs. `Flash 10E` (`10` experts, top-4).
- **Symmetric Token Grid & SVG Fanout:** Six monospace token buttons (`def add(`, `photosynthesis`, `bầu cử`, `2 + 2 =`, `select *`, `Paris`) arranged in an equal-width `3 × 2` CSS grid (`2 × 3` below `520px`) with inverted active state (`--cta-bg` / `--cta-ink`). Below the hairline divider sits the inline `x <token>` + `FP32 Softmax · top-k of N` gate row and a live cubic-Bézier SVG fanout (`viewBox="0 0 460 68"`) connecting the gate hub directly to the expert columns in emerald (`2px` active) vs. dashed hairlines (idle); the horizontal fanout hides cleanly when expert lanes wrap to 2 columns on compact screens.
- **Expert Activation & Active Compute Budget:** Each `.s-expert-cell` (`5px` radius, `9px 9px 8px` padding) displays `E0..En`, softmax percentage or `idle`, a GPU-only `4px` bar (`transform: scaleX(var(--s))` over `360ms`), and per-expert parameter state (`70.8M · awake/skip` in Preview 4E). A hairline-divided Active Compute Budget strip below visualizes exact per-token sparsity (`293.7M / 435.3M (67.5%)` in Preview 4E; `760.0M / 1.55B (48.9%)` in Flash 10E) with Shared Spine, Active FFN, and Skipped segments.
- **Single-Row Footer Readout:** `--surface-2` footer keeps routing disclosure (`Dropless top-2 · renorm · simulated weights` or `Upcycled 10E spec · top-4 · untrained`) and live awake count (`E0 + E2 · 2/4 awake`) on one crisp line at desktop widths.

### core-v4 Scorecard SVG Charts
Self-contained vanilla-JS SVG charting instrument (`.s-eval-panel`) deployed on both the landing page and model card.
- **Header & Mode Switcher:** `--surface-2` bar pairing a bold `14px` chart title + `11.5px` mono provenance subtitle with a `.s-seg` toggle (`Grouped` default vs. `Columns`).
- **SVG Geometry:** Responsive `viewBox="0 0 760 276"` canvas (`20px 20px 14px` padding) with five horizontal gridlines (`0%`, `25%`, `50%`, `75%`, `100%`) in `--line` (`--line-2` baseline), `11px` mono Y-axis labels, `12px` `Geist` category labels (`Overall`, `Coding`, `Formatting`, `Conversation`, `Reasoning`, `Memory`), and `10.5px` mono top value labels.
- **Data Encoding:** `Grouped` mode plots all four pinned `core-v4` models (`1.6 Preview :latest`, `1.6 Preview :old`, `1.5 SFT`, `1.5 Distill`) using the four-step monochrome bar ramp (`rx="3"`, `3px` intra-group gap). `Columns` mode isolates `1.6 Preview :latest` (`rx="4"`), coloring `Overall` in `--bar-primary`, the top category (`Coding 60.0%`) in emerald `--bar-highlight`, and remaining categories in `--bar-secondary`.
- **Legend & Separation Rule:** A centered flex legend updates dynamically per mode. Older 103-case `core-v3` Ollama baselines are never mixed into the `core-v4` chart; they remain separated in prose notes and dedicated model-card tables.

## Do's and Don'ts

### Do:
- **Do** default to Obsidian Dark (`#09090b` ground, `#111114` surface, `#232329` hairlines) and verify every new component in Crisp Daylight Light (`data-theme="light"`) before shipping.
- **Do** restrict color accents strictly to emerald (`#22c55e` / `#16a34a`) for live/published/active states and amber (`#f59e0b` / `#d97706`) for scaling/warning states.
- **Do** pair `Geist` (`650–680` tight-tracked headings, `15px` `1.6` body) with `Geist Mono` (`tabular-nums`) for every benchmark number, parameter count, CLI command, and status pill.
- **Do** visually separate model maturity states on every mention—`Published` (emerald) for 1.6 Preview and 1.5, `Scaling` (amber) for 1.6 Flash, and `Planned` (muted) for 1.6 Pro—and label simulated router weights explicitly.
- **Do** keep code blocks, CLI benches, and desktop app frames on `#0d0d10` across both themes, and preserve `prefers-reduced-motion: reduce` and keyboard navigation (`:focus-visible`, arrow keys on tabs, Escape on mobile menu).
- **Do** keep all `core-v4` (161-case) charts and tables strictly isolated from `core-v3` (103-case) external reference baselines.

### Don't:
- **Don't** introduce purple, violet, indigo, or neon gradient accents anywhere in UI chrome, badges, charts, or display typography.
- **Don't** add decorative uppercase eyebrow kickers above headlines, gradient text treatments, or ambient drop shadows on resting cards and panels.
- **Don't** nest bordered rounded cards inside other bordered rounded cards, or style callouts with thick colored left borders instead of crisp `1px` full-perimeter hairlines.
- **Don't** fabricate checkpoints, benchmark scores, or weights for `Dizel 1.6 Flash` or `Dizel 1.6 Pro`, or blur planned roadmap specs with shipped Ollama/HF artifacts.
- **Don't** use marketing hype copy ("seamless", "empower", "orchestrate") or introduce external CSS/JS build frameworks outside `python docs/tools/build_site.py`.
