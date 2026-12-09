# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

- **Local AI enthusiasts & developers** who want to run a compact, transparent language model locally via Ollama (`ollama run D4niel-dev/Dizel-1.6-Preview`), `llama.cpp`, or the Dizel Desktop/TUI clients without cloud lock-in.
- **ML builders & researchers** inspecting a from-scratch sparse MoE model (architecture, router behavior, `core-v4` 161-case scorecard benchmarks, GGUF conversion, and the 1.55B Flash upcycling roadmap).

## Product Purpose

`d4niel-dev.github.io/Dizel/` is the official documentation, model showcase, and release hub for **Dizel** — a from-scratch small language model family and its local desktop (Electron + React), terminal (Textual TUI), and FastAPI sidecar clients. Success means a visitor can go from landing to running `Dizel 1.6 Preview` or installing the app in under a minute, while technical visitors can verify every published claim against real checkpoints, `core-v4` scorecards, and training records.

## Positioning

Unlike fine-tunes or closed wrappers, Dizel trains its own weights from scratch in public, publishes both native PyTorch checkpoints and verified F16 GGUF files on Ollama and Hugging Face, pairs them with its own local Desktop + TUI clients, and reports unvarnished pinned benchmark results (`core-v4` 161-case suite) — explicitly separating shipped artifacts from in-progress tiers.

## Operating Context

- Static site assembled by `python docs/tools/build_site.py` from `docs/_site/` fragments, layouts, and partials, deployed directly from `docs/` to GitHub Pages (`https://d4niel-dev.github.io/Dizel/`).
- Scope of remake: public showcase pages (`index.html`, `model.html`, `releases.html`, `404.html`) and all 8 documentation pages under `docs/guide/` (`index`, `install`, `launch`, `capabilities`, `modes`, `providers`, `sessions`, `plugins`). `docs/demo.html` stays intact and linked.
- Cross-platform local tooling (Windows, macOS, Linux; Python 3.10+, Ollama, `llama.cpp`, npm launcher `@d4niel-dev/dizel`).

## Capabilities and Constraints

- Zero external build-tool dependencies: pure static HTML, CSS, and vanilla JS built by `docs/tools/build_site.py` (which auto-injects `APP_VERSION` from `dizel_core/version.py` and the live GUI/TUI parity table from `dizel_core/capabilities.py`).
- Must preserve existing canonical URLs (`index.html`, `model.html`, `releases.html`, `404.html`, `guide/*.html`, `demo.html`), SEO/JSON-LD metadata, light/dark theme persistence (`theme-init.html`), and interactive elements (interactive MoE router explorer, copyable install/CLI commands, sidebar + on-page TOC).
- Honest tier states (never blur published vs in-progress):
  - **Dizel 1.5** (`454.78M` dense, 100K SentencePiece): Published (Ollama, HF, Desktop/TUI, dense control).
  - **Dizel 1.6 Preview (M1)** (`435.3M` total / `293.7M` active, 4-expert top-2 MoE, Qwen2.5 151,936 BPE, ChatML, SFT step 6,000 `val_loss=1.8160` & step 2,000 `val_loss=1.8409`): **Published** on Ollama (`D4niel-dev/Dizel-1.6-Preview:latest` & `:old`, 836.1 MB F16 GGUF) and Hugging Face (`D4-Labs/Dizel-1.6-Preview`).
  - **Dizel 1.6 Flash** (`1.55B` total / `760M` active, 10-expert top-4 MoE, upcycled from Preview M1 via `expand_v16_checkpoint.py`, 12B–16B pretrain + SFT/Distill/DPO/GRPO): Configured & in active preparation / scaling.
  - **Dizel 1.6 Pro** (`2.5B+` planned MoE tier): Planned, no trained artifact.

## Brand Commitments

- Brand name: **Dizel** (by **D4niel-dev** / **D4-Labs**).
- Official visual assets in `docs/assets/`:
  - Logo icon: `docs/assets/demo/Dizel.png` (crescent swirl)
  - Wordmark: `docs/assets/eval/dizel-wordmark.png`
  - Desktop app screenshots: `docs/assets/site/app-desktop.webp` / `app-desktop.png`
  - Provider icons: `docs/assets/providers/` and `docs/assets/providers/mono/`
  - Self-hosted variable fonts: `Archivo`, `Geist`, `Geist Mono`, `Newsreader`, `Outfit` in `docs/assets/fonts/`
- Tone: direct, engineering-honest, concrete (no hype words like "seamless", "empower", "orchestrate", or inflated benchmark claims).

## Evidence on Hand

- Verified `core-v4` (161-case) scorecards in `data/scorecards/`:
  - `Dizel 1.6 Preview (:latest, 6k SFT)`: `54/161` (`33.54%` pass rate, `34.44%` avg; Conversation `40.87%`, Coding `60.00%`, Formatting `53.33%`, Reasoning `20.14%`, Memory Recall `16.67%`).
  - `Dizel 1.6 Preview (:old, 2k SFT)`: `48/161` (`29.81%` pass rate, `30.82%` avg; Conversation `24.12%`, Coding `65.00%`, Formatting `53.33%`, Reasoning `21.55%`, Memory Recall `25.00%`).
  - `Dizel 1.5 SFT`: `24/161` (`14.91%` pass rate, `16.06%` avg; Conversation `16.19%`, Coding `45.00%`, Formatting `33.33%`, Reasoning `5.70%`, Memory Recall `0.00%`).
  - `Dizel 1.5 Distill`: `24/161` (`14.91%` pass rate, `15.93%` avg; Conversation `14.14%`, Coding `45.00%`, Formatting `26.67%`, Reasoning `5.41%`, Memory Recall `16.67%`).
- Verified `core-v3` (103-case) Ollama reference baselines in `data/scorecards/`: `lfm3:latest` (`76/103`, `73.79%`), `gemma4:e2b` (`77/103`, `74.76%`), `lfm3-omni:latest` (`88/103`, `85.44%`) — always labeled `core-v3` and never conflated with `core-v4`.
- Pretrain holdout metric: `1.0624` bits/byte on 500-document holdout at step 20,500; best pretrain `val_loss=3.1064` at step 45,500.
- Live links: `https://ollama.com/D4niel-dev/Dizel-1.6-Preview`, `https://huggingface.co/D4-Labs/Dizel-1.6-Preview`, `https://github.com/D4niel-dev/Dizel`.
- Absences (must not fabricate): no trained 1.55B Flash or 1.6 Pro checkpoints/scores yet; no standardized public leaderboard submissions beyond pinned `core-v4`.

## Product Principles

1. **Instant action, verifiable depth:** Put the one-line Ollama command and app install immediately within reach, then back every claim with real architecture specs and `core-v4` numbers.
2. **Radical honesty about maturity:** Visually distinguish published artifacts (`v1.5`, `v1.6 Preview`), active scaling (`v1.6 Flash 1.55B`), and planned tiers (`v1.6 Pro`).
3. **Reading-grade documentation:** The 8 `guide/` pages are working technical manuals — clarity, scannable commands, keyboard navigation, and zero clutter outrank decoration.
4. **Zero-dependency maintainability:** Everything compiles cleanly through `python docs/tools/build_site.py` so future model updates take minutes, not a build pipeline rewrite.
