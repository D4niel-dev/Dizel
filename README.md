<div align="center">
  <img src="docs/assets/eval/dizel-wordmark.png" alt="Dizel logo">
</div>

<p align="center">
  <strong>Dizel</strong> — small sparse MoE & dense language models trained from scratch,<br>
  with a local Electron desktop app and Textual TUI (<code>v2.0.5</code>).
</p>

<p align="center">
  <a href="https://github.com/D4niel-dev/Dizel/releases"><img alt="App release" src="https://img.shields.io/github/v/release/D4niel-dev/Dizel?style=flat-square&label=app&color=4457D5"></a>
  <a href="https://ollama.com/D4niel-dev/Dizel-1.6-Preview"><img alt="Ollama: Dizel 1.6 Preview" src="https://img.shields.io/badge/ollama-Dizel--1.6--Preview-111114?style=flat-square"></a>
  <a href="https://huggingface.co/D4-Labs/Dizel-1.6-Preview"><img alt="Hugging Face: D4-Labs/Dizel-1.6-Preview" src="https://img.shields.io/badge/huggingface-D4--Labs%2FDizel--1.6--Preview-FFD21E?style=flat-square&logoColor=black"></a>
  <a href="https://github.com/D4niel-dev/Dizel/blob/main/LICENSE"><img alt="Code license: MIT" src="https://img.shields.io/github/license/D4niel-dev/Dizel?style=flat-square&color=4457D5"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="PyTorch 2.1+" src="https://img.shields.io/badge/pytorch-2.1%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white">
  <img alt="Desktop: Electron + React" src="https://img.shields.io/badge/desktop-Electron%20%2B%20React-47848F?style=flat-square&logo=electron&logoColor=white">
  <img alt="TUI: Textual" src="https://img.shields.io/badge/tui-Textual-5A5AFF?style=flat-square">
</p>

<p align="center">
  <sub>2,048-token context · F16 GGUF · MIT code / Apache-2.0 weights · Windows, macOS, Linux</sub>
</p>

<p align="center">
  <a href="#start-here">Start here</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#benchmarks-core-v4-161-cases">Benchmarks</a> ·
  <a href="https://d4niel-dev.github.io/Dizel/model.html">Model card</a> ·
  <a href="#training">Training</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="https://d4niel-dev.github.io/Dizel/">Docs</a> ·
  <a href="https://d4niel-dev.github.io/Dizel/demo.html">Interface demo</a>
</p>

**Dizel** is a family of small language models trained from scratch in public, plus the local software that runs them. The repository contains the model architecture, pretraining and post-training pipelines, a GGUF/safetensors converter, a Textual terminal client, an Electron desktop app, and the FastAPI sidecar they share.

**Dizel 1.6 Preview (M1)** (`435.3M` total / `293.7M` active sparse MoE) is live on [Ollama](https://ollama.com/D4niel-dev/Dizel-1.6-Preview) and [Hugging Face](https://huggingface.co/D4-Labs/Dizel-1.6-Preview), more than doubling **Dizel 1.5** on our pinned 161-case `core-v4` scorecard while using 35% fewer active parameters per token. **Dizel 1.6 Flash** (`1.68B` total / `892M` active native Qwen2-MoE) is currently scaling up.

> **Release tags version the GUI & TUI app, not the model.** `v2.0.5` is the Electron desktop app, Textual TUI, npm launcher, and FastAPI sidecar release—not a model weight version. Model generations (`Dizel 1.5`, `Dizel 1.6 Preview`, `Dizel 1.6 Flash`) live in `model/dizel_info.py` and ship independently on Ollama and Hugging Face.

> **Status in one line:** App **v2.0.5** is live (Agent workspace + mode scorecards); **Dizel 1.6 Preview (M1)** and **Dizel 1.5** are published as verified F16 GGUFs; **Dizel 1.6 Flash (1.68B Qwen2-MoE)** is in Phase A data preparation (`18B` corpus) and staged upcycling.

---

## Start here

**Model** · [Status](#status) · [Benchmarks](#benchmarks-core-v4-161-cases) · [What's new](#whats-new) · [What's coming](#whats-coming) · [Architecture](#architecture) · [VRAM guide](#vram-guide)

**Use** · [Quick start](#quick-start) · [Using Dizel](#using-dizel) · [Extending Dizel](#extending-dizel)

**Train** · [Training](#training) · [Overfitting on small data](#overfitting-on-small-data) · [FAQ](#faq) · [References](#references)

---

## Status

| Track                      | Status                           | What it is                                                                                                                                                                                                                                                       |
| -------------------------- | -------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Dizel App (GUI & TUI)**  | **Shipped (`v2.0.5`)**           | Electron + React desktop app, Textual TUI, FastAPI sidecar, and `@d4niel-dev/dizel` npm launcher. Versions the client software independently of model weights.                                                                                                   |
| **Dizel 1.6 Preview (M1)** | **Published (research preview)** | `435.3M` total / `293.7M` active. 4-expert top-2 dropless MoE, Qwen2.5 151,936 BPE vocab, ChatML. Live F16 GGUFs (`836.1 MB`) on [Ollama](https://ollama.com/D4niel-dev/Dizel-1.6-Preview) and [Hugging Face](https://huggingface.co/D4-Labs/Dizel-1.6-Preview). |
| **Dizel 1.6 Flash**        | **Scaling (in progress)**        | `1.68B` total / `892.0M` active. 10-expert top-4 + gated shared expert (`+sh=1792`), staged native `qwen2moe` upcycling from Preview M1 pretrain (`step 45,500`) on an `18B` token corpus.                                                                       |
| **Dizel 1.5**              | **Published (dense baseline)**   | `454.78M` dense decoder. 100K SentencePiece vocabulary, 2,048-token context, F16 GGUF (`ollama run D4niel-dev/Dizel-1.5`). Dense control for all v1.6 comparisons.                                                                                               |
| **Dizel 1.6 Pro**          | **Planned**                      | Future larger MoE tier (`configs/v16_pro.py`). Configured, not trained; no artifact exists.                                                                                                                                                                      |

### Benchmarks (`core-v4`, 161 cases)

All models below were scored on Dizel's pinned 161-case `core-v4` suite (`temperature=0.2`, `top_p=1.0`, `max_tokens=256`, neutral system prompt) spanning conversation, coding, formatting, MMLU/ARC-Easy/GSM8K reasoning, and bAbI memory recall.

<p align="center">
  <img src="docs/assets/eval/v16-preview-grouped.png" alt="Dizel 1.6 Preview vs Dizel 1.5 grouped core-v4 breakdown">
</p>

| Metric (`core-v4`) | **1.6 Preview (`:latest`, 6k SFT)** | 1.6 Preview (`:old`, 2k SFT) | 1.5 SFT      | 1.5 Distill  |
| ------------------ | -----------------------------------:| ----------------------------:| ------------:| ------------:|
| Active / Total     | **293.7M / 435.3M**                 | 293.7M / 435.3M              | 454.8M dense | 454.8M dense |
| Passed (of 161)    | **54**                              | 48                           | 24           | 24           |
| **Pass rate**      | **33.54%**                          | 29.81%                       | 14.91%       | 14.91%       |
| **Avg score**      | **34.44%**                          | 30.82%                       | 16.06%       | 15.93%       |
| Conversation       | **40.87%**                          | 24.12%                       | 16.19%       | 14.14%       |
| Coding             | 60.00%                              | **65.00%**                   | 45.00%       | 45.00%       |
| Formatting         | **53.33%**                          | **53.33%**                   | 33.33%       | 26.67%       |
| Reasoning          | 20.14%                              | **21.55%**                   | 5.70%        | 5.41%        |
| Memory recall      | 16.67%                              | **25.00%**                   | 0.00%        | 16.67%       |

> **Pretrain & parity baselines:** Preview M1 pretrained on 3B tokens (`1.0624` BPB on the fixed 500-document holdout at step 20,500; best pretrain `val_loss=3.1064` at step 45,500) before ChatML SFT (`:latest` at step 6,000, `val_loss=1.8160`; `:old` at step 2,000, `val_loss=1.8409`). Its F16 GGUF matches PyTorch in live `llama.cpp` to `cos = 0.999999` with `100.00%` top-1 agreement. Note that `core-v4` is a fast internal regression suite, not a 1:1 replacement for full public `lm-evaluation-harness` leaderboards.

---

## What's new

**Current app release (`v2.0.5`, 2026-12-09 — GUI & TUI clients):**

- **Agent workspace beside Chat:** Turn a goal + project folder into a persisted task with a live plan, tool activity drawers, deliverables, per-task approval policy, stop, and follow-up. Adds `make_dir`, `move_file`, `copy_file`, and `append_file` with live diff sheets and sub-agent report verification.
- **Mode scorecards (`core-v4` + mode suites):** The Evaluation tab scores `Fast`, `Turbo`, `Ultrafast`, `Coding`, `Planning`, and `Deep thinking` using each mode's actual system clause, sampling, and reply budget.
- **v1.6 MoE & `qwen2moe` loader support:** `GGUFBackend` auto-detects ChatML templates (`llama` MoE & `qwen2moe`) and reports accurate sparse MoE parameter counts (`435.28 M`, `1.68 B`); `NativeBackend` handles expanded pretrain init checkpoints cleanly; Settings → Model can show training phase/marker badges (`Dizel 1.6 Preview (SFT · M1 · Best)`).
- See [CHANGELOG.md](CHANGELOG.md) for the complete `v2.0.5` release notes.

**Model & pipeline milestones:**

- **Dizel 1.6 Preview (M1) published:** Verified `836.1 MB` F16 GGUFs (`:latest` & `:old`) and native PyTorch weights are live on [Ollama](https://ollama.com/D4niel-dev/Dizel-1.6-Preview) and [Hugging Face](https://huggingface.co/D4-Labs/Dizel-1.6-Preview).
- **Staged `qwen2moe` migration for Dizel 1.6 Flash:** Added a function-preserving gated shared expert (`shared_expert` + `shared_expert_gate`), smooth $\alpha$-interpolated routing transition ($w_i(\alpha) = \frac{p_i}{S} S^\alpha$), a 4-branch A/B/C/D migration benchmark in `scripts/expand_v16_checkpoint.py`, and native `qwen2moe` GGUF export verified in live `llama.cpp` (`cos = 0.999998`, `100%` top-1).
- **Remade docs & model hub:** Rebuilt [d4niel-dev.github.io/Dizel](https://d4niel-dev.github.io/Dizel/) with an interactive 4E/10E MoE router lab, `core-v4` SVG scorecards, and updated guides.

### 1. The desktop app is Electron now (v2.0.0)

The PySide6 app is gone. `inference/gui/` is an Electron + React + TypeScript shell over the same Python engine. It talks to a FastAPI sidecar (`api/`) on `127.0.0.1` with a fresh per-launch token, so the window never imports torch and the HTTP surface is not reachable from another origin.

What shipped in the rewrite:

- Frameless window, tray icon, and a global `Ctrl+Shift+Space` summon hotkey.
- Streaming chat over SSE, markdown + GFM tables, syntax-highlighted code, copy/regenerate, stop generation.
- Thumb-up/down feedback on finished replies, with optional reasons and a free-form note stored locally in `data/feedback/feedback.jsonl` (or the packaged app's user-data equivalent).
- Session list from disk with rename, pin, archive, delete, search, import, and JSON export.
- Model loader with named stages and an elapsed counter instead of a fake percentage.
- Provider grid for hosted APIs, Ollama discovery, and any OpenAI-compatible endpoint.
- Settings for checkpoint, device, sampling, system prompt, appearance, speech, and shortcuts, plus a separate profile dialog.
- Voice dictation through Whisper, with automatic model download on first use.
- Context warning at 80% of the window, edit-and-resend, and handoff to a new chat.
- Inline tool rows carry their real output; click one to expand an in-place drawer with a file diff, written content, read output, grep hits, or the sources behind a web search.

### 2. The app installs with npm

Windows users can install the launcher with `npm install -g @d4niel-dev/dizel@latest`. `dizel install` downloads the matching GitHub release, verifies its SHA-256, installs the terminal client, and opens the desktop installer. `dizel doctor` reports what is still missing. The launcher is small; Python and model weights remain separate.

### 3. The TUI is a real client, not a demo

`inference/tui/` is a Textual application with the same engine as the desktop app:

- Single-column chat, `Ctrl+T` session drawer, `Ctrl+R` context rail, `Ctrl+A` artifacts, `Ctrl+K` command palette.
- Slash commands for `/load`, `/model`, `/provider`, `/tier`, `/mode`, `/session`, `/context`, `/export`, `/settings`, and more.
- **Flash** / **Pro** tiers for Dizel checkpoints, and **Fast** / **Planning** / **Coding** / **Thinking** / **Deep Think** modes.
- Tool rows expand in place: edits show their diff, writes show the written content, and searches show hits or source URLs. Click a row to toggle its inline drawer; no separate window.
- Local checkpoints and remote providers in the same surface.
- The status line shows `UPDATE vX` while a release is waiting.
- Headless mode for scripts: `python -m inference.tui.main --prompt "..."`.

### 4. Checkpoint switching is serialized and observable

Both clients share `dizel_core/`:

- A load swaps the backend atomically under a lock; generation and loading cannot overlap.
- A failed load restores the previous model and header instead of leaving an empty runtime.
- `unload_model()` releases the backend cleanly.
- The TUI preloads `dizel_core.model_backend` and `llama_cpp` on the main thread before Textual starts, so the slow native import does not block the event loop.
- `.pt` checkpoints load memory-mapped on CPU and drop the training optimizer state, so a 5 GB pretrain checkpoint does not need 5 GB of resident RAM before the model is built.
- A 20-second load watchdog writes a thread dump to `logs/tui_load_stacks.log`; normal load progress goes to `logs/tui_load.log`.

### 5. v1.6 is a different model, not a bigger v1.5

v1.6 moves from a dense FFN to a **4-expert, top-2 dropless MoE**, switches to the **Qwen2.5 tokenizer**, and trains on **ChatML**. It keeps the same 2,048-token context and the same tied-embedding, RMSNorm, RoPE, GQA, SwiGLU backbone.

The checkpoint format and loader understand both generations. New v1.6 checkpoints default to ChatML, the Qwen tokenizer, and system prompts even when an older save lacks the metadata flags. v1.5 checkpoints keep their raw `<|role|>` path and SentencePiece tokenizer.

### 6. Published models ship as F16 GGUF + native `.pt`

Both **Dizel 1.6 Preview** and **Dizel 1.5** are published as verified **F16 GGUFs** on Ollama and Hugging Face (plus source `.pt` checkpoints for the native loader):

```bash
# Dizel 1.6 Preview (435.3M total / 293.7M active MoE, ~836 MB F16)
ollama run D4niel-dev/Dizel-1.6-Preview

# Dizel 1.5 dense baseline (454.78M dense, ~1.1 GB F16)
ollama run D4niel-dev/Dizel-1.5
```

Q4_K_M and Q8_0 conversions were evaluated and **rejected** for official release (quantization noise degrades small-model generation quality compared to F16 / `.pt`). The published tags are F16.

### 7. The docs are product-led

`docs/index.html` is a landing page for the models and the app, built from `docs/_site/` via `python docs/tools/build_site.py`. It hosts an interactive 4E/10E MoE router lab, live `core-v4` SVG scorecards, and updated guides at [d4niel-dev.github.io/Dizel](https://d4niel-dev.github.io/Dizel/); `docs/demo.html` is a scripted browser replica of the desktop interface, not the live model.

---

## What's coming

### Dizel 1.6 Flash (`1.68B` total / `892.0M` active, native `qwen2moe`)

Preview M1 (`435.3M` / `293.7M` active) proved the MoE architecture and doubled Dizel 1.5 on `core-v4`. The next milestone scales Preview M1's finished pretrain checkpoint (`step 45,500`, 3B tokens) up to **1.68B Flash** (`24L`, `d=1024`, `10` routed experts `top-4` + `1` gated shared expert):

1. **18B benchmark-tuned corpus:** Reuse the cached 3B tokens and stream `+15B` new filtered tokens with an adjusted **`54%` General (`30%` Cosmopedia) / `16%` Code / `16%` Math / `14%` Reasoning** ratio targeted directly at Preview M1's `core-v4` bottlenecks (Reasoning `20%`, Memory recall `17–25%`).
2. **Staged `qwen2moe` continuation (`pretrain_v16.py --config flash-qwen2moe`):** Start from the function-preserving Stage-1 init (`down_proj=0`, `alpha=0.0`), warm up for 500 steps, cosine-ramp routing normalization `alpha: 0 → 1` over 4,000 steps while adapting the shared expert, and finish Phase A on the expanded corpus.
3. **Full post-training pipeline:** ChatML SFT → token-level KD (`Qwen/Qwen2.5-7B-Instruct`) → Skywork-filtered DPO → verifiable GRPO on math/reasoning prompts.
4. **Native `qwen2moe` F16 GGUF export & public evals:** Export with `convert_to_gguf.py --verify`, expand local benchmarking (`core-v5` + `core-v5-lite` for CPU users), and run standard `lm-evaluation-harness` benchmarks alongside the six release gates.

### Stable Dizel 1.6 Flash: six gates

The stable name is allowed only when all six pass:

1. Router utilization is healthy for the final 1,000 steps; no expert below 5%.
2. BPB on the fixed byte-level holdout is not worse than v1.5.
3. The fixed behavioral suite is not worse than v1.5 on math, code, concision, and identity.
4. The safety red-team gate passes.
5. Tokens/sec and RAM are better than v1.5 on the same hardware.
6. Checkpoint save/reload and resume work from a fresh Colab runtime.

Preview does **not** have to beat v1.5; it records the baseline. If a stable gate fails, the name stays **Preview**. If a Preview engineering check fails, the build stays an experimental MoE and is not published.

### Pro, later

`Dizel 1.6 Pro` is a future 1.6B total / 973M active, 8-expert top-4 tier. Its architecture, 3B-token Phase A, and post-training defaults live in `configs/v16_pro.py` (`DIZEL_16_PRO_CONFIG`). No Pro run or artifact exists yet.

### Not planned for 1.6: vision

There is no vision encoder. The model is text-only. The desktop app's image and presentation workspaces are UI placeholders, not multimodal model features.

---

## Quick start

### Run Dizel 1.6 Preview right now (Ollama)

```bash
ollama run D4niel-dev/Dizel-1.6-Preview
```

Downloads the verified `836.1 MB` F16 GGUF (`:latest`, step-6,000 SFT; use `:old` for the step-2,000 SFT snapshot). Weights are also mirrored on [Hugging Face (`D4-Labs/Dizel-1.6-Preview`)](https://huggingface.co/D4-Labs/Dizel-1.6-Preview).

### Requirements

- **Python 3.10+**
- **PyTorch 2.1+** (CUDA strongly recommended for local inference and required for realistic training)
- **Node.js 18+** for the npm launcher and the desktop app
- **Windows** for the `dizel.cmd` launcher; the Python modules run on macOS and Linux too
- Optional: an NVIDIA GPU with a current CUDA build of `llama-cpp-python` for GGUF acceleration

### Install the app (Windows)

```bash
npm install -g @d4niel-dev/dizel@latest
dizel install
dizel doctor
```

The launcher downloads the release that matches its own version. It does not bundle Python or model weights.

### From source

```bash
git clone https://github.com/D4niel-dev/Dizel.git
cd Dizel

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

# Install PyTorch for your CUDA version first (example: CUDA 12.1)
pip install torch --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
```

`requirements.txt` includes the runtime dependencies for both clients and the API sidecar. Training-only packages are listed as optional comments at the bottom.

For GPU-accelerated GGUF inference, reinstall `llama-cpp-python` with CUDA enabled:

```bat
set CMAKE_ARGS=-DGGML_CUDA=on
pip install llama-cpp-python --upgrade --force-reinstall --no-cache-dir
```

### Configure the Hugging Face token (training only)

The v1.6 path downloads the Qwen tokenizer and, for KD, the Qwen teacher. Put the token in `.env` at the repository root:

```dotenv
HF_TOKEN=hf_your_token_here
```

`.env` is ignored by git. The training code loads `HF_TOKEN` without printing it. Never paste the token into a notebook cell, a log, or a commit.

### Launch

From a source checkout, run the repository's Windows launcher:

```bat
dizel
```

Choose:

1. **Terminal UI** — keyboard-first, lives in the shell.
2. **Desktop app** — full window, animations, voice input.

Or start either client directly:

```bash
# Terminal UI
python -m inference.tui.main --checkpoint checkpoints/dizel15/dizel-v15-distill-best.pt --device cuda

# Desktop app (first run installs npm dependencies)
cd inference/gui
npm install
npm run dev
```

If you installed with npm, `dizel tui` and `dizel gui` start the installed clients without a source checkout.

The desktop app auto-detects a Python interpreter that can import FastAPI. Override it with `DIZEL_PYTHON` if needed:

```bash
DIZEL_PYTHON="C:/path/to/python.exe" npm run dev
```

### Headless generation

```bash
python -m inference.tui.main \
  --checkpoint checkpoints/dizel15/dizel-v15-distill-best.pt \
  --device cuda \
  --prompt "Explain what a for loop does in one paragraph."
```

Tokens go to stdout; loader and error messages go to stderr.

### Checkpoints in this repository

| File                                                  | Purpose                                                                                            |
| ----------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| `checkpoints/Dizel-1.6-Preview-sft-final-f16.gguf`    | Published 1.6 Preview (`:latest`, step 6,000 SFT) F16 GGUF (`836.1 MB`, `llama` MoE + ChatML).     |
| `checkpoints/Dizel-1.6-Preview-sft-best-old-f16.gguf` | Published 1.6 Preview (`:old`, step 2,000 SFT) F16 GGUF (`836.1 MB`).                              |
| `checkpoints/dizel-1.6-preview-m1-best.pt`            | v1.6 Preview pretrain checkpoint (`step 45,500`, `val_loss=3.1064`); expansion seed for 1.6 Flash. |
| `checkpoints/dizel-1.6-flash-init.pt`                 | Stage-1 function-preserving `1.68B` Qwen2-MoE expanded init (`alpha=0.0`, ready for continuation). |
| `checkpoints/Dizel-1.5-Distill.gguf`                  | Published v1.5 F16 GGUF for llama.cpp / Ollama (`qwen2` dense).                                    |
| `checkpoints/Dizel-1.5-SFT.gguf`                      | v1.5 F16 SFT GGUF.                                                                                 |
| `checkpoints/dizel15/dizel-v15-distill-best.pt`       | v1.5 distillation student in PyTorch format; unmerged LoRA adapters are folded at load time.       |

The loader accepts `.pt`, `.pth`, `.gguf`, `.safetensors`, `.bin`, and `.ckpt`. When a v1.5 `.pt` still contains unmerged LoRA adapters, `dizel_core.model_backend` folds them in memory with `model/lora_merge.py` before building the plain `DizelLM`. Standalone scripts that build the model themselves must do the same fold.

---

## Using Dizel

### Local inference

| Format         | Backend                                                   | Notes                                                                                                                    |
| -------------- | --------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `.pt` / `.pth` | Native PyTorch (`dizel_core.model_backend.NativeBackend`) | Loads v1.1, v1.2, v1.5, and v1.6 checkpoints by inspecting the state dict.                                               |
| `.safetensors` | Native PyTorch (`SafeTensorsBackend`)                     | Same model path, memory-mapped weights.                                                                                  |
| `.gguf`        | `llama-cpp-python` (`GGUFBackend`)                        | Supports v1.5 (`qwen2` dense + `<\|role\|>`), v1.6 Preview (`llama` MoE + ChatML), and v1.6 Flash (`qwen2moe` + ChatML). |

CPU works for all three. CUDA is selected with `--device cuda` in the TUI or the device control in Settings.

### Model switching and loader behavior

- Loading is **atomic**: the new backend is built off to the side and swapped in only when ready.
- Loading is **exclusive** with generation: the TUI refuses a load while a reply is streaming.
- A failed load **restores the previous model** and the previous header label.
- `unload_model()` releases the backend and clears the runtime.
- The TUI preloads the heavy native modules before Textual starts. A slow first load looks like a slow start, not a frozen interface.
- If a load emits no progress for 20 seconds, the watchdog dumps all thread stacks to `logs/tui_load_stacks.log`. Send that file with `logs/tui_load.log` when reporting a stall.

### Tiers and modes

The app exposes the v1.6 naming today, even while running v1.5:

- **Tiers:** `Flash` (the small, fast tier; what this build ships) and `Pro` (the larger tier; same prompts until that build exists). Tiers are shown only for Dizel checkpoints; Mila and other local models go straight to modes.
- **Modes:** `Fast` (answer-first, temp 0.55), `Planning` (plan, risks, then execute, temp 0.45), `Coding` (runnable code first, temp 0.25), `Thinking` (reason in a `think` block, temp 0.40), and `Deep Think` (long-form reasoning and structure, temp 0.50).

Modes change sampling, token budget, and the system prompt. They do not change the weights. Non-Dizel local checkpoints use their own generic/Mila profile family, never the Dizel prompt.

### Providers

The local model is one provider among many:

- **Local (Dizel)** — native `.pt` / `.safetensors` / GGUF.
- **Ollama** — discovers models from a local Ollama server.
- **Hosted APIs** — OpenAI, Anthropic, Google Gemini, Groq, Mistral AI, xAI, AI21 Labs, Azure OpenAI, Cohere, and Meta (Llama).
- **Custom Provider** — any OpenAI-compatible base URL and key.

API keys are encrypted locally before they are written to `.dizel/settings.json`. The desktop sidecar binds loopback only and requires `X-Dizel-Token` on every route except `/api/health`. Shell and Python execution routes are disabled over HTTP unless the sidecar is started with `DIZEL_ALLOW_SHELL=1`.

### Sessions, context, and usage

- Chats are JSON files in `data/history/`.
- Settings are in `.dizel/settings.json`.
- `ContextTrimmer` drops the oldest turns when the window fills, protects the system prompt and the most recent turns, and falls back to an extractive summary note.
- `UsageManager` tracks a 12-hour compute window and allows five compactions per window.
- The status bar shows generation state, context tokens, and the output budget. The composer footer shows the active model, provider, and tier.

### Voice (desktop only)

The desktop app records 16 kHz WAV, posts it to `/api/nova/transcribe`, and inserts the transcript into the composer. If no Whisper checkpoint is on disk, pressing the mic starts the ~145 MB download, streams to a `.part` file, and renames on completion. The TUI has no voice input.

### Keyboard

| Key                 | Action                             |
| ------------------- | ---------------------------------- |
| `Ctrl+C`            | Interrupt generation / quit        |
| `Esc`               | Interrupt, or close an overlay     |
| `Ctrl+K` / `Ctrl+F` | Command palette / all commands     |
| `Ctrl+T`            | Session drawer                     |
| `Ctrl+R`            | Context rail                       |
| `Ctrl+Y`            | Multi-line input                   |
| `Ctrl+A`            | Artifacts                          |
| `Ctrl+L`            | Clear the workspace                |
| `Tab`               | Cycle modes (TUI)                  |
| `Ctrl+Shift+Space`  | Summon the desktop window (global) |

The desktop app also supports `Ctrl+N` (new chat), `Ctrl+B` (sidebar), `Ctrl+,` (settings), and `Ctrl+K` (focus composer) inside the window.

### Web demo

- Landing page: [d4niel-dev.github.io/Dizel](https://d4niel-dev.github.io/Dizel/)
- Interface demo: [d4niel-dev.github.io/Dizel/demo.html](https://d4niel-dev.github.io/Dizel/demo.html)

The browser demo is a **scripted replica** of the desktop UI. It does not run the model. Local inference requires the Python app.

---

## Repository layout

```text
Dizel/
├── config.py                    # v1.2 and v1.5 configs, shared training defaults
├── configs/
│   ├── v16_flash.py             # v1.6 Flash architecture, tokenizer, SFT/KD/DPO, release identity
│   └── v16_pro.py               # v1.6 Pro architecture (8 experts, top-4), pretrain/post-training defaults
│
├── model/
│   ├── architecture.py          # DizelLM: RMSNorm + GQA + SwiGLU + RoPE
│   ├── moe.py                   # dropless top-k MoE block and router
│   ├── rope.py                  # rotary position embeddings
│   ├── registry.py              # model family registry
│   ├── naming.py                # checkpoint filename -> display name
│   └── lora_merge.py            # fold v1.5 LoRA adapters (used by the loader)
│
├── training/
│   ├── pretrain.py              # v1.5 dense pretraining
│   ├── sft.py                   # v1.5 SFT
│   ├── distill.py               # v1.5 LoRA distillation
│   ├── dpo.py                   # v1.5 experimental DPO
│   ├── pretrain_v16.py          # v1.6 MoE pretraining (--config flash|pro; BPB, RNG, dataset position, Drive sync)
│   ├── sft_v16.py               # v1.6 ChatML SFT
│   ├── distill_v16.py           # v1.6 token-level KD
│   ├── dpo_v16.py               # v1.6 experimental DPO
│   ├── grpo_v16.py              # v1.6 verifiable GRPO (rule-based reward)
│   ├── posttrain_common_v16.py  # resumable batch stream, optimizer, AMP
│   ├── posttrain_checkpoint_v16.py
│   ├── posttrain_data_v16.py    # ChatML formatting and datasets
│   ├── tokenizer_qwen.py        # Qwen2.5 tokenizer wrapper
│   ├── dataset.py               # pretrain/SFT datasets
│   ├── pretokenized.py          # packed uint32 shard loader
│   ├── shard_utils.py           # corpus sharding
│   ├── cache_utils.py           # per-shard token cache
│   └── data_mixing.py           # dataset mixing
│
├── pipelines/
│   ├── download_v15_data.py     # v1.5 source download
│   ├── clean_v15_data.py        # v1.5 cleaning
│   ├── format_v15_data.py       # v1.5 pretrain/SFT/distill formatting
│   ├── generate_math_v15.py     # synthetic math
│   ├── generate_safety_v15.py   # safety examples
│   ├── prepare_v16_data.py      # 18B Phase A corpus (54/16/16/14): holdout, tokenize, mix, verify, upload
│   └── prepare_v16_posttrain.py # SFT/KD/DPO mixes by token budget
│
├── dizel_core/                  # shared engine for both clients
│   ├── version.py               # canonical app version (v2.0.5)
│   ├── chat_manager.py          # atomic load/swap, generation guard, unload
│   ├── model_backend.py         # native (.pt), safetensors, GGUF (qwen2 / llama MoE / qwen2moe)
│   ├── config_manager.py        # settings + encrypted API keys
│   ├── history_manager.py       # JSON chat sessions
│   ├── context_trimmer.py       # window trimming + extractive summary
│   ├── token_budget.py          # adaptive output budget
│   ├── usage_manager.py         # 12-hour compute window
│   ├── core_integration.py
│   └── tutorial_manager.py
│
├── api/
│   ├── main.py                  # FastAPI sidecar (v2.0.5)
│   ├── security.py              # loopback token auth, origin allowlist
│   ├── routes/                  # agent, chat, config, health, memory, models, nova, profile, providers, scorecards, session
│   └── services/                # agent, chat, config, memory, scorecard, session wrappers
│
├── inference/
│   ├── tui/                     # Textual terminal client
│   │   ├── main.py              # python -m inference.tui.main
│   │   ├── app.py               # runtime, bindings, loader lifecycle
│   │   ├── constants.py         # Flash/Pro, modes, provider fallbacks
│   │   ├── runtime_actions.py
│   │   ├── state.py / theme.py
│   │   ├── bridge/              # streaming, sessions, tools
│   │   ├── commands/            # slash command registry + builtins
│   │   ├── panels/              # top bar, composer, session/context/artifact panels
│   │   ├── rendering/           # message, tool, status, empty state
│   │   └── cmd_ui.tcss
│   │
│   └── gui/                     # Electron + React + TypeScript desktop app
│       ├── electron/            # main process, preload, sidecar supervisor
│       ├── src/                 # React renderer, Chat + Agent workspaces, store, services
│       ├── public/              # icons and static assets
│       └── package.json         # v2.0.5; npm run dev / build / dist
│
├── tokenizer/
│   ├── dizel_v15.model          # 100K SentencePiece BPE, byte fallback
│   ├── dizel_v15.vocab
│   ├── qwen2.5/                 # local Qwen2.5 tokenizer files
│   ├── train_tokenizer.py       # legacy 32K tokenizer trainer
│   └── train_mila_tokenizer.py
│
├── scripts/
│   ├── convert_to_gguf.py       # adaptive .pt -> GGUF (qwen2 dense, llama MoE, qwen2moe) + live llama.cpp verify
│   ├── test_convert_gguf.py     # GGUF round-trip & live llama.cpp regression tests
│   ├── expand_v16_checkpoint.py # 435M -> 1.68B Qwen2-MoE upcycling + 4-branch A/B/C/D migration benchmark
│   ├── test_expand_v16.py       # upcycling, Stage-1 identity, gradient flow & Stage-2 alpha tests
│   ├── sync_upload_v16.py       # sync training code + LF SHA-256 manifest to upload/v1.6/code/
│   ├── convert_to_safetensors.py
│   ├── eval_holdout_bpb.py      # fixed byte-level holdout BPB
│   ├── run_scorecard.py         # pinned core-v4 & mode scorecard runner
│   ├── smoke_test_v16.py        # architecture/router/checkpoint smoke tests
│   ├── score_dpo_pairs_v16.py   # Skywork RM scoring + filtered DPO train/val split
│   ├── test_reward_filter_v16.py
│   ├── test_model_lifecycle.py  # load/swap/failure/unload regression tests
│   ├── test_inference_backend.py
│   ├── push_to_hub.py           # Hugging Face release helper
│   ├── publish_ollama_readme.py
│   └── snap_tui.py              # headless TUI screenshots
│
├── data/
│   ├── english.md               # small seed corpus
│   └── v16/                     # packed corpus: train/, val/, holdout/, posttrain/
│
├── checkpoints/                 # local weights (gitignored)
├── docs/                        # landing page + browser demo
├── evaluation/                  # benchmark runner, scorer, reports
├── utils/                       # verify.py, data_cleaner.py, test_model.py
├── core/                        # optional tools, memory, generation modes
├── sft_data/                    # legacy v1.2 SFT sample
├── dizel.cmd                    # Windows launcher (TUI or desktop)
├── requirements.txt
└── README.md
```

`sft_data/` is a legacy v1.2 sample. `core/` still provides the optional tool, memory, and generation-mode modules that `dizel_core/` imports lazily; it is not the model engine.

---

## Training

There are two paths. They share the data tooling, display helpers, and checkpoint discipline, but they are not interchangeable.

### v1.5 dense control

v1.5 is the released model and the comparison baseline. Its config lives in `V15_CONFIG` in `config.py`.

| Setting       | Value                                    |
| ------------- | ---------------------------------------- |
| Parameters    | 454,779,904 unique (~454.78M)            |
| Layers        | 28                                       |
| Hidden size   | 1,024                                    |
| Attention     | 16 heads, 8 KV heads (GQA), head dim 64  |
| Feed-forward  | SwiGLU, 3,072                            |
| Normalization | RMSNorm, eps 1e-6                        |
| Position      | RoPE, theta 10,000                       |
| Context       | 2,048                                    |
| Vocabulary    | 100,000 SentencePiece BPE, byte fallback |
| Embeddings    | Tied input/output                        |
| Dropout       | 0.0                                      |

The published `.pt` is the distillation student. Distillation saves LoRA unmerged, so the app's loader folds those adapters in memory before building the plain `DizelLM`. Any script that builds `DizelLM` directly must call `model/lora_merge.py` first.

Typical v1.5 commands:

```bash
# Data
python pipelines/download_v15_data.py --source pretrain
python pipelines/clean_v15_data.py --input data/raw --output data/cleaned --all
python pipelines/format_v15_data.py --mode pretrain

# Pretrain
python training/pretrain.py \
  --data_path data/formatted/v15_pretrain.txt \
  --max_steps 15000 \
  --lr 2e-4 --min_lr 2e-5 --warmup_steps 500 \
  --batch_size 2 --grad_accum 16 \
  --gradient_checkpointing

# SFT
python training/sft.py \
  --base_checkpoint checkpoints/dizel-v15-pretrain-best.pt \
  --sft_data data/formatted/v15_sft.jsonl \
  --max_steps 10000 \
  --lr 1e-4 --min_lr 1e-5 \
  --batch_size 2 --grad_accum 16 \
  --gradient_checkpointing

# Distillation (needs HF_TOKEN for the Qwen teacher)
python training/distill.py \
  --base_checkpoint checkpoints/dizel-v15-sft-best.pt \
  --data_path data/formatted/v15_distill.jsonl \
  --max_steps 5000 \
  --kl_weight 0.5 --temperature 2.0
```

v1.5 runs save `{run_name}-best.pt`, `{run_name}-final.pt`, and periodic `{run_name}-step{N}.pt`. v1.6 saves `-best`, `-last`, and `-final`, with one rotated `-milestone-step{N}.pt` during pretraining. Resume with `--resume <path>`.

### v1.6 Flash Preview training

v1.6 is the MoE path. The single source of truth is `configs/v16_flash.py` (`DIZEL_16_FLASH_CONFIG`).

| Setting                   | Value                                                    |
| ------------------------- | -------------------------------------------------------- |
| Total parameters          | 435,284,736 (~435.3M)                                    |
| Active parameters / token | 293,726,976 (~293.7M)                                    |
| Layers                    | 20                                                       |
| Hidden size               | 768                                                      |
| Attention                 | 12 heads, 6 KV heads (GQA), head dim 64                  |
| Experts                   | 4 per layer, top-2, dropless                             |
| Expert hidden             | 1,536                                                    |
| Router                    | float32 logits, aux 0.01, z-loss 0.001                   |
| Normalization             | RMSNorm, eps 1e-6                                        |
| Position                  | RoPE, theta 10,000                                       |
| Context                   | 2,048                                                    |
| Vocabulary                | Qwen2.5, 151,936 embedding rows; tokenizer emits 151,665 |
| Chat format               | ChatML                                                   |
| Embeddings                | Tied input/output                                        |
| Dropout                   | 0.0                                                      |

#### 1. Build the Phase A corpus (`18B` benchmark-tuned mix)

```bash
# Reuses cached 3B tokens in data/v16/source_tokens/ and streams +15B new tokens
# Mix: 54% General (70% fineweb-edu 100BT + 30% cosmopedia), 16% Code, 16% Math, 14% Reasoning
python pipelines/prepare_v16_data.py --stage tokenize --target-tokens 18B
python pipelines/prepare_v16_data.py --stage mix --target-tokens 18B --force
python pipelines/prepare_v16_data.py --stage verify --target-tokens 18B
```

This preserves the fixed 500-document Wikipedia holdout, streams/filters/deduplicates and tokenizes each source with the Qwen2.5 tokenizer, packs `train/` and `val/` uint32 shards, verifies checksums, and can upload them to Drive with `--drive-dir` or `--rclone-remote`.

#### 2. Staged expansion & pretraining (435M Preview → 1.68B Flash `qwen2moe`)

```bash
# Stage 1: Function-preserving expansion (adds zero-init gated shared expert, alpha=0.0)
python scripts/expand_v16_checkpoint.py \
  --source checkpoints/dizel-1.6-preview-m1-best.pt \
  --output checkpoints/dizel-1.6-flash-init.pt \
  --qwen2moe --verify 4

# Optional: Run the 4-branch (A/B/C/D) migration diagnostic before resuming GPU training
python scripts/expand_v16_checkpoint.py \
  --source checkpoints/dizel-1.6-preview-m1-best.pt \
  --qwen2moe --eval-branches 4 --data data/v16/val

# Stages 2 & 3: Resume Phase A with smooth cosine alpha: 0 -> 1 ramp + shared-expert adaptation
python training/pretrain_v16.py \
  --config flash-qwen2moe \
  --resume checkpoints/dizel-1.6-flash-init.pt \
  --tokenized_data_dir data/v16 \
  --batch_size 16 --grad_accum 2
```

Each optimizer step processes 65,536 tokens (`16 × 2 × 2,048` on A100 40 GB, or `2 × 16 × 2,048` on T4). `flash-qwen2moe` holds `alpha=0.0` for 500 warmup steps, cosine-ramps `alpha: 0 → 1` over 4,000 steps (~262M tokens), and logs `routing_alpha`, `topk_mass`, `shared_gate_mean`, `shared_out_ratio`, and `shared_grad_norm` alongside router entropy and per-expert shares.

**Split the step for the GPU you have.** The 65,536-token budget is fixed by the LR schedule, but the `batch_size × grad_accum` split is not: it decides how many micro-batches — and how many Python kernel launches and device syncs — one optimizer step costs. On an A100 40 GB use `--batch_size 16 --grad_accum 2` (or `8 × 4` if you want more headroom). `--batch_size 1 --grad_accum 32` is the 16 GB fallback; it issues 8–16× more micro-steps per update and leaves a large GPU waiting on the CPU between them. Every split consumes the same 32 windows per step, so the token stream and LR schedule are unchanged.

**The LM head is the memory wall.** The Qwen vocabulary is 151,936 tokens, so logits for one micro-batch cost `B × 2,048 × 151,936 × 2 bytes`: ~1.2 GB at batch 1, ~10 GB at batch 8. Cross-entropy then allocates a gradient of the same size and a `log_softmax` copy, which is why `--batch_size 16` runs out of memory on a 40 GB card even though the model itself only uses ~9 GB. The trainer therefore computes the head and cross-entropy in token chunks (`--loss_chunk_tokens`, default 4,096), recomputing each chunk's head output during backward instead of keeping the whole batch of logits. Peak head memory is one chunk, and the loss is numerically identical to the unchunked path (verified to ~5e-7 on loss and gradients). Set `--loss_chunk_tokens 0` to restore the single-shot head; raise it to 8,192 to trade memory for fewer recomputes. Chunking does not change the reported loss contract, so resume is unaffected.

**A100 / FlashAttention.** v1.6 defaults to `--amp_dtype bfloat16` and `--attn_implementation flash`. On an Ampere+ GPU whose PyTorch wheel includes the flash kernels, attention runs through FlashAttention-2, and grouped K/V heads are passed directly via SDPA `enable_gqa` instead of being materialised. The startup line probes the kernel and reports the result, for example `Attn : flash (SDPA; flash available (bf16, fp16) on sm80; native-GQA)`. The probe runs one real flash call rather than trusting `torch.backends.cuda.is_flash_attention_available()`, which describes how the wheel was built and is wrong in both directions. On a T4, or on a PyTorch build without the flash kernels, the model logs a one-time warning naming the reason and falls back to the default SDPA kernel. Pass `--attn_implementation auto` to avoid the forced-flash warning, or `--attn_implementation math` for the reference kernel.

Resume:

```bash
python training/pretrain_v16.py \
  --tokenized_data_dir data/v16 \
  --resume checkpoints/dizel-1.6-preview-m1-best.pt \
  --batch_size 16 --grad_accum 2
```

The explicit path must exist. If it does not, the trainer raises `FileNotFoundError` instead of silently starting a fresh run. Resume restores the model, optimizer, scaler, RNG state, dataset position, and scheduler phase. The batch split is not part of the checkpoint's architecture metadata, so changing it on resume keeps the same token position and schedule.

#### 3. Build the post-training mixes

```bash
python pipelines/prepare_v16_posttrain.py --stage all
```

The SFT mix is selected by assistant/loss tokens, not sample count:

| Family           | Share |
| ---------------- | -----:|
| Detailed answers | 25%   |
| Concise answers  | 20%   |
| Conversation     | 15%   |
| Code             | 15%   |
| Math             | 10%   |
| Reasoning        | 5%    |
| Safety           | 7%    |
| Identity         | 3%    |

Current artifacts:

| File                               | Size                              |
| ---------------------------------- | --------------------------------- |
| `data/v16/posttrain/sft.jsonl`     | 84,701 records / 9,880,701 tokens |
| `data/v16/posttrain/distill.jsonl` | 42,873 records / 5,000,041 tokens |
| `data/v16/posttrain/dpo.jsonl`     | 9,975 pairs                       |

#### 4. SFT

```bash
python training/sft_v16.py \
  --base_checkpoint checkpoints/dizel-1.6-preview-m1-final.pt \
  --data data/v16/posttrain/sft.jsonl \
  --batch_size 16 --grad_accum 1 --loss_chunk_tokens 4096
```

ChatML, assistant-only loss, max length ceiling 2,048, batch 16 × 1, lr 1.5e-5, cosine decay to 1.5e-6, 200 warmup steps. The mix was built with a 1,024-token cap (longest record is 1,021 tokens), so collation pads each micro-batch only to its longest sequence, not to `max_length`; `max_length` is a ceiling, not a fixed cost. 6,000 steps × 16 records is 96k records — about 1.19 epochs over the 80,458-record training split.

**A100 utilization.** The 151k-vocabulary head is the reason SFT used to run at batch 1: full logits for 16 × 2,048 tokens are ~20 GB in fp32, and backward needs a gradient of the same size. `--loss_chunk_tokens` runs the head and cross-entropy in token chunks and recomputes each chunk in backward, the same path the pretrainer used to reach ~27k tok/s. Gradient checkpointing stays on. `--batch_size 32 --grad_accum 1` is the next step up if the first run stays under ~30 GB, and `--loss_chunk_tokens 0` restores the single-shot head for comparison. `tok/s` is computed from real (unpadded) tokens in the window, so it reflects the data's ~235-token average rather than the 2,048 ceiling; compare it across runs, not against the pretrainer's packed-sequence number.

Post-training builds its model from the **checkpoint's own `model_cfg`**, not from `configs/v16_flash.py`. One bundle therefore post-trains the 435M Preview and any later expanded checkpoint without a config swap; a genuinely mismatched checkpoint is still rejected by the loader. `configs/v16_flash.py` describes the 1.55B (base) / 1.68B (`flash-qwen2moe`) expansion target and is used by pretraining and `scripts/expand_v16_checkpoint.py`.

#### 5. Token-level KD

```bash
python training/distill_v16.py \
  --base_checkpoint checkpoints/dizel-1.6-preview-m1-sft/dizel-1.6-preview-m1-sft-final.pt \
  --data data/v16/posttrain/distill.jsonl \
  --batch_size 2 --grad_accum 8
```

The teacher is `Qwen/Qwen2.5-7B-Instruct`, KL weight 0.5, temperature 2.0, max length 2,048, batch 2 × 8, lr 1e-5, 8-bit AdamW. The default 5,000 steps × 16 records is ~80k records, just under two epochs over the 40,730-record training split. The 7B teacher (bf16, ~14 GB) plus the 435M student fits a 40 GB A100; `--batch_size 4` fits only with the 8-bit optimizer and little headroom, so 2 is the safe default. KD keeps full student logits for the KL term (no chunked head), which is why its micro-batch is smaller than SFT's. The teacher's padded logits are sliced to the student's 151,936 rows, so teacher and student align directly. Unlike v1.5, no LoRA is used and the student stays a plain, checkpoint-compatible model.

#### 6. Optional DPO

```bash
python training/dpo_v16.py \
  --base_checkpoint checkpoints/dizel-1.6-preview-m1-distill/dizel-1.6-preview-m1-distill-final.pt \
  --data data/v16/posttrain/dpo.jsonl \
  --batch_size 2 --grad_accum 8
```

DPO is experimental. Beta 0.5 (untuned), label smoothing 0.05, max length 2,048, max prompt 1,024, batch 2 × 8, lr 5e-6, 1,500 steps. DPO needs full fp32 logits for the policy and the frozen reference (four sequences per micro-batch at `batch_size 2` is ~20 GB with the optimizer), so it cannot take SFT-sized micro-batches. The reference checkpoint defaults to the base checkpoint, so this run freezes the KD result. `-best.pt` is selected by validation **preference accuracy** (does the policy rank chosen above rejected), while `beat_reference` reports how often it improves on the frozen reference margin. On the unfiltered validation split those two differ, and both are printed rather than collapsed into one "accuracy" number. Router aux/z losses stay in the DPO objective, and every checkpoint records its data, validation-data, and reference SHA-256; a resume that changes any of them is rejected.

**Reward model.** DPO's loss uses only the policy and frozen-reference log-probabilities; it does not load an external reward model. The v1.6 DPO phase uses [`Skywork/Skywork-Reward-V2-Qwen3-1.7B`](https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-1.7B) offline to check the preference direction, filter noisy training pairs, and keep an unfiltered held-out set. The model is Apache-2.0, Qwen3-1.7B based, and exposes a scalar Bradley-Terry reward (`num_labels=1`).

```bash
python scripts/score_dpo_pairs_v16.py \
  --input data/v16/posttrain/dpo.jsonl \
  --scored_output data/v16/posttrain/dpo_rm_scored.jsonl \
  --output data/v16/posttrain/dpo_rm_filtered.jsonl \
  --val_output data/v16/posttrain/dpo_rm_val.jsonl \
  --report data/v16/posttrain/dpo_rm_report.json \
  --batch_size 2 --max_length 1536 --min_margin 0.0
```

Then train on the filtered split and validate on the unfiltered one:

```bash
python training/dpo_v16.py \
  --base_checkpoint checkpoints/dizel-1.6-preview-m1-distill/dizel-1.6-preview-m1-distill-final.pt \
  --data data/v16/posttrain/dpo_rm_filtered.jsonl \
  --val_data data/v16/posttrain/dpo_rm_val.jsonl \
  --max_steps 1000
```

The report records RM agreement, margin percentiles, per-source drops, and SHA-256 hashes. On the current v1.6 set, the 1.7B RM agrees with the labelled preference on 90.3% of 9,975 pairs; the default filter keeps 8,586 of 9,477 training pairs and reserves 498 unfiltered validation pairs. Margins are relative, not calibrated probabilities; `--min_margin 0.0` keeps pairs the RM ranks correctly, and a negative threshold keeps near-ties. On a T4 use `--dtype float16`; Ampere or newer defaults to bf16. The scorer strips Dizel's system prompt because the Skywork card says not to include system prompts. It requires `transformers>=4.51` for Qwen3. `--resume` continues a partial score file after verifying the input hash and settings.

Do not describe DPO as "trained with the Skywork reward model": the RM is an offline data-quality and evaluation tool, not part of the DPO objective.

#### 7. GRPO (M3)

GRPO trains on verifiable math/reasoning prompts and needs `data/v16/posttrain/grpo.jsonl`, which the current post-training build does not include yet. Generating it re-runs the mix pass from the filtered sources:

```bash
python pipelines/prepare_v16_posttrain.py --stage all
python scripts/validate_v16_posttrain.py
```

Validate before training: the manifest hashes cover the SFT/KD/DPO mixtures that are already built. Then:

```bash
python training/grpo_v16.py \
  --base_checkpoint checkpoints/dizel-1.6-preview-m1-dpo/dizel-1.6-preview-m1-dpo-best.pt \
  --data data/v16/posttrain/grpo.jsonl \
  --batch_size 2 --grad_accum 2
```

Defaults: group size 4, clip 0.2, KL 0.02 against the frozen reference, rollout temperature 0.8, up to 768 new tokens, lr 2e-6, 1,000 steps. Two prompts × four rollouts per micro-batch and two accumulation steps keep the 16-rollout step budget while halving the number of generation launches. The reward is rule-based (`\boxed{}` / exact match); no reward model is loaded.

#### Running M1–M3 on a 16 GB T4

A T4 has no native bf16 or flash kernel. `make_amp_context` already downgrades to fp16 with a `GradScaler`, and attention falls back to SDPA, so no flag is needed. The 435M model's fp32 AdamW state is ~7 GB, which leaves room for small micro-batches but not for the 7B teacher or the 1.7B reward model. `distill_v16.py` estimates the teacher's footprint from its config before loading and refuses a run that cannot fit, so the 7B teacher on a T4 fails in seconds with the recipe below instead of being killed by the host during the download.

Keep the **records per optimizer step** identical to the A100 recipes so the step counts and optimizer trajectory still match; only the micro-batch shape changes:

| phase | T4 overrides                                                                                               |
| ----- | ---------------------------------------------------------------------------------------------------------- |
| SFT   | `--batch_size 2 --grad_accum 8 --loss_chunk_tokens 2048`                                                   |
| KD    | `--batch_size 1 --grad_accum 16 --teacher_model Qwen/Qwen2.5-0.5B-Instruct --optim adamw --max_steps 2550` |
| DPO   | `--batch_size 1 --grad_accum 16 --max_length 1536 --max_prompt_length 768 --max_steps 1000`                |
| GRPO  | `--batch_size 1 --grad_accum 4 --max_length 1024 --max_prompt_length 512 --max_new_tokens 384`             |

Add `--eval_interval 500 --eval_iters 100 --save_interval 1000` on T4; the A100 defaults (500 eval batches every 250 steps) spend more time evaluating than training on a T4. The 0.5B teacher costs quality versus the 7B one but is the only teacher that fits alongside the student; 2,550 KD steps is one epoch. `batch_size`, `grad_accum`, and `max_length` are part of the resume signature, so keep the same flags when you resume a T4 run — and note that a run started on T4 cannot be resumed on A100 (or vice versa) without a signature mismatch.

### Resume rules

All four v1.6 post-training scripts and the pretrainer follow the same contract:

- `--resume <path>` restores model weights, optimizer state, AMP scaler, RNG state, and the resumable batch position.
- A missing explicit `--resume` path raises `FileNotFoundError`. The trainer never treats a typo as "start over".
- A fresh run requires `--base_checkpoint` (or, for pretraining, a data source).
- Checkpoints carry architecture, tokenizer, and config hashes. A mismatch is rejected instead of loaded with `strict=False` and silently corrupted.

### Colab and Drive rules

- Run training from `/content`, **not** from the mounted Drive folder. Drive I/O is too slow and too flaky for tokenized shard reads.
- Upload only the packed corpus and training-only code to the runtime.
- Keep exactly **one active training runtime** writing to a shared checkpoint folder. Two writers will overwrite each other's `last`/`best` state.
- Save locally first, then sync to Drive. `--drive_checkpoint_dir` copies on a background thread: `checkpoint saved ->` means the local file is complete, `drive sync ->` means the Drive copy is complete. Training never waits for Drive, a failed copy is reported without stopping the run, and any copy still queued when training ends is finished before the process exits.
- An upload that is cut off leaves `<name>.pt.tmp` beside the previous good checkpoint; the `.pt` is only replaced after the whole file has landed.
- `<checkpoint>.json` is convenience metadata: `--resume` reads the `.pt` and never the sidecar. `python scripts/rebuild_sidecar.py <checkpoint>.pt` regenerates it from the weights.
- Use `.env` `HF_TOKEN`; never print it, log it, or commit it.

### Release policy

- v1.6 lives on the main tree behind `configs/v16_flash.py` and `training/*_v16.py`. There is no separate `v1.6/` fork.
- Preview ships first. The stable Flash name is a separate, gated decision.
- Publish only smoke-tested artifacts. A checkpoint that has not passed save/reload/resume on a fresh runtime is not a release.
- The v1.5 F16 `latest` stays published. Q4_K_M and Q8_0 remain rejected.

### Evaluation

```bash
# v1.6 on the fixed holdout
python scripts/eval_holdout_bpb.py \
  --checkpoint checkpoints/dizel-1.6-preview-m1-best.pt \
  --holdout data/v16/holdout/wikipedia.jsonl.gz \
  --tokenizer tokenizer/qwen2.5/tokenizer.json \
  --json-out runs/v16_holdout_bpb.json

# v1.5 control on the same holdout
python scripts/eval_holdout_bpb.py \
  --checkpoint checkpoints/dizel15/dizel-v15-distill-best.pt \
  --holdout data/v16/holdout/wikipedia.jsonl.gz \
  --json-out runs/v15_holdout_bpb.json
```

BPB is computed on raw UTF-8 bytes, so it is comparable across the 100K SentencePiece and 151,936-row Qwen vocabularies. Raw token cross-entropy is **not** comparable across tokenizers.

Run the architecture and router smoke tests before a long run:

```bash
python scripts/smoke_test_v16.py
python scripts/test_model_lifecycle.py
python scripts/test_inference_backend.py
```

Before calling a v1.6 MoE checkpoint finished, run the router-health gate on its validation split:

```bash
python scripts/check_router_health.py \
  --checkpoint checkpoints/dizel-1.6-preview-m1-sft/dizel-1.6-preview-m1-sft-final.pt \
  --val_data data/v16/posttrain/sft_val.jsonl \
  --tokenizer_model tokenizer/qwen2.5 --local_files_only
```

It counts top-1 routing on real tokens only (never padded slots) and exits non-zero if any layer/expert falls below 5%. During training the same numbers are appended to `{run_name}-router.csv` every `--router_log_interval` steps.

The 161-case core suite is the one the app itself displays as a scorecard:

```bash
python scripts/run_scorecard.py checkpoints/Dizel-1.5-Distill.gguf --device cuda
```

The same runner scores the mode suites the Evaluation tab offers. Each mode
runs only the cases tagged for it (`metadata.mode`) under that mode's own
profile — its system clause, sampling and reply budget — so a "planning" card
measures planning rather than the neutral prompt:

```bash
python scripts/run_scorecard.py checkpoints/Dizel-1.5-Distill.gguf --mode planning
```

Its cases live in `evaluation/benchmarks/`: 83 curated cases plus 78 pinned test
rows from public datasets (MMLU, ARC-Easy, GSM8K, HumanEval and bAbI story recall,
with the exact dataset/config/split/row recorded in each case's `metadata.source`).
Multiple-choice cases are scored on the announced letter (`"B. 4"`, not a bare
substring) and GSM8K cases on the final number. Results are stored under
`data/scorecards/` keyed by a fingerprint of the checkpoint file. Every case runs
under a pinned protocol (`suite_version` 4): a neutral system turn, temperature
0.2 with no top-k/top-p/repetition shaping, a 256-token ceiling, and no chat
history. The CLI and the in-app job use the same values, so two cards from the
same suite version can be compared; cards from earlier versions cannot. Each
stored case keeps the model's actual output for inspection. The suite is
deliberately small — [RFC-0008](plans/RFC/RFC-0008-evaluation-and-release-gates.md)
forbids using it as a release gate. Use the BPB holdout above for that.

---

## Architecture

Dizel is a decoder-only causal Transformer. Both generations use pre-RMSNorm, RoPE, GQA, SwiGLU, tied embeddings, and PyTorch 2.x scaled dot-product attention. v1.6 replaces the dense FFN with a sparse MoE block.

### Attention (GQA + RoPE)

```text
x (B, T, d_model)
   │
   ├─ RMSNorm
   │
   ├─ Q = Linear(d_model → n_heads × head_dim)
   ├─ K = Linear(d_model → n_kv_heads × head_dim)
   ├─ V = Linear(d_model → n_kv_heads × head_dim)
   │
   ├─ RoPE(Q, K)
   │
   ├─ SDPA(causal, GQA)
   │
   └─ Linear(d_model → d_model) → + residual
```

v1.5 uses 16 query heads and 8 KV heads at `d_model=1024`. v1.6 uses 12 query heads and 6 KV heads at `d_model=768`. GQA cuts the KV cache while keeping the query capacity.

### Dense block (v1.5)

```text
x → RMSNorm → GQA attention → + → RMSNorm → SwiGLU(1024 → 3072 → 1024) → +
```

### MoE block (v1.6)

```text
x → RMSNorm → router logits (d_model × 4, float32)
                    │
                    ├─ top-2 experts
                    │     expert_i: SwiGLU(768 → 1536 → 768)
                    │
                    └─ weighted sum → + residual
```

The router is **dropless**: every token is processed by its top two experts; no token is dropped for capacity. The auxiliary loss (0.01) and router z-loss (0.001) encourage balanced expert use. The router logits stay in float32 for stability.

All four experts are stored in memory even though only two fire per token. That is the trade: **435.3M total parameters of capacity, 293.7M active parameters of compute per token.**

### Why these choices

**SwiGLU.** The gated MLP from Llama-family models gives better quality per parameter than a plain ReLU/GELU FFN. v1.6 applies it per expert.

**Pre-RMSNorm.** RMSNorm before each sub-layer is stable with AdamW and avoids the warm-up sensitivity of post-LayerNorm. It also removes the mean-centering cost of LayerNorm.

**RoPE.** Rotary position embeddings encode relative position and keep the parameter count flat. Both models use theta 10,000 and a 2,048-token window.

**GQA.** Grouped-query attention shares K/V heads across query groups. It reduces KV-cache size and memory bandwidth without collapsing to single-head MQA.

**Tied embeddings.** The input embedding and LM head share weights. For v1.5 that removes ~102M duplicate parameters; for v1.6 it removes ~117M. The GGUF writer may serialize the tied tensor twice, which is why some tools display a larger parameter count than the unique total.

**MoE.** A dense 435M model would cost 435M parameters of compute per token. The top-2 router spends 294M and keeps the rest as stored capacity. At this scale the expected win is modest; measuring it is what the v1.6 gates are for.

**No vision.** There is no image encoder, no image tokens, and no multimodal projection. Adding one would be a new model, not a v1.6 checkpoint.

### Parameter accounting

| Model                        | Total    | Active / token | Embedding             | Layers | d_model | Q / KV heads | FFN / Experts                                      |
| ---------------------------- | --------:| --------------:| ---------------------:| ------:| -------:| ------------:| -------------------------------------------------- |
| Dizel 1.5                    | 454.78M  | 454.78M        | 100,000 × 1,024, tied | 28     | 1,024   | 16 / 8       | Dense SwiGLU 3,072                                 |
| Dizel 1.6 Preview (M1)       | 435.3M   | 293.7M         | 151,936 × 768, tied   | 20     | 768     | 12 / 6       | 4 experts × 1,536, top-2 (no shared expert)        |
| Dizel 1.6 Flash (`qwen2moe`) | 1,684.7M | 892.0M         | 151,936 × 1,024, tied | 24     | 1,024   | 16 / 8       | 10 experts × 1,792, top-4 + 1 gated shared (1,792) |

The v1.6 counts include every routed expert (plus the gated shared expert on Flash). The active count includes embeddings, attention, norms, router, the active top-k experts, and the always-on shared expert where configured.

---

## Overfitting on small data

Small corpora are the main failure mode when training a language model from scratch. The v1.5 and v1.6 training runs use dropout 0.0 because the data volume is large enough; the regularizers below do the work instead.

| Technique                           | Where                             | Effect                                                               |
| ----------------------------------- | --------------------------------- | -------------------------------------------------------------------- |
| **Weight decay 0.1**                | AdamW                             | Keeps weights small; applied to matrices, not norms or biases.       |
| **Window reshuffling**              | DataLoader, every 500 steps       | Breaks repeated mini-batch order.                                    |
| **Overlapping windows**             | `PretrainDataset`, stride = ctx/2 | Gets more training signal from the same text.                        |
| **Gradient clipping 1.0**           | Optimizer                         | Prevents loss spikes from destabilizing the run.                     |
| **Cosine LR + warmup**              | Scheduler                         | Smooth decay; 500–1,000 warmup steps for the long runs.              |
| **Gradient accumulation**           | Training loop                     | Effective batch of 65,536 tokens per step on one T4.                 |
| **Fixed holdout + best checkpoint** | Evaluation                        | Model selection on a stable 500-document set, not the training loss. |
| **Router aux + z-loss**             | v1.6 MoE                          | Prevents expert collapse and router overconfidence.                  |

For tiny experimental configs, raising dropout to 0.1–0.2 is reasonable. Do not change it in a published-run config and compare the result as if only one variable moved.

If validation loss plateaus early:

1. Add more clean data. This is the only real fix.
2. Check the tokenizer and the holdout before changing the model.
3. Scale the model down before scaling the batch up.

---

## VRAM guide

The numbers below are practical starting points, not guarantees. Activation memory dominates training; KV cache and context length dominate inference.

| Model                        | Params                       | Artifact                                      | Inference                  | Training                                                  |
| ---------------------------- | ----------------------------:| --------------------------------------------- | -------------------------- | --------------------------------------------------------- |
| Dizel v1.2                   | ~205M                        | `.pt`                                         | ~1 GB                      | ~4–6 GB                                                   |
| Dizel 1.5                    | 454.78M                      | F16 GGUF ~1.1 GB; `.pt` ~2.0 GB               | ~1.5–2.5 GB incl. KV cache | 16 GB T4 with batch 2 × 2,048 + gradient checkpointing    |
| Dizel 1.6 Preview (M1)       | 435.3M total / 293.7M active | F16 GGUF `836.1 MB`; `.pt` ~4.9 GB (w/ optim) | ~1.2–2.0 GB incl. KV cache | 16 GB T4 / 40 GB A100 with gradient checkpointing         |
| Dizel 1.6 Flash (`qwen2moe`) | 1.68B total / 892.0M active  | F16 GGUF `~3.52 GB` (test export)             | ~4–5 GB incl. KV cache     | 40–80 GB A100 with bf16 + chunked LM head + checkpointing |

The ~4.9 GB v1.6 `.pt` file is a **training snapshot** with optimizer state, not the inference footprint.

If you hit CUDA OOM:

1. Reduce `batch_size` first.
2. Reduce `context_length` or `max_length`.
3. Enable gradient checkpointing.
4. For inference, use the GGUF F16 build and lower the context.
5. Close other GPU consumers before changing the model.

---

## Extending Dizel

### Change the architecture

Edit `config.py` for v1.2/v1.5 or `configs/v16_flash.py` for v1.6. `d_model` must be divisible by `n_heads`; `n_heads` must be divisible by `n_kv_heads`.

### Add training data

- v1.5: add cleaned text to `data/formatted/v15_pretrain.txt`, or add JSONL records for SFT/distill.
- v1.6: add sources to `pipelines/prepare_v16_data.py` and rebuild the packed corpus. Do not hand-edit `data/v16/train/` shards.
- Post-training: add records to the source datasets and rerun `pipelines/prepare_v16_posttrain.py`.

### Add a provider

Add the provider to `api/routes/providers.py` and `dizel_core`'s provider registry, then wire the key form in `inference/gui/src/components/SettingsDialog.tsx`. The sidecar validates the key and model list; the renderer never talks to the provider directly.

### Export

```bash
# Auto-detects architecture & tokenizer, exports F16 GGUF, and verifies in live llama.cpp:
#   - v1.5 dense          -> qwen2
#   - v1.6 Preview (4E)   -> llama MoE (exact softmax -> top-k -> renormalize)
#   - v1.6 Flash (10E+sh) -> qwen2moe (native NeoX RoPE + gated shared expert)
python scripts/convert_to_gguf.py \
  --checkpoint checkpoints/dizel-1.6-preview-m1-sft-final.pt \
  --output checkpoints/Dizel-1.6-Preview-sft-final-f16.gguf \
  --dtype float16 --verify

# safetensors + Hugging Face config
python scripts/convert_to_safetensors.py \
  --checkpoint checkpoints/dizel15/dizel-v15-distill-best.pt \
  --tokenizer tokenizer/dizel_v15.model
```

The GGUF architecture identifier (`qwen2`, `llama`, or `qwen2moe`) describes the `llama.cpp` **compute graph topology**, not model lineage. Dizel models are trained from scratch and are not Llama or Qwen fine-tunes.

### Do not add a vision path to 1.6

The 1.6 plan is text-only. A vision encoder would change the architecture, tokenizer, data, and evaluation contract. Treat it as a future model, not a feature flag.

---

## FAQ

**Can I run Dizel 1.6 today?**  
Yes. **Dizel 1.6 Preview (M1)** is live on [Ollama](https://ollama.com/D4niel-dev/Dizel-1.6-Preview) (`ollama run D4niel-dev/Dizel-1.6-Preview`) and [Hugging Face](https://huggingface.co/D4-Labs/Dizel-1.6-Preview), and loads directly in the Dizel Desktop app and TUI (`v2.0.5`). The larger **1.6 Flash (`1.68B`)** scale-up is currently in progress.

**Is `v2.0.5` a new model?**  
No. GitHub release tags (`v2.x.x`) version the **Desktop GUI, Textual TUI, npm launcher, and FastAPI sidecar**. Model versions (`Dizel 1.5`, `Dizel 1.6 Preview`, `Dizel 1.6 Flash`) are tracked independently in `model/dizel_info.py`.

**Is Dizel 1.6 a Llama or Qwen fine-tune?**  
No. All weights were trained from scratch by Dizel. v1.6 uses the Qwen2.5 151,936-token BPE vocabulary and ChatML formatting (with `Qwen2.5-7B-Instruct` planned as an optional KD teacher). Its GGUF uses the `llama` MoE (Preview) or `qwen2moe` (Flash) architecture identifier strictly to match `llama.cpp`'s compute graph.

**Why does Ollama show ~557M parameters for Dizel 1.5 (454.78M)?**  
The tied input/output embedding was serialized twice in the v1.5 GGUF; the unique parameter count is **454,779,904** (~454.78M). In v1.6 Preview, tied embeddings are deduplicated in the GGUF (`836.1 MB` F16, `435.3M` unique).

**How does v1.6 Preview compare to v1.5?**  
On the exact same 161-case `core-v4` suite, `Dizel 1.6 Preview (:latest)` more than doubles `Dizel 1.5` (`33.54%` vs `14.91%` pass rate; `60–65%` Coding, `53.33%` Formatting, `40.87%` Conversation) while using **35% fewer active parameters per token** (`293.7M` vs `454.8M`).

**Where are my settings and chats?**  
Settings: `.dizel/settings.json`. Chats: `data/history/*.json`. API keys are encrypted before storage.

**How do I switch checkpoints?**  
TUI: `/load` or `/model`. Desktop: Settings → Chat → checkpoint picker. Loading is atomic; a failed load restores the previous model. A load is refused while a reply is streaming.

**Why does the first load take so long?**  
The native backend imports torch and, for GGUF, `llama-cpp-python`. The TUI preloads those modules before Textual starts so the interface does not freeze. If a load emits no progress for 20 seconds, the watchdog writes `logs/tui_load_stacks.log`.

**Does Dizel phone home?**  
No. Local checkpoints run in-process. The desktop sidecar binds `127.0.0.1` and requires a per-launch token. Network calls happen only when you configure a hosted provider or download a model/tokenizer.

**Can I run it on CPU or Apple Silicon?**  
CPU inference works for all formats; it is slow but usable for short prompts. The TUI and Settings expose only CPU and CUDA, so Apple Silicon runs the CPU path rather than MPS. Training is CUDA-oriented; a T4 is the reference target.

**Can I use my own API keys?**  
Yes. The desktop app supports hosted providers and a custom OpenAI-compatible endpoint. Keys are encrypted locally. The sidecar never exposes them to the renderer.

**Why only F16 for published releases?**  
F16 is the published artifact for both v1.5 and v1.6 Preview. Q4_K_M and Q8_0 conversions were evaluated and rejected because quantization noise degrades small-model generation quality compared to F16 / `.pt`. Use F16 for quality comparisons; quantized builds are not official.

**Can I train on Colab?**  
Yes. Run from `/content`, keep the packed corpus on the runtime, sync checkpoints to Drive, and use one runtime per checkpoint folder. The current 3B-token run is ~21 s/step on a T4.

**What happens if I stop training halfway?**  
Resume with `--resume <checkpoint>`. The checkpoint restores the model, optimizer, scaler, RNG state, and dataset position. A missing explicit path raises `FileNotFoundError`; it will not start a fresh run.

**Why no vision?**  
v1.6 has no image encoder. The desktop app's image and presentation views are interface placeholders. A multimodal model would be a separate architecture and training contract.

**What is licensed under what?**  
The repository code is MIT. Published Dizel model weights (v1.5 and v1.6 Preview) are Apache-2.0. Training datasets and the Qwen2.5 tokenizer retain their original licenses. See `LICENSE` and the model card for details.

---

## Updates

Both surfaces read stable builds from [GitHub Releases](https://github.com/D4niel-dev/Dizel/releases). A release is not installed unless its SHA-256 digest matches the release manifest.

- **Desktop** checks in the background every six hours. Settings → About shows the state, downloads the NSIS installer, and offers **Restart & install**. A header and sidebar badge mark available, downloading, and ready states. The packaged app uses `electron-updater`; development builds open the release page instead.
- **Terminal** checks in the background, verifies and extracts the TUI archive under `.dizel/updates/`, and applies it automatically when you quit or on the next launch. A source checkout with uncommitted changes skips the automatic apply so local work is not overwritten. `/update install` applies a staged update and restarts immediately, `/update` checks and can download on demand, and `/check-update` only checks. Run `/update auto off` to disable background checks. From the Windows launcher, `dizel update` does the check/download/stage step and `dizel check-update` only checks.
- **No user data is replaced.** Chats, settings, model files, and checkpoints are never part of the TUI archive or its apply step. The packaged desktop app stores settings and history under Electron's user-data folder, outside the install directory, so an installer update leaves them intact.

### Versioning

`dizel_core/version.py` is the canonical application version. The TUI status line and launcher, the API facts, the GUI About card, and the npm launcher all report the stamped value. Do not edit the GUI or npm manifests by hand:

```bash
python scripts/set_version.py show                 # print the current version
python scripts/set_version.py bump patch           # 2.0.0 -> 2.0.1
python scripts/set_version.py bump minor           # 2.0.1 -> 2.1.0
python scripts/set_version.py set 2.1.0
python scripts/set_version.py check                # fail on manifest drift
```

The command updates `dizel_core/version.py`, `inference/gui/package.json`, the GUI lockfile, and `npm/package.json` together. The console banners are covered too: `◆ Dizel … · desktop` reads the GUI manifest, while the TUI pre-UI header, launcher, and status line read `dizel_core/version.py`. CI runs `check` so a partially bumped tree cannot merge. Restart the TUI and rebuild the GUI to see the new value; running processes keep the version they started with. The app version (`v2.x.x`) is the inference clients' version, not the model's: model versions in `model/dizel_info.py` (Dizel 1.5, 1.6 Flash Preview) are separate and do not follow the release tags.

### Publishing a release

The `Release` workflow (`.github/workflows/release.yml`) runs on a `v*` tag or manually from Actions. It builds:

- `Dizel-Setup-<version>.exe` plus `latest.yml` and the blockmap for the desktop updater.
- `Dizel-TUI-<version>.zip` containing the terminal client and its `.cmd` launcher.
- `dizel-gui-<version>.tgz` from `npm pack`.
- `dizel-update.json`, the checksummed manifest the TUI updater reads.

The same workflow publishes the `@d4niel-dev/dizel` launcher to npm in a separate job, using the `NPM_TOKEN` repository secret. Stable versions publish under `latest`; versions with a hyphen publish under `next`.

The GitHub release body is the matching `CHANGELOG.md` section. `scripts/release_notes.py` extracts it and fails the release job if the section is missing, so a tag cannot ship without notes.

The installer carries the Python application code, but local inference still uses the machine's Python environment. Run `pip install -r requirements.txt` once as documented above.

Release tags are the unified app version and must increase monotonically. The historical `GUI v1.0.x` and `TUI v2.0.x` labels are component milestones, not updater tags. `v2.0.0` is the first updater-capable release; a `v1.0.3` tag would look older than the installed `2.0.0` and would not be offered.

---

## References

### Architecture and papers

- **Attention Is All You Need** — [Vaswani et al., 2017](https://arxiv.org/abs/1706.03762)
- **GPT-2: Language Models are Unsupervised Multitask Learners** — [Radford et al., 2019](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- **RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE)** — [Su et al., 2021](https://arxiv.org/abs/2104.09864)
- **GLU Variants Improve Transformer (SwiGLU)** — [Shazeer, 2020](https://arxiv.org/abs/2002.05202)
- **Root Mean Square Layer Normalization (RMSNorm)** — [Zhang & Sennrich, 2019](https://arxiv.org/abs/1910.07467)
- **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** — [Ainslie et al., 2023](https://arxiv.org/abs/2305.13245)
- **LLaMA: Open and Efficient Foundation Language Models** — [Touvron et al., 2023](https://arxiv.org/abs/2302.13971)
- **Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity** — [Fedus et al., 2021](https://arxiv.org/abs/2101.03961)
- **GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding** — [Lepikhin et al., 2020](https://arxiv.org/abs/2006.16668)
- **Mixtral of Experts** — [Jiang et al., 2024](https://arxiv.org/abs/2401.04088)
- **Qwen2.5 Technical Report** — [Yang et al., 2024](https://arxiv.org/abs/2412.15115)
- **FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness** — [Dao et al., 2022](https://arxiv.org/abs/2205.14135)
- **Direct Preference Optimization: Your Language Model is Secretly a Reward Model** — [Rafailov et al., 2023](https://arxiv.org/abs/2305.18290)
- **Distilling the Knowledge in a Neural Network** — [Hinton et al., 2015](https://arxiv.org/abs/1503.02531)
- **Robust Speech Recognition via Large-Scale Weak Supervision (Whisper)** — [Radford et al., 2022](https://arxiv.org/abs/2212.04356)

### Libraries and inspiration

- **nanoGPT** — [Andrej Karpathy](https://github.com/karpathy/nanoGPT) — architectural and educational groundwork.
- **SentencePiece** — [Kudo & Richardson, 2018](https://github.com/google/sentencepiece)
- **PyTorch** — [pytorch.org](https://pytorch.org/docs/stable/index.html)
- **Textual & Rich** — [Textualize](https://github.com/Textualize/textual) — the terminal client.
- **Electron** — [electronjs.org](https://www.electronjs.org/) — the desktop shell.
- **FastAPI** — [fastapi.tiangolo.com](https://fastapi.tiangolo.com/) — the local sidecar.
- **llama.cpp / llama-cpp-python** — [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) — GGUF inference.
- **Ollama** — [ollama.com](https://ollama.com/) — local model packaging.
- **Hugging Face** — [huggingface.co](https://huggingface.co/docs) — datasets, tokenizers, and model hosting.

---

<p align="center">
  <sub>Built in public by <a href="https://github.com/D4niel-dev">D4niel-dev</a> · <a href="https://d4niel-dev.github.io/Dizel/">Docs</a> · <a href="https://github.com/D4niel-dev/Dizel/releases">Releases</a> · <a href="https://github.com/D4niel-dev/Dizel/issues">Issues</a></sub>
</p>


