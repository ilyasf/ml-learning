# Local Coding Agent Setup (Continue + Ollama)

Local AI coding assistant running entirely on your 4090 — no API keys, no cloud.
Uses [Continue](https://www.continue.dev/) extension in VS Code + Ollama as the model server.

---

## 1. Install Ollama

Download and install from [ollama.com](https://ollama.com/download). It runs as a background service on port `11434`.

```bash
# Verify
ollama --version
```

## 2. Pull the Models

```bash
ollama pull qwen2.5:14b               # main chat model (~9GB)
ollama pull qwen2.5-coder:1.5b-base   # autocomplete (~1GB)
ollama pull nomic-embed-text:latest   # embeddings (codebase indexing)
```

All three together use ~12GB VRAM. Ollama lazy-loads so they won't all be in memory unless actively used.

```bash
# Verify
ollama list
```

## 3. Install Continue in VS Code

Extensions panel (`Ctrl+Shift+X`) → search **Continue** → install "Continue - Codestral, Claude, and more".

## 4. Apply the Config

Continue stores its config at:
- **Windows**: `C:\Users\<you>\.continue\config.yaml`
- **Mac/Linux**: `~/.continue/config.yaml`

Copy the contents of `config.yaml` from this folder into that file. Continue auto-reloads on save.

> Shortcut: in the Continue sidebar click the gear icon → "Open config.yaml" and it opens the right file directly.

---

## Model Roles

| Role | Model | Why |
|------|-------|-----|
| `chat` / `edit` / `apply` | Qwen 2.5 14B | Best quality that fits comfortably in 24GB |
| `autocomplete` | Qwen2.5-Coder 1.5B | Must respond in <200ms — 14B is too slow for keystrokes |
| `embed` | nomic-embed-text | Purpose-built for embeddings, tiny, powers `@codebase` search |

---

## Key Shortcuts

| Shortcut | Action |
|----------|--------|
| `Ctrl+L` | Open Continue chat |
| `Ctrl+I` | Inline edit (select code first) |
| `Ctrl+Shift+L` | Add selection to chat context |
| `Tab` | Accept autocomplete suggestion |

---

## Troubleshooting

**Model not found / connection refused** — Ollama isn't running. Start it from the Start menu or run `ollama serve`.

**Autocomplete not appearing** — Continue settings → Autocomplete → check it's enabled, and that `qwen2.5-coder:1.5b-base` is pulled.

**@codebase gives bad results** — Continue sidebar → gear → "Reindex codebase".

**WSL2 note** — Ollama runs on the Windows host. From WSL2 it's reachable at `http://host.docker.internal:11434` if you ever need to call it directly.
