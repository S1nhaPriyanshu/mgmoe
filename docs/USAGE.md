# Usage Guide

## 1. Using the Lamplit Terminal GUI

Launch from your desktop menu (**mgmoe — Lamplit Terminal**) or run `mgmoe gui`.

### Library Shelf (Model Picker & Memory Planner)
1. **Choose a model:**
   - **E4B · Daily Driver:** Fits wholly in 8 GB VRAM. Best for fast text, medical images, and 16 kHz audio dictation.
   - **26B Q3 · 16G Fallback:** Recommended 26B MoE build for 16 GB RAM laptops.
   - **26B MoE · Heavy:** Full 4-bit 26B MoE (needs ~10 GB free host RAM).
2. **Download:** If the model isn't on disk yet, click **`Pull <model> GGUF`** in the right-hand **Resource Ledger**.
3. **Adjust GPU / RAM Split (26B only):** Click or drag the 30 numbered books between **GPU Desk** (gold) and **Host RAM Stacks** (brown), or use the `-ncmoe` slider. Watch the **Verdict** badge (`OK`, `TIGHT`, or `THRASH RISK`).
4. **Launch:** Click the red wax-seal **`Summon Server`** button.

### Séance CRT (Live Logs & Telemetry)
Streams `llama-server` output in real time, shows `DECODE (tok/s)`, `MAJFLT/S` (SSD thrash guard), and free VRAM/RAM. Once `STATE` shows `ready`, click **`Open Chat`**.

### Chat (Clinical Manuscript)
- Type a question (`Enter` to send, `Shift+Enter` for newline) or click a **sample prompt**.
- **Attach Images:** Click **`Image`** or drag-and-drop a PNG/JPG onto the input box (enable **Vision mmproj** on Library Shelf first).
- **Thinking Mode:** Toggle step-by-step reasoning; hidden thoughts appear in collapsible **Marginalia** and are stripped from follow-up turns.

### Ledger (Auto-Tune) & Help
- **Ledger:** Click **`Sweep`** to benchmark `-ncmoe ± 2` and P-core thread counts via `llama-bench` and cache the fastest profile in `profiles.json`.
- **Help:** Built-in searchable plain-English glossary for non-technical users.

## 2. Using the OpenAI-Compatible Local API

While a model is `ready`, `mgmoe` exposes `http://127.0.0.1:8742/v1/chat/completions`:

```bash
curl -s http://127.0.0.1:8742/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "medgemma-2",
    "messages": [{"role": "user", "content": "What is normal adult fasting glucose?"}]
  }'
```

## 3. Using with Antigravity IDE (MCP)

Register `mgmoe mcp` in `~/.gemini/config/mcp_config.json` to let Antigravity agents call `probe`, `plan`, `start`, `stop`, `status`, `logs`, and `bench` directly.
