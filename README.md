# thin-orch

**Bounded inline orchestration, 3-tier subagent routing, PostToolUse spill archiving, and 3-engine counterfactual cost auditing** for **Antigravity**, **Claude Code**, and **OpenAI Codex**.

Pure Python 3.10+ stdlib. Zero third-party runtime dependencies. MIT licensed.

---

## Why `thin-orch`? (3-Engine Cost Math)

Auditing **131 main-orchestrator sessions** (**40,053 inline calls**, **8,181 inline runs**, **$1,996.91** baseline inline spend) showed that inline tool work triggers three compounding charges:

1. **Engine 1 — Upfront 1-Hour Cache Write (`58–60%` paid on arrival):**
   Main sessions write at the 1-hour TTL rate (`$8.00/M` on Opus-5.5, `$16.00/M` on Fable-5.2).
2. **Engine 2 — `(k - 1)` Prefix Re-Read + Output Tax:**
   Main carries ~66,208 average prefix tokens (~8x larger than a subagent's ~8.3K cold start). Every extra turn `(2..k)` re-reads those ~66K tokens and emits ~659 output tokens (`~$0.026/turn` Opus, `~$0.040/turn` Fable before counting tool outputs).
3. **Engine 3 — Future Reads + `>60m` TTL Expiry Rewrites:**
   Tokens stay in Main for a median of 14 turns (mean 16.66 reads) plus `0.264` expected full-prefix 1h TTL rewrites.
   - **5,000-token file read in Main:** `$0.0689` on Opus-5.5 (`$0.0400` upfront + `$0.0289` future); `$0.1329` on Fable-5.2 (`$0.0800` upfront + `$0.0529` future).

### Verified Study Summary

| Policy | Total Spend | Saved | Savings / Session |
| --- | ---: | ---: | ---: |
| Baseline (Do Nothing) | $1,996.91 | 0.0% | $0.00 |
| 1-Turn Eviction (w/ 1-turn rollback) | $2,267.17 | -13.5% | -$2.06 |
| Bounded Inline (`k <= 2, S <= 2,000`) -> Sonnet | $824.16 | +58.7% | $8.95 |
| Bounded Inline (`k <= 2, S <= 2,000`) -> Tiered (Haiku + Sonnet) | $483.63 | +75.8% | $11.55 |
| Strict Thin (`k = 0`) -> Sonnet | $813.48 | +59.3% | $9.03 |

Keeping tiny checks (`k <= 2` calls **AND** `S <= 2,000` tokens) inline captures **99%** of Strict Thin Sonnet's savings while skipping ~30 subagent cold starts (~9–11 minutes of wait) per session.

---

## Core Principles Encoded

- **P1 — Bounded Inline Gate:** Allow `k <= 2` AND `S <= 2,000` tokens (`~4,780–5,000` chars). `PreToolUse` denies once when `inline_calls >= 2` OR `inline_tokens > 2000`, with an exact-repeat `(tool, args)` hash circuit breaker so intentional retries never deadlock. Resets on `UserPromptSubmit` and subagent dispatch.
- **P2 — Calibrated Estimator + PNG Normalization:** Uses `2.39 chars/token` (OLS `R^2 = 0.828` on code/JSON/shell, not `4 chars/tok`) and flat `1,590` tokens per image (`data:image/...;base64,...`, Anthropic `image`, OpenAI `image_url`/`input_image`).
- **P3 — PostToolUse Output Spill:** Oversized outputs (`> 2,000` tok) are archived to `<state_dir>/spill/<session_id>/<ts>-<tool>.txt` and replaced with a `1,200`-char preview + spill path. Never mutates historical transcript turns.
- **P4 — 3-Tier Subagent Routing:**
  - **Fast (`haiku` / `flash_lite` / `gpt-5.4-mini`):** `recon`, `scout`, `librarian`
  - **Mid (`sonnet` / `flash` / `gpt-5.6-sol`):** `builder`, `finder`, `scribe` (blocks downgrading to fast)
  - **High (`opus` / `inherit` / `gpt-5.6-terra`):** `verify`, `reviewer`, `analyst`, `experimenter`, plus `[grill-questioner:]` & `[grill-blind:]` tags (never downgraded)
- **P5 — Mandatory Web Isolation:** Blocks `search_web`, `read_url_content`, `WebSearch`, `WebFetch`, and non-localhost `curl`/`wget` outside `finder` (`localhost`/`127.0.0.1`/`::1` allowed).
- **P6 — Unified Telemetry & Offline Replay:** Secret-scrubbed JSONL telemetry + `thin-orch audit` across `thin-orch`, Claude Code, Antigravity, and Codex logs.

---

## Quickstart

```bash
# Run directly without installing dependencies:
python3 install.py --dry-run
python3 install.py                  # installs Antigravity, Claude Code, and Codex hooks + templates

# Or install selectively:
./bin/thin-orch install --runtime claude_code
./bin/thin-orch install --runtime antigravity
./bin/thin-orch install --runtime codex

# Verify setup & check status:
./bin/thin-orch doctor
./bin/thin-orch status

# Remove only thin-orch entries (preserves all existing user hooks & config):
./bin/thin-orch uninstall
```

---

## `thin-orch audit` Usage

```bash
# Auto-discover thin-orch telemetry + Claude Code + Antigravity + Codex logs
./bin/thin-orch audit --markdown

# Audit a specific log source or path as JSON
./bin/thin-orch audit --source claude --path ~/.claude/projects --json
./bin/thin-orch audit --source telemetry --max-calls 2 --max-tokens 2000
```

---

## Configuration

Config lives at `~/.config/thin-orch/config.json` (or `$THIN_ORCH_HOME/config.json`):

| Key | Default | Description |
| --- | --- | --- |
| `mode` | `"enforce"` | `"enforce"` (deny-once + spill), `"warn"` (nudge + spill), or `"audit"` (passive telemetry) |
| `max_inline_calls` | `2` | Max inline tool calls per run before delegation gate |
| `max_inline_tokens` | `2000` | Max cumulative inline tokens per run before delegation gate / spill |
| `chars_per_token` | `2.39` | Calibrated code/JSON/shell density |
| `image_flat_tokens` | `1590` | Flat token estimate per image block / PNG data URI |
| `spill_preview_chars` | `1200` | Preview length included with spill path |
| `web_isolation` | `true` | Restrict web search/fetch and external `curl`/`wget` to `finder` |
| `model_routing` | `true` | Enforce 3-tier subagent routing and downgrade guards |
| `subagent_bypass` | `true` | Exempt subagents from Main's `k <= 2, S <= 2000` gate |

Environment overrides:
- `THIN_ORCH_HOME`: custom state/telemetry/config directory (defaults to `~/.local/share/thin-orch`)
- `THIN_ORCH_MODE`: overrides `mode` (`enforce`, `warn`, `audit`)

---

## License

MIT — see [LICENSE](LICENSE).
