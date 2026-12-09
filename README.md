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
- **P4 — 3-Tier Subagent Routing (Public-Model Defaults):**
  - **Fast (`haiku` / `flash_lite` / `gpt-5.4-mini`):** `recon`, `scout`, `librarian`
  - **Mid (`sonnet` / `flash` / `gpt-5.3-codex`):** `builder`, `finder`, `scribe` (blocks downgrading to fast)
  - **High (`opus` / `inherit` / `gpt-5.4`):** `verify`, `reviewer`, `analyst`, `experimenter`, plus `[grill-questioner:]` & `[grill-blind:]` tags (never downgraded)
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

# Optionally mute Antigravity builtin skills (keeps generative_ui by default):
./bin/thin-orch mute-builtins --status
./bin/thin-orch mute-builtins
# Or during install: ./bin/thin-orch install --runtime antigravity --mute-builtins

# Tune delegation aggressiveness (0.0 = fewer agents / stay inline -> 1.0 = maximum delegation):
./bin/thin-orch tune --show
./bin/thin-orch tune 0.8

# Remove only thin-orch entries (preserves all existing user hooks & config):
./bin/thin-orch uninstall
```

---

## Multi-Runtime Starting Token Overhead & Antigravity Builtin Skill Muting (`thin-orch mute-builtins`)

Different agent runtimes start Main with very different baseline prompt sizes:

- **Claude Code:** Starts lean out of the box (no large built-in skill catalog auto-mounted into Main's prompt).
- **OpenAI Codex:** Supported as a separate runtime (`~/.codex/hooks.json`, `~/.codex/AGENTS.md`, `~/.codex/agents/*.toml`) with `[features] codex_hooks = true`.
- **Antigravity:** Auto-mounts 13+ built-in skills plus global skills into Main's `<skills>` prompt on every turn.

Antigravity loads `~/.gemini/config/skills/<name>/SKILL.md` (Priority 3) ahead of `~/.gemini/antigravity/builtin/skills/<name>/SKILL.md` (Priority 4). `thin-orch mute-builtins` writes minimal Priority-3 stubs with `disable-model-invocation: true` (removing ~1,300–1,400 tokens/turn of builtin skill metadata from Main's prompt):

- **Preserves slash commands when useful:** Interactive builtins (`plugin`, `automation`, etc.) omit `disable-slash-command: true`, so `/plugin` and `/automation` still work manually while costing 0 startup tokens. Legacy/internal builtins (`migrate-workflows`, `swarm_pane`, `swarm_monitor`, `ui-plugin-navigation`, `conversations`) set `disable-slash-command: true` too.
- **Safe & reversible:** Every created/adopted stub includes `<!-- managed-by: thin-orch mute-builtins -->`. `--unmute` only deletes `thin-orch`-managed stubs and never touches user-authored skills.
- **Dynamic discovery + mismatches:** Scans `~/.gemini/antigravity/builtin/skills/*/SKILL.md` (matching each stub folder to frontmatter `name:`, e.g. `antigravity_guide` -> `antigravity-guide`, and skipping builtins that already set `disable-model-invocation: true` such as `swarm`). Falls back to the built-in known list if the builtin folder is absent.

```bash
./bin/thin-orch mute-builtins --status           # inspect muted, unmuted, and adoptable skills
./bin/thin-orch mute-builtins --dry-run          # preview stubs without writing
./bin/thin-orch mute-builtins                    # mute all active builtins except generative_ui
./bin/thin-orch mute-builtins --keep generative_ui,plugin
./bin/thin-orch mute-builtins --unmute           # remove only thin-orch managed stubs
```

---

## Delegation Tuner (`thin-orch tune`)

`thin-orch tune <0.0-1.0>` maps a single scalar `delegation_level` to inline caps (`k`, `S`), `read_preflight_max_tokens`, `auto_dispatch_threshold` (`theta`), and directive strength while preserving existing keys in `config.json`:

- **Polarity:** `0.0` = fewer agents / stay inline → `1.0` = maximum delegation (**default `0.5`**).
- Use `--show` to inspect the active or previewed profile without writing, and `--json` for machine-readable output.

| `delegation_level` | `max_inline_calls` (`k`) | `max_inline_tokens` (`S`) | `auto_dispatch_threshold` | `directive_strength` |
| ---: | ---: | ---: | ---: | --- |
| `0.0` | `10` | `12000` | `1.01` (off) | `off` |
| `0.25` | `5` | `5000` | `0.75` | `advisory` |
| `0.5` (default) | `2` | `2000` | `0.50` | `standard` |
| `0.75` | `1` | `1000` | `0.25` | `imperative` |
| `0.8` | `1` | `800` | `0.20` | `imperative` |
| `0.9` | `1` | `400` | `0.10` | `imperative` |
| `1.0` | `0` | `0` | `0.05` | `imperative` |

---

## Fast Turn-Entry Auto-Dispatcher (`UserPromptSubmit` / `PreInvocation`)

On every main-session prompt (`PreInvocation` on Antigravity; `UserPromptSubmit` on Claude Code and Codex), `thin-orch` runs a fail-open 2-stage router before emitting a compact `<= 800`-char dispatch directive across the 4 portable roles (`recon`, `builder`, `finder`, `verify`):

1. **Stage 0 (Deterministic `<1ms`):** Skips subagents, `delegation_level <= 0.0`, slash commands (except grill commands), short acknowledgments, and duplicate prompt hashes; splits multi-task prompts (`<= 5` tasks) while protecting fenced/inline code; prepends a `recon` triage task for unstructured prompts `> 1,500` chars; fast-routes web signals (`finder`) and pure lookups (`recon`).
2. **Stage 1 (Parallel Jev + Heuristic Fallback):** Qualified tasks (`score >= auto_dispatch_threshold`) route in parallel through Jev when `jev_mode` is `auto`/`on` and `JEV_API_KEY`/`TYPESAFE_API_KEY` is present (and no secret pattern is detected), falling back cleanly on timeout/error to the `<1ms` deterministic heuristic classifier.

---

## Portable Grill-Panel Protocol (`thin-orch grill`)

Built-in adversarial scoping across **Antigravity**, **Claude Code**, and **OpenAI Codex** (main sessions only — subagents are excluded):

- **Turn-1 Detection (Jev + Offline Tier 0–3 Fallback):** Activates on explicit commands (`/grill-me`, `/interview`) and natural requests (`"interview me"`, `"ask me clarifying questions before coding"`, `"poke holes in this spec"`, `"stress-test my plan"`, `"play devil's advocate"`), or when Jev classifies `grill_intent=grill`. Strips noise (compaction summaries, `<task-notification>`, `SUB-GOAL`, code blocks, URLs) and blocks false positives on meta discussions (`"fix the grill hook"`) and negations (`"don't ask clarifying questions, just build"`).
- **Multi-Round Seat Enforcement:** Every round requires dispatching a high-tier `[grill-questioner: round=N role=verify]` subagent before calling `AskUserQuestion` / `ask_question` / `request_user_input`. After the user answers, the next turn auto-advances to Round `N + 1` and re-arms the gate.
- **`Stop` Plain-Text Bypass Guard:** Blocks unpaneled plain-text grilling questions on `Stop` (`decision="continue"` on Antigravity, `decision="block"` on Claude Code & Codex) with a 1-retry safety valve so sessions never deadlock.
- **CLI Inspection & Reset:**
  ```bash
  ./bin/thin-orch grill status [--session <id>] [--json]
  ./bin/thin-orch grill reset  [--session <id>] [--json]
  ./bin/thin-orch grill check  "poke holes in this spec" [--json]
  ```

---

## Optional Detached Haiku Daily Log (`Stop` Hook)

Opt-in (`daily_log_enabled: false` by default) background transcript-to-Daily-Log summarization triggered on `Stop` for **main sessions only** (strictly skipped when `is_subagent=True` or when the runtime is not listed in `daily_log_enabled_runtimes`):

- Spawns a detached `python3 -m thin_orch.core.daily_log` worker (`start_new_session=True`) so `Stop` never adds latency.
- Reads only newly appended JSONL transcript lines from `daily_log_offset` (Codex, Claude Code, and Antigravity formats), scrubs secrets, summarizes via `claude-haiku-5-5` (falling back to deterministic extraction if no `ANTHROPIC_API_KEY`), invokes `daily_log_append_command`, and advances `daily_log_offset`.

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
| `delegation_level` | `0.5` | Tuner scalar (`0.0` = fewer agents / stay inline → `1.0` = maximum delegation) |
| `max_inline_calls` | `2` | Max inline tool calls per run before delegation gate |
| `max_inline_tokens` | `2000` | Max cumulative inline tokens per run before delegation gate / spill |
| `chars_per_token` | `2.39` | Calibrated code/JSON/shell density |
| `image_flat_tokens` | `1590` | Flat token estimate per image block / PNG data URI |
| `spill_preview_chars` | `1200` | Preview length included with spill path |
| `read_preflight_max_tokens` | `2000` | Pre-flight `Read` token cap before delegating or slicing |
| `read_preflight_small_limit` | `100` | Max `limit` lines exempt from full-file `Read` pre-flight check |
| `auto_dispatch` | `true` | Enable `UserPromptSubmit` multi-task subagent auto-dispatcher |
| `auto_dispatch_threshold` | `0.5` | Minimum Stage 0 task score (`c_i`) required to trigger auto-dispatch |
| `jev_mode` | `"auto"` | Stage 1 Jev router mode: `"auto"`, `"on"`, or `"off"` |
| `jev_timeout_s` | `1.2` | Per-task Stage 1 Jev HTTP timeout in seconds before fail-open fallback |
| `jev_url` | `"https://api.typesafe.ai/v1/systemone"` | Jev classification endpoint URL |
| `jev_model` | `"jev-1.14.0"` | Jev model identifier |
| `jev_env_file` | `""` | Optional env file containing `TYPESAFE_API_KEY` (defaults to `~/.secrets/models.env`) |
| `web_isolation` | `true` | Restrict web search/fetch and external `curl`/`wget` to `finder` |
| `model_routing` | `true` | Enforce 3-tier subagent routing and downgrade guards |
| `model_routing_disabled_runtimes` | `[]` | List of runtimes where `model_routing` is disabled (e.g. `["claude_code"]`) |
| `subagent_bypass` | `true` | Exempt subagents from Main's `k <= 2, S <= 2000` gate |
| `grill_enabled` | `true` | Enable portable grill-panel Turn-1 detection, per-round seat gate, and `Stop` guard |
| `daily_log_enabled` | `false` | Opt-in detached Haiku transcript-to-Daily-Log `Stop` worker (main sessions only) |
| `daily_log_model` | `"claude-haiku-5-5"` | Anthropic model used by the detached daily-log summarizer |
| `daily_log_append_command` | `""` | Command invoked by the daily-log worker (e.g. `"daily-log-append"`) |
| `daily_log_vault_name` | `""` | Optional `--vault` argument passed to `daily_log_append_command` |
| `daily_log_enabled_runtimes` | `[]` | Restrict daily-log worker to specific runtimes (e.g. `["codex"]`) |

Environment overrides:
- `THIN_ORCH_HOME`: custom state/telemetry/config directory (defaults to `~/.local/share/thin-orch`)
- `THIN_ORCH_CONFIG`: custom path to `config.json`
- `THIN_ORCH_MODE`: overrides `mode` (`enforce`, `warn`, `audit`)
- `THIN_ORCH_JEV_ENV_FILE`: overrides `jev_env_file` for `TYPESAFE_API_KEY` lookup

---

## License

MIT — see [LICENSE](LICENSE).
