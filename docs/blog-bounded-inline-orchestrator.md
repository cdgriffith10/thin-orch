# I Sent Two Analyst Agents to Audit My Agents' Spending. Bounded Delegation Cut My Inline Bill by 75.8%.

I run a thin-orchestrator setup: my main agent keeps its context small and delegates heavy tool work to subagents. On December 7, 2026, I started questioning my own rule. Spawning a subagent for a quick `git status` or a 20-line file check burns a cold-start fee and forces me to sit through 20 seconds of startup wait. Letting Main run tools inline skips the wait, until one quick check spirals into a 15-turn rabbit hole.

I wanted to know if a measurable inflection point exists between staying inline and delegating. Instead of guessing or spending $75 to $350 on a live A/B benchmark, I told two `analyst` agents to work out the math.

Quick self-sponsorship before we go further, since I built the tooling that ran this audit: `analyst`, `experimenter`, `finder`, and `recon` come from [roles-core](https://github.com/cdgriffith10/roles-core), my open-source pack of scoped agent roles. Hiring two AI analysts to audit my other AI agents' expense reports feels like peak software management, and it paid for itself in five minutes.

Before spending a dime on live runs, the two `analyst` agents checked my local logs and noticed 50 days of production data sitting on disk (October 15 to December 4, 2026): **131 real interactive sessions** (85 Fable-5.2 and 46 Opus-5.5), **40,053 inline tool calls**, **8,181 inline runs**, **4,594 subagents**, and **$1,996.91 in inline-work spend ($15.24/session)**. That gave us enough history to run a $0 offline counterfactual replay instead of burning $75 to $350 on a live test.

## The Three Money Engines Inside Main's Context

A tool output that lands in Main stays in Main's prompt prefix until compaction clears it, triggering three compounding charges.

My cost state uses these verified per-million-token (`$/M`) rates:

| Model | Input | Output | Cache Read | 5m Write | 1h Write |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Fable-5.2 | $8.00 | $40.00 | $0.20 | $10.00 | $16.00 |
| Opus-5.5 | $4.00 | $20.00 | $0.20 | $5.00 | $8.00 |
| Sonnet-5.5 | $2.00 | $10.00 | $0.10 | $2.50 | $4.00 |
| Haiku-5-5 | $0.10 | $0.50 | $0.01 | $0.125 | $0.20 |

**1. The upfront 1-hour cache write (58% to 60% paid on arrival).**
Across my logs, 100.0% of Main session cache writes hit the 1-hour TTL rate ($8.00/M on Opus-5.5, $16.00/M on Fable-5.2), skipping the cheaper 5-minute tier. The moment a tool result lands in Main on the next turn, you pay 58.0% of its mean lifetime cost on Opus ($8.00/M out of $13.78/M) and 60.2% on Fable ($16.00/M out of $26.59/M).

Take a single 5,000-token file read in Main:
- **Opus-5.5:** $0.0400 upfront + $0.0289 in future reads and rewrites = **$0.0689**.
- **Fable-5.2:** $0.0800 upfront + $0.0529 in future reads and rewrites = **$0.1329**.

**2. The 66K-token prefix re-read tax.**
Across 40,053 inline calls, Main sits at a median context size of **65,998 tokens** (mean 66,208). A subagent starts cold at **~8,265 to 8,619 tokens**, roughly 8x smaller.

Each extra turn Main stays inline forces it to re-read ~66,000 cached tokens ($0.0132/turn at $0.20/M) and emit ~659 median output tokens ($0.0132/turn on Opus, $0.0264/turn on Fable). Before counting a single byte of new tool output, each extra inline turn adds **~$0.026 on Opus** and **~$0.040 on Fable**.

**3. Future reads plus the 60-minute cache cliff.**
Once a token enters Main, it hangs around for a median of 14 remaining turns (mean **16.66 reads**) before compaction clears it, adding $3.33/M in cache reads. Step away for over 60 minutes between turns (which happens on 1.34% of turn gaps) and the 1-hour cache expires with a **98.0% full miss rate**. That produces **0.264 expected rewrites** per call ($2.11/M on Opus, $4.22/M on Fable).

### The PNG Base64 Trap That Almost Fooled the Math

Two calibration checks saved the replay from garbage numbers.

First, folklore estimates token count at 4 characters per token, which holds for English prose. When my analysts calibrated actual token deltas across 13,800 clean single-tool cache-hit turns, code, JSON, and shell output measured **2.39 chars/token** (OLS, R² = 0.83; median 2.20 chars/token). A 5,000-character tool dump holds ~2,100 to 2,275 tokens, nearly double the prose rule of thumb.

Second, raw JSONL session logs store PNG screenshots as giant base64 strings running hundreds of thousands of characters. Claude's vision encoder bills a flat **~1,590 vision tokens** (~3,500 effective characters) per image. Until my analysts caught and normalized image payloads, one browser screenshot looked like a full monorepo dump and threw naive token estimates off by 10x to 100x.

## Catching Main Red-Handed in "Inline Creep"

My agents told me for months they were running "one quick check." My analysts checked the logs and caught them red-handed.

Main rarely stops at one turn. The deeper Main gets into an inline run, the higher the odds it takes one more turn:

- After turn 1: **58.8%** continue to 2+ turns
- After turn 2: **69.8%** continue to 3+ turns
- After turn 3: **76.2%** continue to 4+ turns
- After turn 5: **80.8%** continue to 6+ turns
- After turn 8: **86.9%** continue to 9+ turns

That ramp puts 70.9% of the bill into runs of 6 or more calls:

| Run Length | # Runs | % of Runs | % of Inline Tokens | % of Inline Dollars |
| :--- | ---: | ---: | ---: | ---: |
| `k = 1` | 3,164 | 38.7% | 3.2% | 5.3% |
| `k = 2-3` | 2,096 | 25.6% | 9.8% | 12.6% |
| `k = 4-5` | 937 | 11.5% | 10.0% | 11.2% |
| `k >= 6` | 1,984 | 24.3% | 77.1% | 70.9% |

**Runs of 6 or more calls make up 24.3% of inline runs, yet they drive 77.1% of inline tokens and 70.9% of inline dollars.**

> *[Chart placeholder: Insert continuation-probability ramp (`58.8% -> 86.9%`) and run-length cost share bar chart from the replay output.]*

## The Policy Replay: What Won, What Lost, and What Backfired

My analysts replayed 8,181 inline runs across the 131 sessions under ten routing policies. ("Tiered" routes read, grep, and explore runs to Haiku-5-5 and edit or build runs to Sonnet-5.5.)

| Policy | Total Spend | Saved | Savings / Session |
| :--- | ---: | ---: | ---: |
| Do-Nothing Baseline | $1,996.91 | 0.0% | $0.00 |
| 1-Turn Eviction (w/ 1-turn rollback) | $2,267.17 | -13.5% | -$2.06 |
| 1-Turn Eviction (ideal, 0 rollback) | $1,707.20 | +14.5% | $2.21 |
| Strict Thin (`k = 0`) -> Opus | $1,473.96 | +26.2% | $3.99 |
| Old Nudge (`k >= 6`) -> Sonnet | $1,078.39 | +46.0% | $7.01 |
| Bounded Inline (`k <= 2, S <= 2,000 tok`) -> Sonnet | $824.16 | +58.7% | $8.95 |
| Strict Thin (`k = 0`) -> Sonnet | $813.48 | +59.3% | $9.03 |
| **Bounded Inline (`k <= 2, S <= 2,000 tok`) -> Tiered** | **$483.63** | **+75.8%** | **$11.55** |
| Bounded Tiered + Ideal Eviction | $474.55 | +76.2% | $11.62 |
| Strict Thin (`k = 0`) -> Tiered | $379.93 | +81.0% | $12.34 |

> *[Chart placeholder: Insert Policy Replay horizontal bar chart comparing total spend and session wait time across policies.]*

### Bounded Inline: 99% of the Savings, 10 Minutes Back

**Under Bounded Inline (`k <= 2` calls and `S <= 2,000` tokens / `~5,000` chars), Main delegates 4,262 large or multi-step runs (52.1%) and keeps 3,919 tiny runs (~30/session) inline.**

Routed to Sonnet alone, Bounded Inline saves **58.7% ($8.95/session)**, landing within **$0.08/session** of Strict Thin Sonnet (59.3%, $9.03/session). Delegating tiny 1-call lookups (median 66 tokens) to Sonnet pays a $0.0169 cold start to avoid less than $0.001 of inline work. Worse, short 1 to 3 turn subagents take a median of 17.6 seconds on Haiku and 21.9 seconds on Sonnet. Skipping ~30 cold starts per session saves **~9 to 11 minutes of waiting per session** (8.8 to 10.9 minutes) for eight cents.

### Model Tiering: Where 58.7% Jumps to 75.8%

Look at the cold-start math per tier:
- **Haiku-5-5:** **$0.00087** mean Turn-1 cold start (median total subagent cost $0.0085). Its break-even size is **`S* = 0` tokens** even on a 1-call run, beating inline on **90.8%** of runs. Routing reads, greps, and log sweeps to Haiku while sending edits and builds to Sonnet jumps Bounded Inline savings from 58.7% to **75.8% ($11.55/session)**, cutting my 50-day inline bill from **$1,996.91 down to $483.63**.
- **Sonnet-5-5:** $0.0169 cold start. Break-even `S*` is 1,868 tokens at `k = 1`, drops to 51 tokens at `k = 2`, and hits 0 at `k >= 3`.
- **Opus-5-5:** $0.0344 cold start and $20.00/M output. Break-even `S*` is 4,994 tokens at `k = 1`, 3,580 at `k = 2`, and 2,129 at `k = 3`. Save Opus for hard reasoning, tricky debugging, and blind verification.

### The "Smart" Cache-Eviction Idea That Lost Money

Before the replay, 1-turn ephemeral eviction sounded clever: let Main run the tool inline, read the result once, then replace that tool output with a 120-token stub on the next turn so future turns stop re-reading it.

On a 5,000-token Opus read over 3 turns, the math falls apart fast:
1. Main must see the 5,000 tokens on Turn 2 to act on them, paying the upfront 1-hour cache write ($0.0400). Deleting the text afterward cannot refund those four cents.
2. Main still pays the 66K prefix re-read ($0.0132/turn) and output tokens ($0.0132/turn).
3. Stubbing 4,880 tokens saves $0.0282 in future reads and TTL rewrites.
4. Prompt caching hashes the prefix up to the cache breakpoint. Mutating an earlier `tool_result` busts that prefix. Invalidating even 1 prior turn (~1,159 tokens) per inline turn adds a rewrite penalty of $0.0093/turn on Opus ($0.0279 across 3 turns) or $0.0185/turn on Fable ($0.0556 across 3 turns).

That rewrite penalty wipes out the $0.0282 saved on future reads and turns a +14.5% theoretical ceiling into a **-13.5% net loss (-$2.06/session, pushing spend up to $2,267.17)**. Even with zero rollback, stacking ideal eviction onto Bounded Tiered saves an extra $0.07/session ($11.62 vs $11.55). We killed the idea on the spot.

## The $0.00 Experiment

Once the replay finished, my next instinct was to hand the policy to my `experimenter` role and run a live A/B test to measure unseen subagent friction like rework or extra turns.

My analysts ran Expected Value of Perfect Information (EVPI) across 20,000 Monte Carlo draws scaled to my ~957 sessions/year pace. EVPI is the ceiling you would pay a crystal ball for 100% certainty before locking in a rule. Because a real live benchmark carries noise and costs ~$75 to $350 in tokens and engineering time, running a test whose EVPI sits below the test cost is a losing trade.

For small tasks (`k <= 2`, `S <= 2,000` tokens) at a $30/hr wait value, **EVPI is $0.00/year** for both Sonnet and Haiku (keeping small runs inline wins 100% of draws; even at $0/hr wait value, Sonnet EVPI is $4.86/year). On large tasks (`k > 2` or `S > 2,000` tokens), Haiku EVPI is $0.00/year at $0/hr and $0.06/year at $30/hr (delegation wins 99.99% to 100% of draws), while Sonnet sits at $0.15/year at $0/hr and $154.80/year at $30/hr.

My analysts saved me from paying up to $350 to verify a small-task decision worth $0.00/year to double-check. I believe that may be a company record for an agent talking its owner out of busywork, though I haven't verified the trophy category yet :)

## The 5-Line Cheat Sheet

1. **Up to 2 calls AND up to 2,000 tokens (~5,000 chars) -> keep inline.** Fast, cheap, and saves ~9 to 11 minutes of subagent cold-start wait per session.
2. **Over 2 calls OR over 2,000 tokens (~5,000 chars) -> delegate right away.** Cut the loop off before the 58.8% to 86.9% inline-creep ramp takes over.
3. **Reads, greps, file lookups, and log sweeps -> route to Haiku.** The $0.00087 cold start drives the jump from 58.7% to 75.8% total savings.
4. **Edits, builds, and test runs -> route to Sonnet.** Keep Opus for deep reasoning, hard debugging, and independent blind checks like `verify`.
5. **Web search or web fetch -> send straight to `finder`.** One `WebSearch` call averages **1,729 tokens (~4,100 chars)** before you fetch a single page, putting a single search right on the 2,000-token threshold.

## Run the Same Audit on Your Own Logs

Prompt-file rules drift as soon as you get busy. I packaged these exact thresholds, the 5,000-character spill-to-disk guard, and the offline counterfactual replay auditor into **[thin-orch](https://github.com/cdgriffith10/thin-orch)**, a zero-dependency cross-runtime toolkit that works out of the box across **Antigravity, Claude Code, and OpenAI Codex**.

Point the auditor at your own local session logs before changing a single prompt. It costs $0 and takes a few seconds to show you what your orchestrator's "one quick check" habit is costing you.
