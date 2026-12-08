## Thin Orchestration Policy (thin-orch)

- **Bounded Inline (`<= 2` calls AND `<= 2,000` tokens / `~4,800` chars):** Keep tiny checks inline. Delegate anything larger immediately.
- **3-Tier Subagent Routing:**
  - **Fast (`haiku` / `flash_lite` / `gpt-5.4-mini`):** read, grep, glob, count, log sweeps (`recon`).
  - **Mid (`sonnet` / `flash` / `gpt-5.6-sol`):** edits, builds, test runs (`builder`), web lookups (`finder`).
  - **High (`opus` / `inherit` / `gpt-5.6-terra`):** blind verification, reviews, deep synthesis (`verify`).
- **Web Isolation:** Never run direct web search/fetch or external `curl`/`wget` in Main; delegate to `finder`.
- **Spill Files:** When oversized tool output is archived to `<state_dir>/spill/...`, delegate reading it to `recon` instead of reading inline.
