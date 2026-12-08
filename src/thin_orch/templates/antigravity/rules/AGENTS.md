# Thin Orchestrator Rules

- **Bounded Inline (`<= 2` calls AND `<= 2,000` tokens):** Keep quick checks inline. Beyond 2 calls or 2,000 tokens, delegate immediately via `invoke_subagent`.
- **3-Tier Model Routing:**
  - `flash_lite`: read/grep/lookup/sweep (`recon`)
  - `flash`: edits/builds/tests (`builder`) and web (`finder`)
  - `inherit`: blind checks/reviews/synthesis (`verify`)
- **Web Isolation:** All `search_web`, `read_url_content`, and non-localhost `curl`/`wget` go through `finder` (`Model: "flash"`).
- **Spilled Outputs:** Never re-read an archived spill file in Main; pass its path to a `flash_lite` subagent.
