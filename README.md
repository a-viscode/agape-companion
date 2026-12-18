# Agape Companion

**Not a tool. A companion.**

A free, self-hosted, local-first companion that is honest with care. It remembers through its own
persistent vault, applies runbook discipline when you ask it to act, and keeps you in charge of
where it runs and what it costs. Local replies come from Ollama on your own machine. An optional
cloud route, capped by budget, exists for the questions you choose to escalate.

Start with [docs/SETUP.md](docs/SETUP.md) for the full install guide, config reference, privacy
notes, and troubleshooting.

## What it is

- **A companion anchored in Agape.** Love is honesty conveyed well: no flattery or appeasement,
  truth with care. Its voice is warm, direct, and plainspoken.
- **A local CLI and stdio sidecar.** `agape setup`, `agape doctor`, `agape remember`, `agape recall`,
  `agape chat`, and `agape weekly-review` all produce JSON output. The sidecar is a thin JSON-lines
  process adapter over stdin/stdout.
- **A DSH plugin.** It exposes five tools (`agape_chat`, `agape_recall`, `agape_remember`,
  `agape_weekly_review`, `agape_status`) and registers a dedicated model, **Agape Companion**
  (provider `agape`, model `agape-companion`).
- **Its own vault.** Every install is copied from an empty Markdown template; notes, memories, and
  weekly plans live there. A separate data root holds `memory.sqlite3` and `budget.sqlite3`.
- **Two-seat, read-only access.** Agape writes only to its own vault. Additional Obsidian vaults
  configured as read-only are indexed for recall with `external:<label>/...` provenance and are
  never modified. Their anchors, budget folders, hidden files, and symlinks are excluded.
- **Memory quality.** Recall drops duplicate and near-duplicate turns. It also reserves part of
  the result set and token budget for direct conversational memories before notes fill the rest,
  so large reference vaults cannot crowd out what you told it.

The first demo shows what the companion is for. It recalls a priority from a prior session without
you repeating it. It also tells a hard truth with care instead of agreeing, and turns raw notes
into a structured weekly review.

## How it works

A Python 3.11+ standard-library core owns the companion anchor, memory retrieval and provenance,
Thalamus routing, budget enforcement, and runbook validation and persistence. Ollama is the default
local provider. Cloud escalation uses DeepSeek and is refused unless `DEEPSEEK_API_KEY` is set and
all three budget caps are present. The DSH plugin spawns the Python sidecar as one lazy, long-lived
child process, sends one request at a time, and registers the tools plus the model provider. See
[plugin/README.md](plugin/README.md) for the tool and model behaviour.

## Install and quickstart

Requires Python 3.11 or newer. Ollama is needed for local replies.

```text
python -m pip install .
agape setup
ollama pull gemma4:e4b
agape doctor
agape remember --session demo --role user --text "My priority is to rest on Sunday."
agape recall --query "rest Sunday"
agape chat --session demo --text "Hello there"
agape weekly-review --notes-file notes.txt
```

No `--root` is needed: every CLI command defaults to the same data root as the DSH plugin,
`~/.agape-companion` (`%USERPROFILE%\.agape-companion` on Windows), with the vault at
`~/.agape-companion/vault`. `agape setup --pull-model` runs `ollama pull gemma4:e4b` for you.

For a custom layout with data and vault inside a project, relative to your shell:

```text
agape setup --root ./agape-data --vault-dir ./agape-vault
agape remember --root ./agape-data --vault-dir ./agape-vault --session demo --role user --text "My priority is to rest on Sunday."
```

From a checkout without installing, put `src` on `PYTHONPATH` (PowerShell:
`$env:PYTHONPATH = "src"`) and replace `agape` with `python -m agape_companion.cli`.

- `agape setup` creates the data root and copies the packaged vault template when the vault is
  missing or empty. It never overwrites a non-empty vault. With `--pull-model`, it explicitly runs
  `ollama pull <model>` as an argv list with no shell; Ollama itself is never installed for you.
- `agape doctor` is read-only. It prints JSON checks for Python, vault, anchor, data root, Ollama
  `/api/tags`, model presence, optional read-only external vaults, and whether `DEEPSEEK_API_KEY`
  is set (it never prints the key). Exit code `0` means the local stack is ready; no model call is
  made. Missing or unreadable external vaults are optional warnings and do not make the stack unready.
- `--root` is optional on every subcommand and defaults to `~/.agape-companion`; without
  `--vault-dir`, the vault defaults to `<root>/vault`. When overriding `root` or `vaultDir` in DSH
  plugin config, pass **absolute paths**, since they resolve against the DSH working directory.
  Leave them unset for the same portable defaults.
- **Read-only external vaults.** Pass repeatable `--read-only-vault PATH` to `init`, `setup`,
  `doctor`, `remember`, `recall`, `chat`, or `weekly-review`. External Markdown is indexed
  alongside your own notes with provenance `external:<label>/<relative_posix>`. External
  `00_Anchors` and `05_Budget_Logbook` folders, hidden components (`.obsidian`, `.git`, dot-files),
  symlinks, and symlink escapes are skipped. The companion vault still excludes `anchors/` and
  `runbooks/`. `setup` includes `read_only_vaults` in its output and never writes there; `doctor`
  reports `read_only_vaults` and `external_vaults` (`path`, `exists`, `readable`, `detail`).
- **Retrieval quality.** Both `limit` and `token_budget` remain hard caps. Before applying them,
  recall collapses duplicate or near-duplicate turns: exact normalized text, or token-set Jaccard
  >= 0.9 (a shared-token overlap ratio). It keeps the highest score, then the longer text, then the
  newest turn across sessions. Notes with distinct provenance are never collapsed against each
  other. When turns match, up to `ceil(limit/2)` slots and at least half the token budget (while
  that quota is below `limit`) are reserved for top turn hits before notes fill remaining slots by
  score, so large external references cannot crowd out direct conversational memory. Weak score-1
  greeting/noise turns are skipped when stronger turn matches exist.
- On an RTX 4060 Laptop with 8 GB, `gemma4:e4b` (~5 GB class) measured **11–15 s warm** and
  **211–272 s cold load**. Other hardware varies. Cold load is why the default local timeout is
  420 s. Details and config keys are in [docs/SETUP.md](docs/SETUP.md).

## Connect it to DSH

Install the `plugin/` directory through DSH's plugin manager (**Plugins → Add plugin**, or
`install_bundle` with target `<repo>/plugin`). Defaults are portable: the data root is
`~/.agape-companion` (from `os.homedir()`) and the vault stays at `<root>/vault` unless `vaultDir`
is set.

Plugin config `root`, `vaultDir`, and `readOnlyVaults` resolve against the DSH process's working
directory, not this repo. Give them **absolute paths** (for example `/home/you/agape-data`,
`/home/you/agape-vault`, `/home/you/reference-vault`, or on Windows `C:\Users\you\agape-data` and
`C:\Users\you\agape-vault`), or leave them unset to use the portable defaults
(`~/.agape-companion`, `<root>/vault`, `[]`). `readOnlyVaults` takes up to 16 external vault paths.
Each must be a non-empty string of at most 2000 characters with no control characters.

`allowExternalMemoryToCloud` defaults to `false`, which keeps external-vault excerpts out of cloud
prompts and out of that reply's `memory`; local routes include them. Set it to `true` (CLI
`--allow-external-memory-to-cloud`) to opt in to sending external excerpts to the cloud provider.

`python` must be an interpreter that can run the package: the one you ran `pip install .` into, or
one that can import `agape_companion` through `repoSrc`. `repoSrc` defaults to `<plugin>/../src`;
when the plugin is linked or installed from this repo, that resolves to this repo's `src`. If the
plugin folder is copied elsewhere, set `repoSrc` to the absolute path of this repo's `src` folder.
The Ollama host defaults to `http://localhost:11434`. Select **Agape Companion** in the composer
model selector or with `/model`, then check `agape_status` before your first chat. The full config
table is in [plugin/README.md](plugin/README.md) and [docs/SETUP.md](docs/SETUP.md).

Each Agape-model conversation reply ends with a compact italic status footer rendered by the DSH
adapter, for example `*— local · ollama / gemma4:e4b · 4 memories · ¥0.00*`. The route comes first,
then `provider / model` when available. A refusal shows `cloud not called`, never the raw routing
reason. Next is the count of recalled memories from recent turns and notes (`1 memory` singular),
plus `(M external)` when external-vault notes are included. Last is the reported reply cost in the
budget currency.

Cost is formatted from `reply.cost` + `reply.currency`: `CNY`/`RMB` → `¥`, `USD` → `$`,
`EUR` → `€`, otherwise `<amount> <CUR>`, with up to 6 decimals and at least 2. The cost segment is
omitted when either value is missing or invalid. Local and refusal replies report `0.00`; a cloud
reply reports the amount actually settled (the supplied actual cost, otherwise the reserved
estimate).

The footer is adapter presentation only. The sidecar persists the clean `reply.text` in Agape
memory, so the footer is not stored. DSH title generation carries no route and receives no footer.
The `agape_chat` tool's metadata bracket includes `cost: <formatted>` when present, and displayed
usage counts the footer text.

**Weekly review from chat.** In Agape conversation mode, or in any `agape chat` / `agape_chat`
message, start a message with `/agape-review` to run the weekly-review runbook without switching
tools. `/agape-review <notes>` uses the notes you type. `/agape-review` alone uses your own
messages across your recent conversations from the last 7 days, oldest first, with the newest kept
within 20,000 characters of notes. It never includes assistant replies, vault notes, older turns,
or the command itself.

It runs on the local provider only, writes `plans/YYYY-MM-DD-weekly-review.md`, and returns the
plan plus its path. The command and the plan are not stored as memory turns. An existing plan is
never overwritten. A failed or malformed local output writes nothing and says so. A message that
mentions the command mid-sentence stays ordinary chat.

## Sidecar (JSON lines)

```text
python -m agape_companion.sidecar --root ./agape-data --init
python -m agape_companion.sidecar --root ./agape-data
```

One request per line on stdin: `{"id": <str|int>, "method": <str>, "params": {...}}`. One response
per line on stdout: `{"id": ..., "ok": true, "result": ...}` or
`{"id": <same or null>, "ok": false, "error": {"code": "...", "message": "..."}}`. Methods are
`ping`, `remember`, `recall`, `chat`, `weekly_review`, and `spend`. Input lines are capped at 1 MiB,
and stdout carries protocol JSON only. See [docs/SETUP.md](docs/SETUP.md) and `plugin/README.md`
for flags and error codes.

The sidecar also accepts repeatable `--read-only-vault PATH` and `--allow-external-memory-to-cloud`.
`ping` reports `root` as the data root, `vault` as the actual own-vault path, `read_only_vaults` as
a count, and `allow_external_memory_to_cloud` as a boolean (not external paths).

The `chat` reply JSON includes `cost` (a number) and `currency` (the budget currency, `CNY` by
default). Local and refusal replies report `0.0`, while a cloud reply reports the amount actually
settled (the supplied actual cost, otherwise the reserved estimate).

## Tests

```text
python -m unittest discover -s tests -v
python -m compileall -q src
node --check plugin/index.js plugin/bridge.js plugin/llm.js
node --test plugin/test
```

The Python suite uses only `unittest`. The plugin tests use Node's built-in test runner with no
packages. Run both from the repository root.

## Privacy and cost

- **Local inference stays local.** The local path talks only to the Ollama host you configure
  (default `http://localhost:11434`). Local replies use your hardware and incur no API charges.
- **No telemetry, no auto-install, no shell.** Setup and doctor reject control characters and
  redact a present `DEEPSEEK_API_KEY` from output. `--pull-model` uses an argv list with
  `shell=False`; nothing is pulled unless you ask.
- **Cloud is opt-in and paid by your key.** Escalation requires `DEEPSEEK_API_KEY` in the
  environment and all three caps (`--session-cap`, `--day-cap`, `--month-cap`; plugin `sessionCap`,
  `dayCap`, `monthCap`). Requests fail closed: when the key is absent or any cap is missing or
  exhausted, they are refused. Spend is recorded under the data root.
- **Reported cost is the sidecar's number.** The reply footer and the `agape_chat` metadata show
  `reply.cost` in `reply.currency`, as display values from the sidecar, not a live balance readout.
  A cloud reply's cost is the settled amount (actual cost when supplied, otherwise the reserved
  estimate); local and refusal replies show `0.00`. Missing or invalid values omit the cost segment
  rather than showing a guess. The footer itself is not stored in Agape memory.
- **Vault isolation.** Each install gets its own vault; the core writes only to that vault and the
  data root and ships with an empty template. Vaults configured as read-only are indexed for recall
  but never written; missing or unreadable ones are skipped. Keep SQLite files out of the vault.
- **External-memory cloud boundary.** External-vault excerpts are local-only by default. On a cloud
  route, they are removed before the memory context is rendered and from that reply's `memory`.
  Sending them to DeepSeek requires the explicit `--allow-external-memory-to-cloud` /
  `allowExternalMemoryToCloud: true` opt-in. Recent conversation turns are not classified as
  external memories.

## Limitations

- **No streaming.** Local and cloud replies arrive as one complete text block, and the plugin emits
  one `text-delta`.
- **No tool calling in Agape conversation mode.** The sidecar does not accept tool schemas. The
  `agape_*` tools remain available when you select another DSH model.
- **Cloud is experimental and bring-your-own-key.** It is fail-closed, but not verified against the
  live DeepSeek API in this release; check it with your own key and caps.
- **Local inference needs your own GPU.** Expect slower replies, partial GPU offload, or
  out-of-memory errors below the ~8 GB VRAM class tested here. `gemma4:e4b` latency was measured on
  one machine and one model tag.
- **Read-only external recall is deterministic keyword/section indexing, not semantic search.**
  Like own-note indexing, it uses no embeddings and no LLM; changes are picked up on the next
  recall or index refresh. Symlinked or hidden external content is intentionally not indexed.
  Missing or unreadable external vaults are tolerated: they are skipped, with an optional doctor
  warning. There is no document or company-knowledge ingestion. Memory comes from turns you store,
  runbook notes, and configured read-only vaults.
- The weekly-review runbook is local-only. Budget caps are enforced, but there is no dynamic budget
  UI. `agape doctor` checks presence, not answer quality or latency.
- **Weekly review from chat is the `/agape-review` command, not tool calling.** The recap uses only
  your own messages from the last 7 days across your recent conversations: up to 20,000 characters
  of notes, with the newest kept. It never includes assistant replies, vault notes, older turns,
  or the command itself. Put your notes after the command when you want different source material.

## License

MIT. See [LICENSE](LICENSE). Copyright (c) 2026 Agape Companion contributors.

Created by Darell Joshua ([A_Viscode](https://github.com/a-viscode)).
