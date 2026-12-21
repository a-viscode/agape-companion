# @agape/companion

Host-only DSH plugin that runs Agape Companion's existing Python stdio sidecar as one lazy,
long-lived child process and exposes five tools to DSH sessions:

| Tool | Sidecar method | Purpose |
|---|---|---|
| `agape_chat` | `chat` | Reply from local Reflex by default; cloud only when routed and budgeted. Check `reply.route` (`local`, `cloud`, `refuse`). |
| `agape_recall` | `recall` | Search companion memory; ranked hits with provenance. |
| `agape_remember` | `remember` | Store one turn (`role`, `content`, optional `session_id`). |
| `agape_weekly_review` | `weekly_review` | Local-only runbook that writes a dated plan into the companion vault. |
| `agape_status` | `ping` + `spend` | Check the sidecar connection, cloud readiness, budget caps and spend totals. |

No JavaScript filesystem writes, network calls, or shell commands. All child spawning uses
`node:child_process.spawn(python, args, { cwd, env, stdio, windowsHide: true })` with an argv array and no shell option.
The child env inherits the DSH process env (`DEEPSEEK_API_KEY` passes through; it is never logged or
accepted as a tool argument), prepends the repo `src` directory to `PYTHONPATH`, and sets `PYTHONUTF8=1`.

## Dedicated model: Agape conversation mode

The plugin injects `llm` in addition to `tools` and registers provider **`agape`** with one catalog model
**`agape-companion`** (display name **Agape Companion**) on `ctx.llm.registerAdapter`. No new config keys are needed.

- **Select it** in the DSH composer model selector (or `/model`): choose **Agape Companion**. The route is
  provider `agape`, model `agape-companion`. The picker lists models from the adapter's `listModels()` catalog;
  `isModelInCatalog('agape', 'agape-companion')` is true, and `resolveModelInfo` returns text-only input with a
  conservative `contextWindow` of 32768 tokens and no reasoning efforts.
- **What is sent:** only the latest user message text and a stable session id go to the sidecar `chat` method
  (`{ text, session_id }`, timeout `timeoutMs`). The session id is `GenerateOptions.sessionId` (the DSH session id)
  when usable; otherwise an opaque `dsh-<sha256-32>` fallback. DSH system prompts, full chat history, tool schemas
  and sampling controls are **not** forwarded: the sidecar owns the Agape anchor, memory, Thalamus routing,
  Reflex/cloud call and persistence, so the Agape anchor is not double-injected.
- **What comes back:** `block-start`, one `text-delta` with the complete reply, `block-end`, `usage`, then
  `finish { kind: 'stop' }`. Replies for `local`, `cloud` and `refuse` routes are all emitted as assistant text;
  a refusal is an honest reply, not a transport error. The sidecar is request/response, so the reply arrives as one
  text delta rather than token-by-token. Usage is an approximation — `ceil(Unicode code points / 4)` for the latest
  user text (input) and the displayed reply text (output, including the status footer), with `totalTokens` their sum — because the sidecar reports no token
  counts; it is not billing data.
- **Status footer:** routed replies append a compact italic footer on its own line after a blank line, e.g.
  `*— local · ollama / gemma4:e4b · 4 memories · ¥0.00*`. Order is route, `provider / model` (or whichever
  exists; omitted for `refuse`, which shows `refuse · cloud not called`), memory count (`reply.memory.length`,
  recalled turns and notes; `1 memory` singular, plus `(M external)` when external-vault notes are included),
  then cost. Cost is formatted from `reply.cost` + `reply.currency` (`CNY`/`RMB` → `¥`, `USD` → `$`, `EUR` → `€`,
  otherwise `<amount> <CUR>`; up to 6 decimals, keeping at least 2), and the segment is omitted when cost or
  currency is missing/invalid. The raw `reason` is never shown. Local and `refuse` replies report `0.00`; `cloud`
  reports the amount actually settled (actual cost when supplied, otherwise the reserved estimate). The footer is
  adapter presentation only: the sidecar persists the clean `reply.text` in Agape memory and the reply body is
  otherwise unchanged. Missing/unknown routes (including DSH title generation) get no footer. The `agape_chat`
  tool's metadata bracket also includes `cost: <formatted>` when present.
- **Failures:** bridge `timeout` → `TIMEOUT`; child/transport failures → `TRANSPORT`; malformed reply →
  `INVALID_RESPONSE`; empty reply → `EMPTY_RESPONSE`; missing user text → `INVALID_REQUEST`; abort → `ABORTED`;
  sidecar-reported errors → `SERVER` with the bridge-sanitized message. Errors carry `code` and `failure` for the
  installed runtime's failure normalizer; nothing logs or echoes env or stderr (the bridge redacts
  `DEEPSEEK_API_KEY` and Bearer tokens).
- **Cancellation:** `GenerateOptions.signal` is passed to `SidecarBridge.request`, which now accepts an optional
  `signal`. An already-aborted call never starts; aborting a queued request removes it; aborting the active request
  rejects it immediately and retires the child (like a timeout) so a late reply is never mismatched.
- **Limitation — no DSH tool calling in this mode:** the sidecar does not implement tool calling, so this model
  always ends with `stop` and ignores `tools`/`toolHistory`. DSH tools remain usable through the five `agape_*`
  tools when another model is selected. This DSH build's `LlmModelInfo` has no tools-capability flag.
- **Weekly review from chat:** a message whose first token is `/agape-review` is handled by the sidecar's `chat`
  route. Notes after the command are used directly; `/agape-review` alone reviews the user's own messages across
  their recent conversations from the last 7 days (up to 20,000 characters, oldest first; assistant replies,
  vault notes, older turns, and the command itself are excluded). It calls the local provider only, writes
  `plans/YYYY-MM-DD-weekly-review.md` (never overwriting)
  and returns the plan and path as a normal `local` reply with zero cost. The command and plan are not persisted as
  turns. `reply.memory` carries the user turns used as recap notes (empty for inline notes), so the status footer
  counts them. A message that mentions `/agape-review` later in the text stays ordinary chat.

## Config

`cordis.patch.yml` inserts row `agape-companion` (`@agape/companion`). Defaults:

| Key | Default | Notes |
|---|---|---|
| `root` | `~/.agape-companion` (from `os.homedir()`) | Install data directory (`memory.sqlite3`, `budget.sqlite3`). `apply()` never creates it; sidecar `--init` does. When overriding, use an **absolute path** (e.g. `/home/you/agape-data` or `C:\Users\you\agape-data`): `root` is resolved with `path.resolve()` against the DSH process cwd, not the repo. |
| `vaultDir` | unset (`null`) | Optional separate Obsidian vault path (`--vault-dir`). Unset keeps `<root>/vault`. When set, use an **absolute path** (e.g. `/home/you/agape-vault` or `C:\Users\you\agape-vault`) for the same reason. |
| `readOnlyVaults` | `[]` | Optional array of up to 16 vault paths (`--read-only-vault` repeated; each entry is trimmed, non-empty, at most 2000 characters, no control characters; resolved with `path.resolve()`). Indexed read-only for recall with `external:<label>/...` provenance. Never written. External `00_Anchors`, `05_Budget_Logbook`, hidden components and symlink escapes are excluded. |
| `allowExternalMemoryToCloud` | `false` | Boolean. When `false` (default), external-vault hits are omitted from cloud-routed prompts and from that reply's `memory`; local routes include them. `true` forwards `--allow-external-memory-to-cloud` and opts in to sending external excerpts to the cloud provider. |
| `python` | `python` | Executable name/path (no shell). Must be an interpreter that can run the package: the one installed with `pip install .`, or one that can import `agape_companion` through `repoSrc`. |
| `host` | `http://localhost:11434` | Ollama URL passed to `--host`. |
| `model` | `gemma4:e4b` | Local Ollama model (`--model`). |
| `cloudModel` | `deepseek-chat` | DeepSeek model (`--cloud-model`). |
| `baseUrl` | unset | Optional DeepSeek API base URL (`--base-url`). |
| `sessionCap` / `dayCap` / `monthCap` | unset | Cloud budget caps (`--session-cap`, `--day-cap`, `--month-cap`). Set all three or none; partial caps are a config error. |
| `currency` | `CNY` | Budget currency label. |
| `timeoutMs` | `450000` | Outer bridge timeout for `chat` / `weekly_review` (also upper bound for the others). Status uses at most 15 s; remember/recall at most 60 s. Keep it >= `localTimeoutMs`. |
| `localTimeoutMs` | `420000` | Local Ollama timeout in ms (`--local-timeout` seconds). 420 s covers the measured ~273 s cold load of `gemma4:e4b`. |
| `init` | `false` | Pass `--init` to create a fresh vault; refuses a non-empty vault (one-shot — set back to `false` after first run). |
| `repoSrc` | `<plugin>/../src` | Python source dir on `PYTHONPATH`; relative values resolve from the plugin folder. The default resolves to this repo's `src` when the plugin is linked/installed from this repo. If the plugin folder is copied elsewhere, set `repoSrc` to the absolute path of this repo's `src` folder. |

Cloud escalation requires `DEEPSEEK_API_KEY` in the DSH process environment **and** all three caps; without
them the sidecar still serves local routing and `/spend` reports `configured: false`.

External vault access is read-only: Agape writes only its own `vaultDir` and data root. The sidecar `ping`
result includes `read_only_vaults` as a count and `allow_external_memory_to_cloud` as a boolean (not external paths).

`root`, `vaultDir` and `readOnlyVaults` are resolved with `path.resolve()` against the DSH process's
working directory, not this repo: use **absolute paths** for all three when overriding them (e.g.
`/home/you/agape-data`, `/home/you/agape-vault`, `/home/you/reference-vault`), or leave them unset
for the portable defaults (`~/.agape-companion`, `<root>/vault`, `[]`). `repoSrc` defaults to
`<plugin>/../src`; if the plugin folder is copied elsewhere, set `repoSrc` to the absolute path of
this repo's `src` folder. `python` must be an interpreter that can run the package.

## Install

Install the `plugin/` directory with DSH's plugin manager (`install_bundle` target `<repo>/plugin`,
or **Plugins → Add plugin**). Do not copy files into the profile. Then start a new session with Ollama running for
`agape_chat`; verify `agape_status` first.

## Protocol notes

- Requests are queued and sent one at a time; the timeout starts when the request is written.
- stdout is framed on newlines with a bounded buffer (8 MiB), UTF-8-safe chunk decoding, response-id matching,
  blank-line tolerance and stray-id ignoring. Non-JSON/corrupt stdout rejects the in-flight request and retires the child.
- Child error/exit rejects the in-flight request with a sanitised stderr tail; the next request respawns lazily.
  Repeated start failures are bounded (3 consecutive starts without a successful response), then queued/new
  requests get `child_unavailable` instead of a spawn loop.
- `dispose()` (called from plugin cleanup) rejects pending/queued work, ends stdin, and kills a child that does not exit.
- Error messages redact the process API key and `Bearer` tokens and escape control characters.

## Tests

From `agape-companion` (stdlib Node only, no packages):

```text
node --check plugin/index.js plugin/bridge.js plugin/llm.js
node --test plugin/test
```

`plugin/test/bridge.test.mjs` uses a throwaway Node fixture sidecar over real pipes; `tools.test.mjs` uses a fake
bridge; `integration.test.mjs` runs the real Python sidecar (`ping`, `remember`, `recall`, `spend`) against a temp
vault created with `--init` in the OS temp dir. `plugin/test/llm.test.mjs` covers the provider adapter with a fake
bridge plus real-bridge abort/redaction tests. No network or real runtime vault is touched.
