# Agape Companion — Setup Guide

This guide covers installing Agape Companion, installing and checking Ollama, creating a clean
vault + data layout, configuring the DSH plugin, and the limits you should
know before using it.

Status: Python core, sidecar, CLI, DSH plugin, and the `agape setup` / `agape doctor` helpers are
implemented and covered by the test suite. The cloud-escalation path has not been verified against
the live DeepSeek API (see [Known limitations](#known-limitations)).

## 1. What you need

| Piece | Required? | Notes |
|---|---|---|
| Python 3.11 or newer | Yes | Runtime uses the standard library only; no `pip` dependencies. Developed and tested on Python 3.15.2. |
| Ollama + a local model | For local replies | `agape remember`, `agape recall`, `agape setup`, and `agape doctor` work without it. `agape chat` and `agape weekly-review` need it for local inference. |
| `DEEPSEEK_API_KEY` | Optional | Only for cloud escalation; also requires all three budget caps. |
| DSH | Optional | Needed only for the DSH plugin (tools + the "Agape Companion" model). The CLI works on its own. |

## 2. Install Agape Companion

From the `agape-companion` directory (the folder containing `pyproject.toml`):

```text
python -m pip install .
agape --help
```

That installs the `agape` console command (entry point `agape_companion.cli:main`). The vault
template (`anchors/agape.md`, `runbooks/weekly-review.md`) is packaged inside the Python package,
so a fresh vault works from any directory after installation.

Useful variants:

```text
python -m pip install -e .          # editable install for development
python -m agape_companion.cli --help  # same CLI without the console script
```

Running from the repository without installing needs `src` on `PYTHONPATH`:

```powershell
$env:PYTHONPATH = "src"
python -m agape_companion.cli --help
```

Building a wheel/sdist requires `setuptools>=77` (the build backend declared in `pyproject.toml`).
If that is not available offline, `pip install .` cannot build until the build backend can be
resolved.

## 3. Install Ollama and pull the model

Ollama runs the local model on your own machine. Agape Companion never installs Ollama for you.

| Platform | Install |
|---|---|
| Windows | Download and run the installer from <https://ollama.com/download/windows>. The Ollama app starts the local server. |
| macOS | Download from <https://ollama.com/download/mac>, or `brew install ollama`. |
| Linux | `curl -fsSL https://ollama.com/install.sh \| sh`, then start the service (`systemctl start ollama` on systemd installs, or run `ollama serve`). |

Confirm the server is up and pull the default model:

```text
ollama --version
ollama pull gemma4:e4b
ollama list
ollama ps
```

The server listens on `http://localhost:11434` by default. Check the tags endpoint directly:

```text
curl http://localhost:11434/api/tags
```

```powershell
Invoke-RestMethod http://localhost:11434/api/tags
```

`agape setup` can also run the pull for you, but only when you ask for it and only via an argv
call (no shell):

```text
agape setup --pull-model
```

With the default layout that is `~/.agape-companion` and `~/.agape-companion/vault`. For the optional
custom layout use `agape setup --root ./agape-data --vault-dir ./agape-vault --pull-model`.

If `ollama` is not on `PATH`, setup does not fail the layout; it reports
`"pull": {"status": "unavailable"}` and tells you to run `ollama pull gemma4:e4b` yourself.

### Hardware, latency and cold starts

The default model `gemma4:e4b` is roughly a 5 GB class model. Expectations depend mostly on how much
GPU memory is available:

| Resource | Expectation |
|---|---|
| ~8 GB VRAM class GPU (e.g. RTX 4060 Laptop 8 GB) | Measured: warm replies about **11–15 s**; a **cold load takes about 211–272 s** (first request after the model is unloaded or Ollama just started). |
| Less VRAM or CPU-only | Not measured here. Expect slower answers, possible out-of-memory errors, or Ollama running only part of the model on the GPU. |

Notes:

- "Cold load" includes loading the model into memory; it is not a reply regression.
- Ollama unloads idle models after its keep-alive window (default 5 minutes). After that, the next
  request pays the cold-load cost again.
- The local request timeout defaults to 420 s (the CLI `--local-timeout`, and the plugin's
  `localTimeoutMs: 420000`), which covers the measured cold load. If your machine is slower,
  raise the timeout rather than assuming a hang.
- `agape doctor` only checks that the model is present in `/api/tags`; it does not run a reply.
- The measured numbers above come from one machine and one model tag. Different hardware or a
  different Ollama model will give different numbers.

## 4. Create the install layout: `agape setup`

The simplest flow needs no path flags:

```text
agape setup
agape setup --pull-model
```

`--root` is optional on every CLI command and defaults to `~/.agape-companion`
(`%USERPROFILE%\.agape-companion` on Windows), the same default as the DSH plugin. `--vault-dir`
is optional too; without it the vault is `<root>/vault`. With an explicit `--root`, behaviour is
unchanged.

Keep two directories:

- a **data root** (`--root`): `memory.sqlite3` and `budget.sqlite3`;
- an **Obsidian vault** (`--vault-dir`): Markdown notes, the read-only anchor, and runbook output.

Optional custom layout (paths relative to your shell; later commands take the same flags):

```text
agape setup --root ./agape-data --vault-dir ./agape-vault
agape setup --root ./agape-data --vault-dir ./agape-vault --model gemma4:e4b --pull-model --ollama-host http://localhost:11434
```

What setup does:

- If the vault directory is missing or empty, it copies the packaged template into it, creating
  `anchors/agape.md` and `runbooks/weekly-review.md` (`"vault_status": "created"`).
- If the vault already exists and is non-empty, it **never overwrites**. It checks that the anchor
  is readable and reports `"vault_status": "existing"` (or `"invalid"` if the anchor is missing).
- It initialises the data root via `MemoryStore`, creating the directory and `memory.sqlite3`.
- With `--pull-model`, it runs `ollama pull <model>` as a subprocess argv list (no shell) if
  `ollama` is found on `PATH`. It never installs Ollama.
- It prints one JSON object with `ok`, `vault_status`, `vault_detail`, `data_detail`, paths,
  `read_only_vaults` (resolved read-only external vault paths; setup never writes there), `pull`
  (`requested`, `status`: `not_requested` / `pulled` / `failed` / `unavailable`, plus
  `returncode` and `detail`), and `next_steps`.

Exit codes: `0` when the vault and data root are ready (even if the optional pull was unavailable
or failed — see `pull.status`), `1` when the vault or data root could not be made usable, or when
arguments are invalid.

Without `--vault-dir`, the vault defaults to `<root>/vault`.

## 5. Health check: `agape doctor`

```text
agape doctor
```

With the optional custom layout or explicit settings:

```text
agape doctor --root ./agape-data --vault-dir ./agape-vault
agape doctor --root ./agape-data --vault-dir ./agape-vault --model gemma4:e4b --ollama-host http://localhost:11434
```

Doctor is read-only: it creates no directories and makes no model call. Its only network request
is `GET {ollama-host}/api/tags` with a 2-second timeout and proxies explicitly bypassed. It prints
JSON with a `checks` array and `next_steps`:

| Check | Meaning | Required for `ready`? |
|---|---|---|
| `python` | Python version is at least 3.11 | Yes |
| `vault` | Vault directory exists | Yes |
| `vault_anchor` | `anchors/agape.md` exists and is non-empty | Yes |
| `vault_no_databases` | No `*.sqlite3*` / `*.db` files inside the vault | No (warning + next step) |
| `data_dir` | Data root exists and is writable | Yes |
| `ollama` | `/api/tags` is reachable and returns a model list | Yes |
| `model` | Requested model name is listed by Ollama | Yes |
| `cloud` | Only reports whether `DEEPSEEK_API_KEY` is present; never prints it | No |
| `external_vaults` | Each configured `--read-only-vault` exists and is readable; skippable and never written | No (warning) |

`ready` is `true` and the exit code is `0` only when all required checks pass. Otherwise the exit
code is `1` and `next_steps` names the fix. `cloud.configured` is informational: the local stack
can be ready without any cloud key. `doctor` also returns `read_only_vaults` (configured paths)
and `external_vaults` (per-vault `path`, `exists`, `readable`, `detail`). A missing or unreadable
external vault is reported in `external_vaults` and `next_steps` but does not make the local stack
unready; recall simply skips it until it is available.

## 6. Vault configuration

- Each install gets its **own** vault copied from the template. Do not point Agape at your personal
  Obsidian vault: the template is empty by design and Agape writes notes and plans into its vault.
- Keep SQLite databases out of the vault. `memory.sqlite3` and `budget.sqlite3` belong under the
  data root. `agape doctor` flags databases found inside the vault.
- Template contents:
  - `anchors/agape.md` — the companion anchor, read through the vault API and never writable via
    `Vault.write_note`; the anchor defines the companion's voice and behaviour.
  - `runbooks/weekly-review.md` — the weekly-review runbook.
- `agape weekly-review` writes its plan to `plans/YYYY-MM-DD-weekly-review.md` inside the vault and
  refuses to overwrite an existing plan.
- **Weekly review from chat.** In `agape chat`, an `agape_chat` message, or Agape conversation mode,
  a message starting with `/agape-review` runs that same runbook without leaving chat:
  `/agape-review <notes>` uses the notes you type; `/agape-review` alone reviews your own messages
  across your recent conversations from the last 7 days (oldest first, newest kept within 20,000
  characters of notes; assistant replies, vault notes, old turns, and the command itself are never
  used). It is local-only, never overwrites
  an existing plan, does not store the command or plan as turns, and reports a failed or malformed
  local result without writing anything.
- The CLI accepts `--vault-dir` on every vault-using command. In DSH plugin config, use `root`
  (data) and `vaultDir` (own vault).
- **Two-seat read-only access.** Agape writes only its own vault. Every CLI command that builds
  `Config` (`init`, `setup`, `doctor`, `remember`, `recall`, `chat`, `weekly-review`) accepts
  repeatable `--read-only-vault PATH`; the sidecar accepts the same flags and the plugin uses
  `readOnlyVaults: [...]` (up to 16 non-empty strings, no control characters). External Markdown
  is indexed for recall alongside own notes with provenance `external:<vault_label>/<relative_posix>`,
  accurate line ranges and sha256; own notes keep `<relative_posix>`. Read-only means indexing and
  recall never create, edit or delete files in external vaults (SQLite stays under the data root).
- **Exclusions/confinement.** External `00_Anchors` and `05_Budget_Logbook` folders, hidden
  components (`.obsidian`, `.git`, dot-files), symlinks and symlink escapes are skipped. The
  companion vault still excludes `anchors/` and `runbooks/`. Missing or unreadable external
  vaults are tolerated (skipped; doctor reports an optional warning). No `MemoryStore`/`Vault`
  write or delete API accepts an external vault path.
- **Cloud privacy.** External-vault hits are local-only by default: on a cloud route they are
  removed before the memory context is rendered, and the same filtered hits are returned in
  `reply.memory`; recent turns in the current session are still treated as turns. Local routes
  include external hits normally. Set `--allow-external-memory-to-cloud` on CLI `chat` (or
  `allowExternalMemoryToCloud: true` in plugin config / sidecar flag) to send external excerpts
  to the cloud provider; provenance `external:<label>/...` is then included in the prompt.

## 7. DSH plugin

The plugin lives in `plugin/` (`@agape/companion`). Install that local folder with DSH's plugin
manager (**Plugins → Add plugin**, or `install_bundle` with target `<repo>/plugin`). Do not copy
plugin files into the profile by hand.

The plugin runs `python -m agape_companion.sidecar ...` as one lazy, long-lived child process and
registers five tools: `agape_chat`, `agape_recall`, `agape_remember`, `agape_weekly_review`,
`agape_status`. It also registers the dedicated model **Agape Companion** (provider `agape`, model
`agape-companion`).

### Config keys

Set these in the plugin row's config (see `plugin/cordis.patch.yml` for a complete example):

| Key | What to set |
|---|---|
| `root` | Data root — **absolute path** when set, e.g. `/home/you/agape-data` or `C:\Users\you\agape-data` (must match the `--root` you passed to setup). Omit to use the default `~/.agape-companion`. |
| `vaultDir` | Vault directory — **absolute path** when set, e.g. `/home/you/agape-vault` or `C:\Users\you\agape-vault` (must match `--vault-dir`). Omit to use `<root>/vault`. |
| `readOnlyVaults` | Optional array of external vault paths to index read-only for recall (`--read-only-vault` repeated). Defaults to `[]`; each entry must be a non-empty string, at most 2000 characters, with no control characters; at most 16 entries. Never written. |
| `allowExternalMemoryToCloud` | Boolean, default `false`. `false` keeps external-vault excerpts out of cloud-routed prompts and `reply.memory`; `true` opts in to including them with provenance. |
| `python` | Interpreter that can run the package: the one you installed into with `pip install .`, or one that can import `agape_companion` through `repoSrc`. |
| `host` | Ollama URL, default `http://localhost:11434`. |
| `model` | Local model, default `gemma4:e4b`. Keep it identical to what you pulled and what `agape doctor` checks. |
| `cloudModel` | DeepSeek model, default `deepseek-chat`. |
| `sessionCap` / `dayCap` / `monthCap` | Cloud budget caps. Set all three or none; partial caps are a config error. |
| `localTimeoutMs` / `timeoutMs` | Local and outer timeouts, defaults 420000 / 450000 ms. |
| `init` | `true` passes `--init` to create a fresh vault; refuses a non-empty vault. One-shot — set it back to `false` afterwards. |
| `repoSrc` | Directory prepended to `PYTHONPATH`; defaults to `<plugin>/../src`, which is this repo's `src` when the plugin is linked/installed from this repo. If the plugin folder is copied elsewhere, set this to the absolute path of this repo's `src` folder. |

Plugin `root`, `vaultDir` and `readOnlyVaults` are resolved with `path.resolve()` against the DSH
process's working directory, not the plugin or repo folder. Give **absolute paths** when
overriding them (e.g. `/home/you/agape-data`, `/home/you/agape-vault`,
`/home/you/reference-vault`, or on Windows `C:\Users\you\agape-data`). Defaults are portable:
`root` is `<your home directory>/.agape-companion` (computed from `os.homedir()`),
`vaultDir` is unset which keeps the vault at `<root>/vault`, and `readOnlyVaults` is empty (`[]`).
The bundled patch leaves these path settings commented out, so no external vaults are configured
by default. The relative `./agape-data` paths in the CLI examples are resolved by your shell, so
they are fine for CLI use.

`repoSrc` defaults to `<plugin>/../src`; when the plugin is linked or installed from this repo that
resolves to this repo's `src`, so no extra config is needed. If the plugin folder is copied
elsewhere, set `repoSrc` to the absolute path of this repo's `src` folder, or `pip install .` into
the interpreter named by `python` (an installed package is importable even when the default
`repoSrc` directory does not exist). `python` must be an interpreter that can run the package.
`agape setup` and `agape doctor` should both point at these exact paths before you start DSH.

### Using the model

In the DSH composer model selector (or `/model`), choose **Agape Companion**. Only the latest user
message and a stable session id are sent to the sidecar; the sidecar owns the anchor, memory,
routing, and persistence. The reply arrives as one complete text block (no streaming), and tools
are not forwarded in this mode.

The displayed reply ends with a compact italic status footer, for example
`*— cloud · deepseek / deepseek-chat · 4 memories (1 external) · ¥0.0123*`. Route comes first; a
refusal shows `refuse · cloud not called` instead of provider/model, and the raw routing reason is
never shown. The provider/model part uses whichever of the two exists. The memory count is
`reply.memory.length` (recalled recent turns and vault notes; `1 memory` singular; hits from
external-vault notes add `(M external)`). Cost comes from the sidecar's `reply.cost` and
`reply.currency` and is omitted if either is missing or invalid: `CNY`/`RMB` render as `¥`,
`USD` as `$`, `EUR` as `€`, otherwise `<amount> <CUR>`, with up to 6 decimals and at least 2.
Local and refusal replies report `0.00`; a cloud reply reports the amount actually settled (the
supplied actual cost, otherwise the reserved estimate). The sidecar `chat` reply JSON includes
`cost` and `currency` (the budget currency, `CNY` by default) with those same semantics. The
footer is presentation only, added by the DSH adapter: it is not stored in Agape memory (the
sidecar persists the clean `reply.text`), and DSH title generation carries no route and receives
no footer. The `agape_chat` tool display includes the same cost in its metadata bracket when
present, and displayed usage counts the footer text.

## 8. CLI quickstart

```text
agape setup
agape doctor
agape remember --session demo --role user --text "My priority is to rest on Sunday."
agape recall --query "rest Sunday"
agape chat --session demo --text "Hello there"
agape weekly-review --notes-file notes.txt
```

No `--root` is needed: every command uses `~/.agape-companion` (vault at
`~/.agape-companion/vault`) unless overridden. Optional custom layout inside a project, or anywhere
else — pass the same flags on later commands:

```text
agape setup --root ./agape-data --vault-dir ./agape-vault
agape doctor --root ./agape-data --vault-dir ./agape-vault
agape remember --root ./agape-data --vault-dir ./agape-vault --session demo --role user --text "My priority is to rest on Sunday."
agape recall --root ./agape-data --vault-dir ./agape-vault --query "rest Sunday"
agape chat --root ./agape-data --vault-dir ./agape-vault --session demo --text "Hello there"
```

For DSH plugin config use **absolute** `root` / `vaultDir` paths when overriding them, e.g.
`/home/you/agape-data` and `/home/you/agape-vault`, or omit them for `~/.agape-companion` and
`<root>/vault`. The `./agape-data` paths above are resolved by your CLI shell, not against the
plugin or repo folder.

All commands print JSON. `setup`, `doctor`, `init`, `remember`, and `recall` need no provider
network access (`remember`/`recall` use the local SQLite memory and vault). `chat` uses local
Ollama by default; cloud escalation additionally needs `DEEPSEEK_API_KEY` in the environment and
all three caps (`--session-cap`, `--day-cap`, `--month-cap`). `weekly-review` is local-only. If
you prefer the module form, replace `agape` with `python -m agape_companion.cli` (with `src` on
`PYTHONPATH` or the package installed).

Repeatable `--read-only-vault PATH` works on `init`, `setup`, `doctor`, `remember`, `recall`,
`chat`, and `weekly-review`; `chat` also accepts `--allow-external-memory-to-cloud` (off by
default). External hits are returned by `recall` with `external:<label>/...` provenance and are
included on local routes. Duplicate/near-duplicate turns are collapsed before recall selection
(highest score, then longer text, then newest; across sessions); notes with different provenance
are never collapsed. When turn hits exist, recall reserves up to `ceil(limit/2)` slots and at least
half the token budget (while that quota is below `limit`) for top turn hits before notes fill the
remaining slots by score, then fills leftover slots; weak score-1 greeting/noise turns are skipped
when stronger turn matches exist. `limit` and `token_budget` stay hard caps, so large external
reference sections cannot crowd out direct conversational memory.

## 9. Privacy, permissions and cost

- **Local inference stays local.** The local path talks to Ollama at the configured `--host` /
  `host` (default `http://localhost:11434`).
- **Doctor is minimal.** It reads no keys for output; it reports only whether `DEEPSEEK_API_KEY`
  is set. It makes one `GET /api/tags` request to the configured Ollama host and nothing else.
- **Setup only pulls when asked.** `--pull-model` invokes `ollama pull <model>`; Ollama then
  contacts its model registry. Without the flag, setup makes no network request.
- **No telemetry, no auto-install, no shell.** Setup and doctor reject control characters and
  redact a present `DEEPSEEK_API_KEY` from output. `--pull-model` uses an argv list with
  `shell=False`.
- **Cloud cost.** Local replies consume your hardware and are free of API charges. Cloud
  escalation calls DeepSeek and is paid by your key; requests are refused fail-closed when the key
  is absent or any cap is missing/exhausted. Budget spend is stored under the data root.
- **Vault isolation.** Agape writes only its own configured vault and data root. Other configured
  `read_only_vaults` are read-only evidence: never written, and external anchors/budget folders,
  hidden components and symlink escapes are excluded.
- **External-memory cloud boundary.** External-vault excerpts are excluded from cloud prompts by
  default (and from that cloud reply's `memory`); local Ollama prompts include them. Sending
  them to DeepSeek requires the explicit `allowExternalMemoryToCloud`/`--allow-external-memory-to-cloud`
  opt-in. Recent conversation turns are not classified as external memories.

## 10. Known limitations

- No streaming: local and cloud replies arrive as one complete text block; the plugin emits one
  `text-delta`.
- No tool calling in Agape conversation mode: the sidecar does not accept tool schemas; DSH
  tools are available only when you select another model and call the `agape_*` tools directly.
- Cloud escalation is fail-closed (key + all three caps required) and **not verified live**
  against the DeepSeek API; treat the cloud path as experimental until you have checked it with
  your own key and caps.
- Budget guard bookkeeping is fixed (spend is checked/enforced by the existing guard); it is not a
  dynamically adjustable budget UI.
- Read-only external vault recall is deterministic keyword/section indexing like own notes (no
  embeddings, no LLM); changes are picked up on the next recall/index refresh, and symlinked or
  hidden external content is intentionally not indexed.
- `agape doctor` checks presence, not answer quality or latency; run one `agape chat` to measure
  your own warm/cold latency.
- Setup/doctor do not manage Ollama models beyond an explicit `ollama pull`; unload/keep-alive
  behaviour is controlled by Ollama.
- The weekly review runbook is local-only.
- No document or company-knowledge ingestion; memory comes from turns you store, runbook notes,
  and optional read-only external vaults.

## 11. Troubleshooting

| Symptom | What to check | Fix |
|---|---|---|
| `agape: command not found` | The Python scripts directory is on `PATH` | Use `python -m agape_companion.cli ...`, or add the interpreter's `Scripts` (Windows) / `bin` directory to `PATH`, or reinstall with `python -m pip install .`. |
| `doctor` says `ollama` is not ok | Is Ollama running? Does `curl http://localhost:11434/api/tags` (or `Invoke-RestMethod`) answer? | Start the Ollama app/service (`ollama serve`), or pass the right `--ollama-host` / plugin `host`. |
| `doctor` says the model is missing | `ollama list` | `ollama pull gemma4:e4b` (or pull the exact model you configured), then rerun doctor. |
| First reply takes minutes | Cold load after Ollama starts or after the idle keep-alive unloaded the model | Wait; keep the timeout at 420 s or higher. Keep the model warm or increase Ollama's keep-alive if you use it often. |
| Out-of-memory or very slow replies | VRAM below the ~8 GB class tested here | Use a smaller Ollama model and set the same `--model` and plugin `model`; expect different latency (untested here). |
| Setup refuses the vault | `"vault_status": "invalid"` — the target is non-empty without a readable anchor | Pick a new empty `--vault-dir` for a fresh vault, or point at an existing valid vault. Setup never overwrites. |
| Doctor warns about databases in the vault | `vault_no_databases` lists files | Move the SQLite files into the data root, then point `root` there. |
| Doctor warns an external vault is missing/unreadable | `external_vaults` lists `exists`/`readable` | Optional: fix the path/permissions or remove that `--read-only-vault` / `readOnlyVaults` entry; local recall skips it meanwhile. |
| Plugin sidecar fails to start | `agape doctor` with the same root/vault; is `python` the interpreter that can import `agape_companion`? | Install the package into that interpreter or keep the repo layout for default `repoSrc`; use `init: true` once for a fresh vault, then set it back to `false`. |
| Cloud reply is a refusal / not configured | `DEEPSEEK_API_KEY` in the DSH process environment and all three caps set | Set the key and all three caps; without them local routing still works. |
| Weekly review writes nothing | Is Ollama reachable and the model pulled? Is the plan for that date already present? | Fix the local stack; existing plans are never overwritten — choose another date or path. |
| Weekly review from chat asks for notes | `/agape-review` alone only reads your own messages across your recent conversations from the last 7 days | Put notes after the command: `/agape-review <notes>`. |

## 12. Verify a checkout

```powershell
python -m unittest discover -s tests -v
python -m compileall -q src
```

Plugin tests (Node, no packages): `node --check plugin/index.js plugin/bridge.js plugin/llm.js`
and `node --test plugin/test`.
