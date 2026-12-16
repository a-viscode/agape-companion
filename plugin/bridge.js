/**
 * SidecarBridge — owns one long-lived Agape Companion Python sidecar child.
 *
 * Protocol (src/agape_companion/sidecar.py): one JSON request per line on
 * stdin `{id, method, params}`, one JSON response per line on stdout
 * `{id, ok:true, result}` or `{id, ok:false, error:{code, message}}`. stdout is
 * protocol only; stderr is diagnostics. Nothing here logs the child env.
 */

import { spawn as nodeSpawn } from 'node:child_process'
import path from 'node:path'
import { StringDecoder } from 'node:string_decoder'

export const DEFAULT_TIMEOUT_MS = 450000
export const DEFAULT_MAX_BUFFER_BYTES = 8 * 1024 * 1024
export const DEFAULT_STDERR_LIMIT_BYTES = 8192
export const DEFAULT_MAX_CONSECUTIVE_FAILURES = 3
const MAX_ERROR_CHARS = 500
const MAX_TIMEOUT_MS = 3600000
const BEARER_RE = /\bBearer\s+[^\s,;"']+/gi

/** Error with a stable code and an already sanitised, bounded message. */
export class BridgeError extends Error {
  constructor(code, message) {
    super(typeof message === 'string' ? message : String(message ?? 'sidecar error'))
    this.name = 'BridgeError'
    this.code = typeof code === 'string' && code.length > 0 ? code : 'bridge_error'
  }
}

/**
 * Redact configured secrets and Bearer tokens, escape control characters and
 * truncate. Used for everything that can reach a caller-visible message.
 */
export function sanitizeText(value, secrets = [], maxChars = MAX_ERROR_CHARS) {
  let out = value === null || value === undefined ? '' : String(value)
  for (const secret of secrets) {
    if (typeof secret === 'string' && secret.length > 0) out = out.split(secret).join('[redacted]')
  }
  out = out.replace(BEARER_RE, 'Bearer [redacted]')
  let escaped = ''
  for (const char of out) {
    const code = char.codePointAt(0)
    if (code <= 0x1f || (code >= 0x7f && code <= 0x9f)) {
      escaped += `\\u${code.toString(16).padStart(4, '0')}`
    } else {
      escaped += char
    }
  }
  if (escaped.length > maxChars) escaped = `${escaped.slice(0, Math.max(0, maxChars - 3))}...`
  return escaped
}

function collectSecrets(env) {
  const raw = env !== null && typeof env === 'object' && typeof env.DEEPSEEK_API_KEY === 'string'
    ? env.DEEPSEEK_API_KEY
    : ''
  return [...new Set([raw, raw.trim()].filter((secret) => secret.length > 0))]
}

function positiveInt(value, fallback) {
  return typeof value === 'number' && Number.isFinite(value) && value > 0 ? Math.trunc(value) : fallback
}

function normalizeTimeout(value, fallback) {
  if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) return fallback
  return Math.min(Math.trunc(value), MAX_TIMEOUT_MS)
}

/**
 * Deterministic argv for `python -m agape_companion.sidecar ...`. Values are
 * passed as separate argv entries (never through a shell).
 */
export function buildSidecarArgs(config) {
  const cfg = config !== null && typeof config === 'object' ? config : {}
  const required = (key) => {
    const value = cfg[key]
    if (typeof value !== 'string' || value.trim() === '') {
      throw new BridgeError('invalid_config', `config.${key} must be a non-empty string`)
    }
    return value.trim()
  }
  const root = required('root')
  const host = required('host')
  const model = required('model')
  const cloudModel = required('cloudModel')
  const args = [
    '-m', 'agape_companion.sidecar',
    '--root', root,
    '--host', host,
    '--model', model,
    '--cloud-model', cloudModel,
  ]
  const baseUrl = typeof cfg.baseUrl === 'string' && cfg.baseUrl.trim() !== '' ? cfg.baseUrl.trim() : null
  if (baseUrl !== null) args.push('--base-url', baseUrl)
  const caps = [cfg.sessionCap, cfg.dayCap, cfg.monthCap]
  const hasCaps = caps.every((value) => typeof value === 'number' && Number.isFinite(value) && value > 0)
  const anyCaps = caps.some((value) => value !== null && value !== undefined)
  if (anyCaps && !hasCaps) {
    throw new BridgeError('invalid_config', 'sessionCap, dayCap and monthCap must all be positive numbers')
  }
  if (hasCaps) {
    args.push(
      '--session-cap', String(cfg.sessionCap),
      '--day-cap', String(cfg.dayCap),
      '--month-cap', String(cfg.monthCap),
    )
  }
  const currency = typeof cfg.currency === 'string' && cfg.currency.trim() !== '' ? cfg.currency.trim() : 'CNY'
  args.push('--currency', currency)
  if (typeof cfg.localTimeoutMs === 'number' && Number.isFinite(cfg.localTimeoutMs) && cfg.localTimeoutMs > 0) {
    args.push('--local-timeout', String(cfg.localTimeoutMs / 1000))
  }
  const vaultDir = typeof cfg.vaultDir === 'string' && cfg.vaultDir.trim() !== '' ? cfg.vaultDir.trim() : null
  if (vaultDir !== null) args.push('--vault-dir', vaultDir)
  if (cfg.readOnlyVaults !== undefined && cfg.readOnlyVaults !== null) {
    if (!Array.isArray(cfg.readOnlyVaults)) {
      throw new BridgeError('invalid_config', 'readOnlyVaults must be an array of non-empty strings')
    }
    for (const entry of cfg.readOnlyVaults) {
      if (typeof entry !== 'string' || entry.trim() === '') {
        throw new BridgeError('invalid_config', 'readOnlyVaults entries must be non-empty strings')
      }
      args.push('--read-only-vault', entry.trim())
    }
  }
  if (
    cfg.allowExternalMemoryToCloud !== undefined
    && cfg.allowExternalMemoryToCloud !== null
    && typeof cfg.allowExternalMemoryToCloud !== 'boolean'
  ) {
    throw new BridgeError('invalid_config', 'allowExternalMemoryToCloud must be a boolean')
  }
  if (cfg.allowExternalMemoryToCloud === true) args.push('--allow-external-memory-to-cloud')
  if (cfg.init === true) args.push('--init')
  return args
}

export class SidecarBridge {
  constructor(options) {
    this._python = options.python
    this._args = options.args
    this._cwd = options.cwd
    this._env = options.env
    this._secrets = options.secrets ?? []
    this._spawnImpl = options.spawnImpl
    this._defaultTimeoutMs = options.defaultTimeoutMs
    this._maxBufferBytes = options.maxBufferBytes
    this._stderrLimitBytes = options.stderrLimitBytes
    this._maxStarts = options.maxConsecutiveFailures
    this._child = null
    this._decoder = null
    this._stdoutBuffer = ''
    this._stderrTail = ''
    this._active = null
    this._queue = []
    this._nextId = 0
    this._startsWithoutSuccess = 0
    this._disposed = false
    this._disposePromise = null
  }

  /** PID of the current child, or null. Useful for diagnostics and tests. */
  get pid() {
    return this._child !== null && typeof this._child.pid === 'number' ? this._child.pid : null
  }

  get disposed() {
    return this._disposed
  }

  /**
   * Send one request. Requests are queued and written one at a time; the
   * per-request timeout starts when the request is written to the child.
   * `options.signal` (an AbortSignal) is optional: aborting retires a queued
   * request immediately, and aborting the active request rejects it at once
   * and retires the child (like a timeout) so a late reply is never mismatched.
   */
  request(method, params, options = {}) {
    if (this._disposed) return Promise.reject(new BridgeError('disposed', 'sidecar bridge has been disposed'))
    if (typeof method !== 'string' || method.trim() === '') {
      return Promise.reject(new BridgeError('invalid_request', 'method must be a non-empty string'))
    }
    let safeParams = params
    if (safeParams === undefined || safeParams === null) safeParams = {}
    if (typeof safeParams !== 'object' || Array.isArray(safeParams)) {
      return Promise.reject(new BridgeError('invalid_params', 'params must be a JSON object'))
    }
    const timeoutMs = normalizeTimeout(options !== null && typeof options === 'object' ? options.timeoutMs : undefined, this._defaultTimeoutMs)
    const signal = options !== null && typeof options === 'object' && options.signal !== undefined && options.signal !== null
      ? options.signal
      : null
    if (signal !== null && (typeof signal !== 'object' || typeof signal.addEventListener !== 'function' || typeof signal.aborted !== 'boolean')) {
      return Promise.reject(new BridgeError('invalid_params', 'options.signal must be an AbortSignal'))
    }
    if (signal !== null && signal.aborted) {
      return Promise.reject(new BridgeError('aborted', 'sidecar request was aborted'))
    }
    return new Promise((resolve, reject) => {
      const entry = { method: method.trim(), params: safeParams, timeoutMs, signal, onAbort: null, settled: false }
      const finish = (settle, value) => {
        if (entry.settled) return
        entry.settled = true
        if (entry.onAbort !== null) {
          signal.removeEventListener('abort', entry.onAbort)
          entry.onAbort = null
        }
        settle(value)
      }
      entry.resolve = (value) => finish(resolve, value)
      entry.reject = (error) => finish(reject, error)
      if (signal !== null) {
        entry.onAbort = () => this._onAbort(entry)
        signal.addEventListener('abort', entry.onAbort, { once: true })
      }
      this._queue.push(entry)
      this._pump()
    })
  }

  ping() {
    return this.request('ping', {})
  }

  /** Alias for dispose(), for callers that think in terms of closing a resource. */
  close() {
    return this.dispose()
  }

  dispose() {
    if (this._disposePromise !== null) return this._disposePromise
    this._disposed = true
    const child = this._child
    this._child = null
    this._decoder = null
    this._stdoutBuffer = ''
    if (this._active !== null) {
      const active = this._active
      this._active = null
      clearTimeout(active.timer)
      active.entry.reject(new BridgeError('disposed', 'sidecar bridge was disposed before the request completed'))
    }
    while (this._queue.length > 0) {
      this._queue.shift().reject(new BridgeError('disposed', 'sidecar bridge was disposed before the request completed'))
    }
    if (child === null) {
      this._disposePromise = Promise.resolve()
      return this._disposePromise
    }
    this._disposePromise = new Promise((resolve) => {
      let finished = false
      let killTimer = null
      let hardTimer = null
      const finish = () => {
        if (finished) return
        finished = true
        clearTimeout(killTimer)
        clearTimeout(hardTimer)
        resolve()
      }
      if (child.exitCode !== null && child.exitCode !== undefined) {
        finish()
        return
      }
      if (child.signalCode !== null && child.signalCode !== undefined) {
        finish()
        return
      }
      child.once('exit', finish)
      child.once('close', finish)
      child.once('error', finish)
      try {
        child.stdin?.end?.()
      } catch {
        // The pipe may already be gone.
      }
      killTimer = setTimeout(() => {
        try {
          if (child.exitCode === null && child.signalCode === null) child.kill()
        } catch {
          // Already dead.
        }
      }, 400)
      hardTimer = setTimeout(() => {
        try {
          child.kill()
        } catch {
          // Already dead.
        }
        setTimeout(finish, 150)
      }, 1200)
    })
    return this._disposePromise
  }

  // -- internals ----------------------------------------------------------

  _pump() {
    if (this._disposed || this._active !== null) return
    while (this._queue.length > 0) {
      if (this._child === null) {
        if (this._startsWithoutSuccess >= this._maxStarts) {
          this._queue.shift().reject(new BridgeError(
            'child_unavailable',
            'the Python sidecar failed to start repeatedly; check python, root, budget caps and init',
          ))
          continue
        }
        let child = null
        try {
          child = this._spawnChild()
        } catch (error) {
          this._startsWithoutSuccess += 1
          this._queue.shift().reject(new BridgeError(
            'spawn_failed',
            `could not start the Python sidecar: ${sanitizeText(error?.message ?? error, this._secrets)}`,
          ))
          continue
        }
        if (child === null) {
          this._startsWithoutSuccess += 1
          this._queue.shift().reject(new BridgeError('spawn_failed', 'could not start the Python sidecar'))
          continue
        }
      }
      this._send(this._child, this._queue.shift())
      return
    }
  }

  _spawnChild() {
    const child = this._spawnImpl(this._python, [...this._args], {
      cwd: this._cwd,
      env: this._env,
      stdio: ['pipe', 'pipe', 'pipe'],
      windowsHide: true,
    })
    if (child === null || typeof child !== 'object') return null
    this._startsWithoutSuccess += 1
    this._child = child
    this._decoder = new StringDecoder('utf8')
    this._stdoutBuffer = ''
    this._stderrTail = ''
    child.stdin?.on?.('error', () => {})
    child.stdout?.on?.('error', () => {})
    child.stderr?.on?.('error', () => {})
    child.stdout?.on?.('data', (chunk) => this._onStdout(child, chunk))
    child.stderr?.on?.('data', (chunk) => this._onStderr(child, chunk))
    child.on?.('error', (error) => this._onChildError(child, error))
    child.on?.('exit', (code, signal) => this._onExit(child, code, signal))
    return child
  }

  _send(child, entry) {
    if (child === null || this._child !== child) {
      // The child died between the queue check and the write; retry the same entry.
      this._queue.unshift(entry)
      this._pump()
      return
    }
    const id = ++this._nextId
    let line
    try {
      line = `${JSON.stringify({ id, method: entry.method, params: entry.params })}\n`
    } catch {
      entry.reject(new BridgeError('invalid_params', 'request could not be serialized as JSON'))
      this._pump()
      return
    }
    const active = { id, child, entry, timer: null }
    this._active = active
    active.timer = setTimeout(() => this._onTimeout(child, active, entry.timeoutMs), entry.timeoutMs)
    try {
      child.stdin.write(line, 'utf8', (error) => {
        if (error) this._onChildError(child, error)
      })
    } catch (error) {
      this._failActive(child, 'transport_error', `could not write to the sidecar: ${sanitizeText(error?.message ?? error, this._secrets)}`)
      this._detachAndKill(child)
      this._pump()
    }
  }

  _onTimeout(child, active, timeoutMs) {
    if (this._child !== child || this._active !== active) return
    this._active = null
    clearTimeout(active.timer)
    active.entry.reject(new BridgeError('timeout', `sidecar request timed out after ${timeoutMs} ms`))
    // A late reply must not be matched to a newer request: retire this child.
    this._detachAndKill(child)
    this._pump()
  }

  _onAbort(entry) {
    const queuedIndex = this._queue.indexOf(entry)
    if (queuedIndex !== -1) {
      this._queue.splice(queuedIndex, 1)
      entry.reject(new BridgeError('aborted', 'sidecar request was aborted'))
      return
    }
    const active = this._active
    if (active === null || active.entry !== entry) return
    this._active = null
    clearTimeout(active.timer)
    entry.reject(new BridgeError('aborted', 'sidecar request was aborted'))
    // A late reply must not be matched to a newer request: retire this child.
    this._detachAndKill(active.child)
    this._pump()
  }

  _detachAndKill(child) {
    if (this._child === child) {
      this._child = null
      this._decoder = null
      this._stdoutBuffer = ''
    }
    try {
      child.stdin?.destroy?.()
    } catch {
      // Ignore a broken pipe.
    }
    try {
      if (child.exitCode === null || child.exitCode === undefined) {
        if (child.signalCode === null || child.signalCode === undefined) child.kill()
      }
    } catch {
      // Already dead.
    }
  }

  _failActive(child, code, message) {
    if (this._active === null || this._active.child !== child) return
    const active = this._active
    this._active = null
    clearTimeout(active.timer)
    active.entry.reject(new BridgeError(code, message))
  }

  _protocolFailure(child, code, message) {
    this._failActive(child, code, message)
    this._detachAndKill(child)
    this._pump()
  }

  _onChildError(child, error) {
    if (this._child !== child) return
    const message = `sidecar process error: ${sanitizeText(error?.message ?? error ?? 'unknown error', this._secrets)}`
    this._failActive(child, 'child_error', message)
    this._detachAndKill(child)
    this._pump()
  }

  _onExit(child, code, signal) {
    if (this._child !== child) return
    this._child = null
    this._decoder = null
    this._stdoutBuffer = ''
    const detail = code !== null && code !== undefined ? `exit code ${code}` : `signal ${signal ?? 'unknown'}`
    const tail = sanitizeText(this._stderrTail.trim(), this._secrets, 300)
    this._failActive(child, 'child_exited', `the Python sidecar exited before responding (${detail})${tail ? `: ${tail}` : ''}`)
    this._pump()
  }

  _onStderr(child, chunk) {
    if (this._child !== child) return
    const text = typeof chunk === 'string' ? chunk : chunk.toString('utf8')
    if (text.length === 0) return
    this._stderrTail = (this._stderrTail + text).slice(-this._stderrLimitBytes)
  }

  _onStdout(child, chunk) {
    if (this._child !== child) return
    let text
    try {
      text = typeof chunk === 'string' ? chunk : this._decoder.write(chunk)
    } catch {
      this._protocolFailure(child, 'invalid_response', 'sidecar wrote undecodable bytes to stdout')
      return
    }
    if (text.length === 0) return
    this._stdoutBuffer += text
    while (this._child === child) {
      const index = this._stdoutBuffer.indexOf('\n')
      if (index === -1) break
      const line = this._stdoutBuffer.slice(0, index)
      this._stdoutBuffer = this._stdoutBuffer.slice(index + 1)
      if (Buffer.byteLength(line, 'utf8') > this._maxBufferBytes) {
        this._protocolFailure(child, 'response_too_large', `sidecar response line exceeded ${this._maxBufferBytes} bytes`)
        return
      }
      this._handleLine(child, line)
    }
    if (this._child === child && Buffer.byteLength(this._stdoutBuffer, 'utf8') > this._maxBufferBytes) {
      this._protocolFailure(child, 'response_too_large', `sidecar response exceeded ${this._maxBufferBytes} bytes without a newline`)
    }
  }

  _handleLine(child, line) {
    const trimmed = line.trim()
    if (trimmed === '') return
    let message
    try {
      message = JSON.parse(trimmed)
    } catch {
      this._protocolFailure(child, 'invalid_response', 'sidecar wrote a non-JSON line to stdout')
      return
    }
    const active = this._active
    const object = message !== null && typeof message === 'object' && !Array.isArray(message)
    if (!object) {
      if (active !== null && active.child === child) {
        this._protocolFailure(child, 'invalid_response', 'sidecar response was not a JSON object')
      }
      return
    }
    // Stray or late responses that do not match the in-flight request are ignored.
    if (active === null || active.child !== child || message.id !== active.id) return
    if (message.ok === true) {
      if (!Object.prototype.hasOwnProperty.call(message, 'result')) {
        this._protocolFailure(child, 'invalid_response', 'sidecar success response had no result field')
        return
      }
      this._active = null
      clearTimeout(active.timer)
      this._startsWithoutSuccess = 0
      this._stderrTail = ''
      active.entry.resolve(message.result)
      this._pump()
      return
    }
    if (message.ok === false) {
      const error = message.error !== null && typeof message.error === 'object' ? message.error : {}
      const code = typeof error.code === 'string' && error.code.length > 0
        ? sanitizeText(error.code, this._secrets, 64)
        : 'sidecar_error'
      const text = sanitizeText(error.message ?? 'sidecar reported an error', this._secrets)
      this._failActive(child, code, text)
      this._pump()
      return
    }
    this._protocolFailure(child, 'invalid_response', 'sidecar response had no boolean ok field')
  }
}

/**
 * Create a bridge from a resolved plugin config. `options.spawn` and
 * `options.env` exist for tests; production uses node:child_process.spawn and
 * the current process env, so DEEPSEEK_API_KEY reaches the child untouched.
 */
export function createBridge(config, options = {}) {
  const cfg = config !== null && typeof config === 'object' ? config : {}
  const args = buildSidecarArgs(cfg)
  const python = typeof cfg.python === 'string' && cfg.python.trim() !== '' ? cfg.python.trim() : 'python'
  const cwd = typeof cfg.cwd === 'string' && cfg.cwd.trim() !== '' ? cfg.cwd : process.cwd()
  const baseEnv = options.env !== undefined && options.env !== null ? options.env : process.env
  const env = { ...baseEnv }
  const parts = []
  if (typeof cfg.repoSrc === 'string' && cfg.repoSrc.trim() !== '') parts.push(cfg.repoSrc.trim())
  if (typeof baseEnv.PYTHONPATH === 'string' && baseEnv.PYTHONPATH !== '') parts.push(baseEnv.PYTHONPATH)
  env.PYTHONPATH = parts.join(path.delimiter)
  env.PYTHONUTF8 = '1'
  const defaultTimeoutMs = normalizeTimeout(cfg.timeoutMs, DEFAULT_TIMEOUT_MS)
  return new SidecarBridge({
    python,
    args,
    cwd,
    env,
    secrets: collectSecrets(env),
    spawnImpl: typeof options.spawn === 'function' ? options.spawn : nodeSpawn,
    defaultTimeoutMs,
    maxBufferBytes: positiveInt(options.maxBufferBytes, DEFAULT_MAX_BUFFER_BYTES),
    stderrLimitBytes: positiveInt(options.stderrLimitBytes, DEFAULT_STDERR_LIMIT_BYTES),
    maxConsecutiveFailures: positiveInt(options.maxConsecutiveFailures, DEFAULT_MAX_CONSECUTIVE_FAILURES),
  })
}
