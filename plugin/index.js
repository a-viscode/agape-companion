/**
 * @agape/companion — Host-only DSH plugin.
 *
 * Registers five tools that bridge to the existing Python stdio sidecar:
 * agape_chat, agape_recall, agape_remember, agape_weekly_review, agape_status;
 * and registers the dedicated model provider `agape` (model `agape-companion`,
 * see llm.js) on the injected `llm` service.
 * The sidecar child is spawned lazily on the first call; apply() itself only
 * validates config and registers tools/provider. No filesystem or network
 * access happens in JavaScript.
 */

import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { BridgeError, createBridge } from './bridge.js'
import { formatReplyCost, registerLlmProvider } from './llm.js'

export const inject = ['tools', 'llm']

const PLUGIN_DIR = path.dirname(fileURLToPath(import.meta.url))

/** Default data root: <home>/.agape-companion (memory.sqlite3, budget.sqlite3). */
export const DEFAULT_ROOT = path.join(os.homedir(), '.agape-companion')

export const DEFAULTS = Object.freeze({
  root: DEFAULT_ROOT,
  vaultDir: null,
  readOnlyVaults: [],
  allowExternalMemoryToCloud: false,
  python: 'python',
  host: 'http://localhost:11434',
  model: 'gemma4:e4b',
  cloudModel: 'deepseek-chat',
  baseUrl: null,
  sessionCap: null,
  dayCap: null,
  monthCap: null,
  currency: 'CNY',
  localTimeoutMs: 420000,
  timeoutMs: 450000,
  init: false,
})

export class ConfigError extends Error {
  constructor(message) {
    super(message)
    this.name = 'ConfigError'
  }
}

const hasOwn = (object, key) => Object.prototype.hasOwnProperty.call(object, key)
const CONTROL_RE = /[\u0000-\u001f\u007f-\u009f]/
const MAX_CONFIG_STRING = 4000
const MAX_READ_ONLY_VAULTS = 16
const MAX_READ_ONLY_VAULT_CHARS = 2000
const MAX_TEXT_CHARS = 20000
const MAX_SESSION_CHARS = 200
const MAX_ROLE_CHARS = 32
const RECALL_LIMIT_MAX = 50
const TOKEN_BUDGET_MAX = 100000
const STATUS_TIMEOUT_MS = 15000
const MEMORY_TIMEOUT_MS = 60000
const ISO_DATE_RE = /^\d{4}-\d{2}-\d{2}$/

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

function readConfigString(source, key, fallback, { optional = false, max = MAX_CONFIG_STRING } = {}) {
  if (!hasOwn(source, key) || source[key] === undefined || source[key] === null) return fallback
  const value = source[key]
  if (typeof value !== 'string') throw new ConfigError(`${key} must be a string`)
  if (value.length > max) throw new ConfigError(`${key} must be at most ${max} characters`)
  if (CONTROL_RE.test(value)) throw new ConfigError(`${key} must not contain control characters`)
  const trimmed = value.trim()
  if (trimmed === '') {
    if (optional) return fallback
    throw new ConfigError(`${key} must be a non-empty string`)
  }
  return trimmed
}

function httpUrl(value, key) {
  if (!/^https?:\/\//i.test(value)) throw new ConfigError(`${key} must be an http:// or https:// URL`)
  try {
    new URL(value)
  } catch {
    throw new ConfigError(`${key} must be a valid http:// or https:// URL`)
  }
  return value
}

function optionalCap(source, key) {
  if (!hasOwn(source, key) || source[key] === undefined || source[key] === null) return null
  const value = source[key]
  if (typeof value === 'string' && value.trim() === '') return null
  let number
  if (typeof value === 'number') number = value
  else if (typeof value === 'string') number = Number(value.trim())
  else throw new ConfigError(`${key} must be a positive finite number`)
  if (!Number.isFinite(number) || number <= 0) {
    throw new ConfigError(`${key} must be a positive finite number`)
  }
  return number
}

function readTimeout(source) {
  if (!hasOwn(source, 'timeoutMs') || source.timeoutMs === undefined || source.timeoutMs === null) {
    return DEFAULTS.timeoutMs
  }
  const value = source.timeoutMs
  if (typeof value !== 'number' || !Number.isInteger(value)) {
    throw new ConfigError('timeoutMs must be an integer number of milliseconds')
  }
  if (value < 100 || value > 3600000) {
    throw new ConfigError('timeoutMs must be between 100 and 3600000')
  }
  return value
}

function readLocalTimeout(source) {
  if (!hasOwn(source, 'localTimeoutMs') || source.localTimeoutMs === undefined || source.localTimeoutMs === null) {
    return DEFAULTS.localTimeoutMs
  }
  const value = source.localTimeoutMs
  if (typeof value !== 'number' || !Number.isInteger(value)) {
    throw new ConfigError('localTimeoutMs must be an integer number of milliseconds')
  }
  if (value < 100 || value > 3600000) {
    throw new ConfigError('localTimeoutMs must be between 100 and 3600000')
  }
  return value
}

function readReadOnlyVaults(source) {
  if (!hasOwn(source, 'readOnlyVaults') || source.readOnlyVaults === undefined || source.readOnlyVaults === null) {
    return []
  }
  const value = source.readOnlyVaults
  if (!Array.isArray(value)) throw new ConfigError('readOnlyVaults must be an array of non-empty strings')
  if (value.length > MAX_READ_ONLY_VAULTS) {
    throw new ConfigError(`readOnlyVaults must contain at most ${MAX_READ_ONLY_VAULTS} entries`)
  }
  const vaults = []
  for (const entry of value) {
    if (typeof entry !== 'string') throw new ConfigError('readOnlyVaults entries must be strings')
    if (entry.length > MAX_READ_ONLY_VAULT_CHARS) {
      throw new ConfigError(`readOnlyVaults entries must be at most ${MAX_READ_ONLY_VAULT_CHARS} characters`)
    }
    if (CONTROL_RE.test(entry)) throw new ConfigError('readOnlyVaults entries must not contain control characters')
    const trimmed = entry.trim()
    if (trimmed === '') throw new ConfigError('readOnlyVaults entries must be non-empty strings')
    vaults.push(path.resolve(trimmed))
  }
  return vaults
}

/**
 * Validate a plugin row's config and return a fresh, fully resolved object.
 * Unknown keys are ignored and never forwarded anywhere. Throws ConfigError.
 */
export function resolveConfig(raw, options = {}) {
  const source = raw === undefined || raw === null ? {} : raw
  if (typeof source !== 'object' || Array.isArray(source)) throw new ConfigError('config must be an object')
  const pluginDir = typeof options.pluginDir === 'string' && options.pluginDir.trim() !== ''
    ? path.resolve(options.pluginDir)
    : PLUGIN_DIR
  const root = path.resolve(readConfigString(source, 'root', DEFAULTS.root))
  const vaultDirRaw = readConfigString(source, 'vaultDir', null, { optional: true, max: 2000 })
  const vaultDir = vaultDirRaw === null ? null : path.resolve(vaultDirRaw)
  const readOnlyVaults = readReadOnlyVaults(source)
  let allowExternalMemoryToCloud = DEFAULTS.allowExternalMemoryToCloud
  if (
    hasOwn(source, 'allowExternalMemoryToCloud')
    && source.allowExternalMemoryToCloud !== undefined
    && source.allowExternalMemoryToCloud !== null
  ) {
    if (typeof source.allowExternalMemoryToCloud !== 'boolean') {
      throw new ConfigError('allowExternalMemoryToCloud must be a boolean')
    }
    allowExternalMemoryToCloud = source.allowExternalMemoryToCloud
  }
  const python = readConfigString(source, 'python', DEFAULTS.python, { max: 2000 })
  const host = httpUrl(readConfigString(source, 'host', DEFAULTS.host), 'host')
  const model = readConfigString(source, 'model', DEFAULTS.model, { max: 256 })
  const cloudModel = readConfigString(source, 'cloudModel', DEFAULTS.cloudModel, { max: 256 })
  const baseUrlRaw = readConfigString(source, 'baseUrl', null, { optional: true, max: 2000 })
  const baseUrl = baseUrlRaw === null ? null : httpUrl(baseUrlRaw, 'baseUrl')
  const sessionCap = optionalCap(source, 'sessionCap')
  const dayCap = optionalCap(source, 'dayCap')
  const monthCap = optionalCap(source, 'monthCap')
  const anyCap = sessionCap !== null || dayCap !== null || monthCap !== null
  const allCaps = sessionCap !== null && dayCap !== null && monthCap !== null
  if (anyCap && !allCaps) {
    throw new ConfigError('sessionCap, dayCap and monthCap must be configured together (all three or none)')
  }
  const currency = readConfigString(source, 'currency', DEFAULTS.currency, { max: 16 })
  const timeoutMs = readTimeout(source)
  const localTimeoutMs = readLocalTimeout(source)
  let init = false
  if (hasOwn(source, 'init') && source.init !== undefined && source.init !== null) {
    if (typeof source.init !== 'boolean') throw new ConfigError('init must be a boolean')
    init = source.init
  }
  const repoSrcRaw = readConfigString(source, 'repoSrc', null, { optional: true, max: 2000 })
  const repoSrc = repoSrcRaw === null ? path.resolve(pluginDir, '..', 'src') : path.resolve(pluginDir, repoSrcRaw)
  return {
    root,
    vaultDir,
    readOnlyVaults,
    allowExternalMemoryToCloud,
    python,
    host,
    model,
    cloudModel,
    baseUrl,
    sessionCap,
    dayCap,
    monthCap,
    currency,
    timeoutMs,
    localTimeoutMs,
    init,
    repoSrc,
    cwd: pluginDir,
  }
}

// ---------------------------------------------------------------------------
// Tool argument validation (only allow-listed fields are forwarded)
// ---------------------------------------------------------------------------

function plainObject(value) {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) return false
  const proto = Object.getPrototypeOf(value)
  return proto === Object.prototype || proto === null
}

function invalidArgs() {
  return { ok: false, code: 'invalid_params', error: 'arguments must be a JSON object' }
}

function fail(error, code = 'invalid_params') {
  return { ok: false, code, error }
}

function readText(input, key, { required = false, max = MAX_TEXT_CHARS, fallback, trim = false, noControl = false } = {}) {
  if (!hasOwn(input, key) || input[key] === undefined || input[key] === null) {
    if (required) return { ok: false, error: `${key} is required` }
    return { ok: true, value: fallback }
  }
  const value = input[key]
  if (typeof value !== 'string') return { ok: false, error: `${key} must be a string` }
  if (value.length > max) return { ok: false, error: `${key} must be at most ${max} characters` }
  if (value.trim().length === 0) return { ok: false, error: `${key} must be a non-empty string` }
  if (noControl && CONTROL_RE.test(value)) return { ok: false, error: `${key} must not contain control characters` }
  return { ok: true, value: trim ? value.trim() : value }
}

function readInt(input, key, { min, max, fallback } = {}) {
  if (!hasOwn(input, key) || input[key] === undefined || input[key] === null) {
    return { ok: true, value: fallback }
  }
  const value = input[key]
  if (typeof value !== 'number' || !Number.isInteger(value) || value < min || value > max) {
    return { ok: false, error: `${key} must be an integer between ${min} and ${max}` }
  }
  return { ok: true, value }
}

function isIsoDate(value) {
  if (typeof value !== 'string' || !ISO_DATE_RE.test(value)) return false
  const [year, month, day] = value.split('-').map(Number)
  if (year < 1 || month < 1 || month > 12 || day < 1) return false
  const leap = (year % 4 === 0 && year % 100 !== 0) || year % 400 === 0
  const days = [31, leap ? 29 : 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
  return day <= days[month - 1]
}

function toolError(error) {
  if (error instanceof BridgeError) return { ok: false, code: error.code, error: error.message }
  return { ok: false, code: 'bridge_error', error: 'sidecar request failed' }
}

const shortTimeout = (cfg) => Math.min(cfg.timeoutMs, STATUS_TIMEOUT_MS)
const memoryTimeout = (cfg) => Math.min(cfg.timeoutMs, MEMORY_TIMEOUT_MS)

// ---------------------------------------------------------------------------
// Tool execution
// ---------------------------------------------------------------------------

async function executeChat(cfg, bridge, args) {
  if (!plainObject(args)) return invalidArgs()
  const text = readText(args, 'text', { required: true })
  if (!text.ok) return fail(text.error)
  const session = readText(args, 'session_id', { fallback: 'default', max: MAX_SESSION_CHARS, trim: true, noControl: true })
  if (!session.ok) return fail(session.error)
  try {
    const reply = await bridge.request(
      'chat',
      { text: text.value, session_id: session.value },
      { timeoutMs: cfg.timeoutMs },
    )
    if (!plainObject(reply) || typeof reply.route !== 'string' || typeof reply.text !== 'string') {
      return fail('sidecar returned an unexpected chat reply', 'invalid_response')
    }
    return { ok: true, reply }
  } catch (error) {
    return toolError(error)
  }
}

async function executeRecall(cfg, bridge, args) {
  if (!plainObject(args)) return invalidArgs()
  const query = readText(args, 'query', { required: true })
  if (!query.ok) return fail(query.error)
  const limit = readInt(args, 'limit', { min: 1, max: RECALL_LIMIT_MAX })
  if (!limit.ok) return fail(limit.error)
  const tokenBudget = readInt(args, 'token_budget', { min: 1, max: TOKEN_BUDGET_MAX })
  if (!tokenBudget.ok) return fail(tokenBudget.error)
  const params = { query: query.value }
  if (limit.value !== undefined) params.limit = limit.value
  if (tokenBudget.value !== undefined) params.token_budget = tokenBudget.value
  try {
    const result = await bridge.request('recall', params, { timeoutMs: memoryTimeout(cfg) })
    if (!plainObject(result) || !Array.isArray(result.hits)) {
      return fail('sidecar returned an unexpected recall result', 'invalid_response')
    }
    return { ok: true, hits: result.hits }
  } catch (error) {
    return toolError(error)
  }
}

async function executeRemember(cfg, bridge, args) {
  if (!plainObject(args)) return invalidArgs()
  const role = readText(args, 'role', { required: true, max: MAX_ROLE_CHARS, trim: true, noControl: true })
  if (!role.ok) return fail(role.error)
  const content = readText(args, 'content', { required: true })
  if (!content.ok) return fail(content.error)
  const session = readText(args, 'session_id', { fallback: 'default', max: MAX_SESSION_CHARS, trim: true, noControl: true })
  if (!session.ok) return fail(session.error)
  try {
    const turn = await bridge.request(
      'remember',
      { session_id: session.value, role: role.value, content: content.value },
      { timeoutMs: memoryTimeout(cfg) },
    )
    if (!plainObject(turn)) return fail('sidecar returned an unexpected remember result', 'invalid_response')
    return { ok: true, turn }
  } catch (error) {
    return toolError(error)
  }
}

async function executeWeeklyReview(cfg, bridge, args) {
  if (!plainObject(args)) return invalidArgs()
  const notes = readText(args, 'notes', { required: true })
  if (!notes.ok) return fail(notes.error)
  const today = readText(args, 'today', { fallback: undefined, max: 10, trim: true, noControl: true })
  if (!today.ok) return fail(today.error)
  if (today.value !== undefined && !isIsoDate(today.value)) {
    return fail('today must be a valid date in YYYY-MM-DD format')
  }
  const params = { notes: notes.value }
  if (today.value !== undefined) params.today = today.value
  try {
    const review = await bridge.request('weekly_review', params, { timeoutMs: cfg.timeoutMs })
    if (!plainObject(review) || typeof review.text !== 'string' || typeof review.path !== 'string') {
      return fail('sidecar returned an unexpected weekly review result', 'invalid_response')
    }
    return { ok: true, review }
  } catch (error) {
    return toolError(error)
  }
}

async function executeStatus(cfg, bridge, args) {
  if (!plainObject(args)) return invalidArgs()
  try {
    const ping = await bridge.request('ping', {}, { timeoutMs: shortTimeout(cfg) })
    const spend = await bridge.request('spend', {}, { timeoutMs: shortTimeout(cfg) })
    if (!plainObject(ping) || !plainObject(spend)) {
      return fail('sidecar returned an unexpected status result', 'invalid_response')
    }
    return { ok: true, status: { ping, spend } }
  } catch (error) {
    return toolError(error)
  }
}

// ---------------------------------------------------------------------------
// Schemas (DSH subset: type/oneOf/properties/required/additionalProperties/items/
// enum/const plus annotations; nullable fields use oneOf with type "null").
// Length/range/pattern rules are enforced in the executors below; they are not
// expressible in the supported schema subset and are stated in descriptions.
// ---------------------------------------------------------------------------

const NULLABLE_STRING = { oneOf: [{ type: 'string' }, { type: 'null' }] }
const NULLABLE_NUMBER = { oneOf: [{ type: 'number' }, { type: 'null' }] }

const HIT_SCHEMA = {
  type: 'object',
  properties: {
    kind: { type: 'string' },
    source: { type: 'string' },
    text: { type: 'string' },
    score: { type: 'number' },
    turn: {
      type: 'object',
      properties: {
        turn_id: { type: 'string' },
        session_id: { type: 'string' },
        role: { type: 'string' },
        created_at: { type: 'string' },
      },
    },
    source_ref: {
      type: 'object',
      properties: {
        path: { type: 'string' },
        heading: { type: 'string' },
        line_start: { type: 'integer' },
        line_end: { type: 'integer' },
        sha256: { type: 'string' },
      },
    },
  },
}

const ERROR_SCHEMA = {
  code: { type: 'string' },
  error: { type: 'string' },
}

const CHAT_OUTPUT = {
  type: 'object',
  required: ['ok'],
  properties: {
    ok: { type: 'boolean' },
    reply: {
      type: 'object',
      required: ['text', 'route'],
      properties: {
        text: { type: 'string' },
        route: { type: 'string', enum: ['local', 'cloud', 'refuse'] },
        provider: NULLABLE_STRING,
        model: NULLABLE_STRING,
        reason: { type: 'string' },
        reservation_id: NULLABLE_STRING,
        memory: { type: 'array', items: HIT_SCHEMA },
        cost: { type: 'number' },
        currency: { type: 'string' },
      },
    },
    ...ERROR_SCHEMA,
  },
}

const RECALL_OUTPUT = {
  type: 'object',
  required: ['ok'],
  properties: {
    ok: { type: 'boolean' },
    hits: { type: 'array', items: HIT_SCHEMA },
    ...ERROR_SCHEMA,
  },
}

const REMEMBER_OUTPUT = {
  type: 'object',
  required: ['ok'],
  properties: {
    ok: { type: 'boolean' },
    turn: {
      type: 'object',
      required: ['turn_id', 'session_id', 'role', 'content'],
      properties: {
        turn_id: { type: 'string' },
        session_id: { type: 'string' },
        role: { type: 'string' },
        content: { type: 'string' },
        created_at: { type: 'string' },
      },
    },
    ...ERROR_SCHEMA,
  },
}

const WEEKLY_OUTPUT = {
  type: 'object',
  required: ['ok'],
  properties: {
    ok: { type: 'boolean' },
    review: {
      type: 'object',
      required: ['runbook', 'path', 'text', 'route'],
      properties: {
        runbook: { type: 'string' },
        path: { type: 'string' },
        text: { type: 'string' },
        provider: { type: 'string' },
        model: { type: 'string' },
        route: { type: 'string' },
      },
    },
    ...ERROR_SCHEMA,
  },
}

const STATUS_OUTPUT = {
  type: 'object',
  required: ['ok'],
  properties: {
    ok: { type: 'boolean' },
    status: {
      type: 'object',
      required: ['ping', 'spend'],
      properties: {
        ping: {
          type: 'object',
          properties: {
            ok: { type: 'boolean' },
            name: { type: 'string' },
            version: { type: 'string' },
            root: { type: 'string' },
          },
        },
        spend: {
          type: 'object',
          required: ['configured'],
          properties: {
            session: NULLABLE_NUMBER,
            day: NULLABLE_NUMBER,
            month: NULLABLE_NUMBER,
            currency: NULLABLE_STRING,
            configured: { type: 'boolean' },
            session_cap: NULLABLE_NUMBER,
            day_cap: NULLABLE_NUMBER,
            month_cap: NULLABLE_NUMBER,
            cloud_ready: { type: 'boolean' },
          },
        },
      },
    },
    ...ERROR_SCHEMA,
  },
}

const SESSION_PROPERTY = {
  type: 'string',
  description: 'Conversation session key, at most 200 characters. Defaults to "default".',
}

const PARAMETERS = {
  chat: {
    type: 'object',
    additionalProperties: false,
    required: ['text'],
    properties: {
      text: {
        type: 'string',
        description: 'Message to send. Required; non-empty; at most 20000 characters.',
      },
      session_id: SESSION_PROPERTY,
    },
  },
  recall: {
    type: 'object',
    additionalProperties: false,
    required: ['query'],
    properties: {
      query: {
        type: 'string',
        description: 'What to search for in turns and vault notes. Required; non-empty; at most 20000 characters.',
      },
      limit: {
        type: 'integer',
        description: 'Maximum hits to return (1-50; sidecar default 10).',
      },
      token_budget: {
        type: 'integer',
        description: 'Approximate token budget for recalled text (1-100000; sidecar default 800).',
      },
    },
  },
  remember: {
    type: 'object',
    additionalProperties: false,
    required: ['role', 'content'],
    properties: {
      role: {
        type: 'string',
        description: 'Turn role, e.g. "user" or "assistant". Required; 1-32 characters.',
      },
      content: {
        type: 'string',
        description: 'Text to store in the companion memory. Required; non-empty; at most 20000 characters.',
      },
      session_id: SESSION_PROPERTY,
    },
  },
  weekly_review: {
    type: 'object',
    additionalProperties: false,
    required: ['notes'],
    properties: {
      notes: {
        type: 'string',
        description: 'Raw notes to turn into a weekly plan. Required; non-empty; at most 20000 characters.',
      },
      today: {
        type: 'string',
        description: 'Optional plan date as a real calendar date in YYYY-MM-DD format; defaults to today.',
      },
    },
  },
  status: {
    type: 'object',
    additionalProperties: false,
    properties: {},
  },
}

// ---------------------------------------------------------------------------
// Renderers: concise text for the model, never raw JSON envelopes
// ---------------------------------------------------------------------------

function textBlocks(text) {
  return [{ type: 'text', text }]
}

function errorLine(tool, value) {
  const code = value && typeof value.code === 'string' && value.code.length > 0 ? ` [${value.code}]` : ''
  const error = value && typeof value.error === 'string' && value.error.length > 0 ? value.error : 'request failed'
  return `${tool} failed${code}: ${error}`
}

export function renderChat(_args, value) {
  if (!value || value.ok !== true || !value.reply || typeof value.reply !== 'object') {
    return textBlocks(errorLine('agape_chat', value))
  }
  const reply = value.reply
  const meta = [`route: ${typeof reply.route === 'string' ? reply.route : 'unknown'}`]
  if (typeof reply.provider === 'string' && reply.provider.length > 0) {
    meta.push(`provider: ${reply.provider}${typeof reply.model === 'string' && reply.model ? ` / ${reply.model}` : ''}`)
  } else if (typeof reply.model === 'string' && reply.model.length > 0) {
    meta.push(`model: ${reply.model}`)
  }
  if (typeof reply.reason === 'string' && reply.reason.length > 0) meta.push(`reason: ${reply.reason}`)
  if (Array.isArray(reply.memory)) meta.push(`memory hits: ${reply.memory.length}`)
  const cost = formatReplyCost(reply.cost, reply.currency)
  if (cost) meta.push(`cost: ${cost}`)
  return textBlocks(`${typeof reply.text === 'string' ? reply.text : ''}\n\n[${meta.join(' · ')}]`)
}

export function renderRecall(_args, value) {
  if (!value || value.ok !== true || !Array.isArray(value.hits)) {
    return textBlocks(errorLine('agape_recall', value))
  }
  if (value.hits.length === 0) return textBlocks('No matching memories.')
  const lines = value.hits.map((hit) => {
    if (!hit || typeof hit !== 'object') return `- ${String(hit)}`
    const label = [hit.kind, hit.source].filter((part) => typeof part === 'string' && part.length > 0).join(' · ')
    return `- ${label ? `[${label}] ` : ''}${typeof hit.text === 'string' ? hit.text : ''}`
  })
  return textBlocks(`${value.hits.length} hit(s):\n${lines.join('\n')}`)
}

export function renderRemember(_args, value) {
  if (!value || value.ok !== true || !value.turn || typeof value.turn !== 'object') {
    return textBlocks(errorLine('agape_remember', value))
  }
  const turn = value.turn
  return textBlocks(`Remembered ${turn.role} turn ${turn.turn_id} in session ${turn.session_id}.`)
}

export function renderWeeklyReview(_args, value) {
  if (!value || value.ok !== true || !value.review || typeof value.review !== 'object') {
    return textBlocks(errorLine('agape_weekly_review', value))
  }
  const review = value.review
  const model = typeof review.model === 'string' && review.model.length > 0
    ? `${review.provider ?? 'local'} / ${review.model}`
    : (review.provider ?? 'local')
  return textBlocks(`Weekly review · route: ${review.route ?? 'local'} · ${model} · ${review.path ?? ''}\n\n${review.text ?? ''}`)
}

export function renderStatus(_args, value) {
  if (!value || value.ok !== true || !value.status || typeof value.status !== 'object') {
    return textBlocks(errorLine('agape_status', value))
  }
  const ping = value.status.ping ?? {}
  const spend = value.status.spend ?? {}
  const currency = typeof spend.currency === 'string' && spend.currency.length > 0 ? spend.currency : null
  const unit = currency === 'CNY' ? '¥' : (currency ? `${currency} ` : '')
  const money = (amount) => (typeof amount === 'number' && Number.isFinite(amount) ? `${unit}${amount}` : 'not set')
  const availability = spend.cloud_ready === true && spend.configured === true
    ? 'cloud ready'
    : `local-only — cloud not configured: ${spend.configured === true ? 'missing API key' : 'caps not set'}`
  return textBlocks(
    `Connected to ${ping.name ?? 'agape-companion'} ${ping.version ?? ''} · ${availability}`
    + ` · spent session ${money(spend.session)} / day ${money(spend.day)} / month ${money(spend.month)}`
    + ` · caps session ${money(spend.session_cap)} / day ${money(spend.day_cap)} / month ${money(spend.month_cap)}`,
  )
}

// ---------------------------------------------------------------------------
// Registration and plugin entry
// ---------------------------------------------------------------------------

/**
 * Register the five Agape tools on ctx.tools and return their disposer.
 * `bridge` is injectable for tests; production apply() passes a SidecarBridge.
 */
export function registerTools(ctx, { cfg, bridge }) {
  if (!ctx || !ctx.tools || typeof ctx.tools.register !== 'function') {
    throw new TypeError('ctx.tools.register is required')
  }
  if (!bridge || typeof bridge.request !== 'function') throw new TypeError('bridge.request is required')
  const disposers = []
  const add = (definition) => {
    const off = ctx.tools.register(definition)
    if (typeof off === 'function') disposers.push(off)
  }

  add({
    name: 'agape_chat',
    description:
      'Send a message to Agape Companion and get its reply. Local Reflex via Ollama is used by default; '
      + 'cloud escalation happens only when routing selects it and the configured budget allows it. '
      + 'Check reply.route: "local" or "cloud" is an answer; "refuse" means nothing was sent to the cloud '
      + 'and reply.text is a refusal — relay that honestly. reply.memory lists recalled passages used as context. '
      + 'A text whose first token is /agape-review runs the local weekly-review runbook instead of chatting: '
      + 'notes after the command are used directly, or alone it reviews the user\'s own messages across your recent '
      + 'conversations from the last 7 days; it writes plans/YYYY-MM-DD-weekly-review.md and never overwrites an existing plan.',
    parameters: PARAMETERS.chat,
    output: { schema: CHAT_OUTPUT, render: renderChat },
    execute: (args) => executeChat(cfg, bridge, args),
  })

  add({
    name: 'agape_recall',
    description:
      'Search Agape Companion\'s memory for turns and vault notes relevant to a query. '
      + 'Returns ranked hits with provenance (source, and turn or vault source_ref).',
    parameters: PARAMETERS.recall,
    output: { schema: RECALL_OUTPUT, render: renderRecall },
    execute: (args) => executeRecall(cfg, bridge, args),
  })

  add({
    name: 'agape_remember',
    description:
      'Store one turn in Agape Companion\'s memory so it can be recalled in later sessions. '
      + 'Use this for facts or commitments the companion should keep, not for every message.',
    parameters: PARAMETERS.remember,
    output: { schema: REMEMBER_OUTPUT, render: renderRemember },
    execute: (args) => executeRemember(cfg, bridge, args),
  })

  add({
    name: 'agape_weekly_review',
    description:
      'Run Agape Companion\'s weekly-review runbook on notes. The local model only is used; '
      + 'it writes a dated plan into the companion vault and returns the plan\'s path and text.',
    parameters: PARAMETERS.weekly_review,
    output: { schema: WEEKLY_OUTPUT, render: renderWeeklyReview },
    execute: (args) => executeWeeklyReview(cfg, bridge, args),
  })

  add({
    name: 'agape_status',
    description:
      'Check the Agape Companion sidecar connection and cloud budget status: ping info plus '
      + 'cloud readiness (cloud ready, or local-only because the API key is missing or budget caps are not set), '
      + 'currency, session, day and month spend totals, and session, day and month caps. Makes no model call.',
    parameters: PARAMETERS.status,
    output: { schema: STATUS_OUTPUT, render: renderStatus },
    execute: (args) => executeStatus(cfg, bridge, args),
  })

  return function disposeTools() {
    while (disposers.length > 0) {
      try {
        disposers.pop()()
      } catch {
        // The owning fiber may already have removed the registration.
      }
    }
  }
}

/**
 * Cordis host plugin entry. Config is validated synchronously; the sidecar is
 * spawned lazily on the first tool call. Cleanup unregisters tools and closes
 * the child through ctx.effect when available.
 */
export function apply(ctx, config) {
  const cfg = resolveConfig(config)
  const bridge = createBridge(cfg)
  const disposeTools = registerTools(ctx, { cfg, bridge })
  const disposeLlm = registerLlmProvider(ctx, { cfg, bridge })
  let cleaned = false
  const cleanup = () => {
    if (cleaned) return
    cleaned = true
    disposeTools()
    try {
      if (typeof disposeLlm === 'function') disposeLlm()
    } catch {
      // The owning fiber may already have removed the provider registration.
    }
    void bridge.dispose()
  }
  if (ctx && typeof ctx.effect === 'function') {
    try {
      ctx.effect(() => cleanup)
    } catch {
      // Without effect support the bridge lives as long as the plugin fiber.
    }
  }
}
