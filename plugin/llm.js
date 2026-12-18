/**
 * Agape Companion as a dedicated DSH model provider.
 *
 * "Agape conversation mode": DSH selects provider `agape` / model
 * `agape-companion`. The adapter forwards ONLY the latest real human text
 * (DSH `<system-reminder>` blocks are stripped) and a stable session id to
 * the existing Python sidecar (`chat`), which keeps
 * Agape's anchor, memory, Thalamus routing, Reflex/API calls and persistence.
 * DSH system prompts, chat history, tool schemas and sampling controls are
 * deliberately NOT forwarded: the sidecar owns the Agape prompt and does not
 * do tool calling. DSH tools stay available through the `agape_*` tools path.
 * Non-conversation calls (`GenerateOptions.purpose` set by DSH auxiliary
 * callers such as title generation/compaction) never reach sidecar `chat`:
 * `session-title` gets a deterministic title derived from its prompt JSON,
 * every other purpose fails with UNSUPPORTED_OPTION, so Agape memory only
 * records real conversation turns.
 *
 * No network, filesystem, env or logging access here; everything goes through
 * the shared, redacting SidecarBridge.
 */

import { createHash } from 'node:crypto'
import { BridgeError } from './bridge.js'

export const PROVIDER_ID = 'agape'
export const MODEL_ID = 'agape-companion'
export const PROVIDER_NAME = 'Agape Companion'
export const MODEL_NAME = 'Agape Companion'
/** Conservative declared window for DSH pressure/compaction accounting. */
export const CONTEXT_WINDOW = 32768
const MAX_SESSION_CHARS = 200
const CONTROL_RE = /[\u0000-\u001f\u007f]/
const SYSTEM_REMINDER_SELF_CLOSING_RE = /<system-reminder\b[^>]*\/\s*>/gi
const SYSTEM_REMINDER_BLOCK_RE = /<system-reminder\b[^>]*>[\s\S]*?<\/system-reminder\s*>/gi
const SYSTEM_REMINDER_UNCLOSED_RE = /<system-reminder\b[^>]*>[\s\S]*$/i
const TITLE_ARRAY_PREFIX = 'Generate the session title from this JSON array of human messages:'
const TITLE_OBJECT_PREFIX = 'Update the session title from this JSON object:'
const DEFAULT_TITLE = 'Agape conversation'
const MODEL_DESCRIPTION =
  'Agape conversation mode: Agape anchor, memory and Thalamus routing own the reply; '
  + 'local Reflex or budgeted cloud is chosen by the sidecar. Start a message with /agape-review '
  + '(notes after it, or alone for your last 7 days of messages across your recent conversations) to run the '
  + 'local weekly-review runbook. No DSH tool calling in this mode.'
const PROVIDER_MODEL = Object.freeze({
  provider: PROVIDER_ID,
  id: MODEL_ID,
  name: MODEL_NAME,
  description: MODEL_DESCRIPTION,
  inputModalities: Object.freeze(['text']),
})

function sha256Hex(value) {
  return createHash('sha256').update(value, 'utf8').digest('hex')
}

/** Join text blocks of one user message (same rule for first/last user lookup). */
function userText(message) {
  if (!message || message.role !== 'user' || !Array.isArray(message.content)) return ''
  const parts = []
  for (const block of message.content) {
    if (block && block.type === 'text' && typeof block.text === 'string' && block.text.length > 0) {
      parts.push(block.text)
    }
  }
  return parts.join('\n')
}

/**
 * Remove DSH-injected `<system-reminder>...</system-reminder>` blocks
 * (case-insensitive, optional attributes, self-closing or unclosed at end).
 */
export function stripSystemReminders(text) {
  if (typeof text !== 'string' || text.length === 0) return ''
  return text
    .replace(SYSTEM_REMINDER_SELF_CLOSING_RE, ' ')
    .replace(SYSTEM_REMINDER_BLOCK_RE, ' ')
    .replace(SYSTEM_REMINDER_UNCLOSED_RE, ' ')
}

/** Real human text of one user message, with DSH system reminders removed. */
function humanText(message) {
  if (!message || message.role !== 'user') return ''
  return stripSystemReminders(userText(message)).trim()
}

function allUserText(messages) {
  if (!Array.isArray(messages)) return ''
  const parts = []
  for (const message of messages) {
    if (!message || message.role !== 'user') continue
    const text = userText(message)
    if (text.length > 0) parts.push(text)
  }
  return parts.join('\n')
}

/**
 * Text of the most recent user message that still carries real human text
 * after system-reminder stripping; system/assistant/tool messages and
 * reminder-only user messages are skipped.
 */
export function extractLatestUserText(messages) {
  if (!Array.isArray(messages)) return ''
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index]
    if (!message || message.role !== 'user') continue
    const text = humanText(message)
    if (text.length > 0) return text
  }
  return ''
}

function firstUserText(messages) {
  if (!Array.isArray(messages)) return ''
  for (const message of messages) {
    const text = humanText(message)
    if (text.length > 0) return text
  }
  return ''
}

/** One-line plain-text title; collapse whitespace, drop markdown marks, cap at 8 words / 60 code points. */
function compactTitle(text) {
  let cleaned = stripSystemReminders(typeof text === 'string' ? text : '')
    .replace(/[\u0000-\u001f\u007f]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
  cleaned = cleaned.replace(/^[#>*`\-\s]+/, '').replace(/[`*]+/g, '').trim()
  if (cleaned.length === 0) return ''
  const words = cleaned.split(' ').filter(Boolean)
  let title = words.slice(0, 8).join(' ')
  const truncatedWords = words.length > 8
  const points = [...title]
  if (points.length > 60) title = `${points.slice(0, 59).join('').trimEnd()}…`
  else if (truncatedWords) title += '…'
  return title.trim()
}

/**
 * Deterministic title reply for DSH's `session-title` purpose (no model call,
 * no Agape memory write). Understands both installed prompt frames:
 *   Generate the session title from this JSON array of human messages:\n[{seq,text},...]
 *   Update the session title from this JSON object:\n{currentTitle,messages:[{seq,text},...]}
 * Takes the first human message with text; falls back to a fixed short title.
 */
export function buildDeterministicTitle(messages) {
  const prompt = allUserText(messages)
  const newline = prompt.indexOf('\n')
  if (newline !== -1) {
    const firstLine = prompt.slice(0, newline).trim()
    if (firstLine === TITLE_ARRAY_PREFIX || firstLine === TITLE_OBJECT_PREFIX) {
      let data
      try {
        data = JSON.parse(prompt.slice(newline + 1).trim())
      } catch {
        data = null
      }
      const items = Array.isArray(data)
        ? data
        : (data && Array.isArray(data.messages) ? data.messages : [])
      for (const item of items) {
        const raw = typeof item === 'string'
          ? item
          : (item && typeof item.text === 'string' ? item.text : '')
        const title = compactTitle(raw)
        if (title.length > 0) return title
      }
    }
  }
  return DEFAULT_TITLE
}

/**
 * Stable sidecar session id. A real DSH session id (`GenerateOptions.sessionId`
 * from the agent loop) is used as-is when it fits the sidecar's 200-char limit.
 * Oversized/unsafe ids are hashed; a hand-built call without sessionId gets an
 * opaque hash of its first user text, so raw conversation text never becomes
 * the session key.
 */
export function deriveSessionId(options) {
  const raw = options && typeof options.sessionId === 'string' ? options.sessionId.trim() : ''
  if (raw.length > 0 && raw.length <= MAX_SESSION_CHARS && !CONTROL_RE.test(raw)) return raw
  if (raw.length > 0) return `dsh-${sha256Hex(raw).slice(0, 32)}`
  const seed = firstUserText(options ? options.messages : undefined)
  if (seed.length > 0) return `dsh-${sha256Hex(seed).slice(0, 32)}`
  return `dsh-${sha256Hex(MODEL_ID).slice(0, 32)}`
}

/** Deterministic approximate token count: 1 token per 4 Unicode code points, rounded up. */
export function estimateTokens(text) {
  if (typeof text !== 'string' || text.length === 0) return 0
  return Math.ceil([...text].length / 4)
}

const REPLY_ROUTES = new Set(['local', 'cloud', 'refuse'])

function compactField(value) {
  return typeof value === 'string' ? value.replace(/\s+/g, ' ').trim() : ''
}

function isExternalNote(hit) {
  if (!hit || typeof hit !== 'object' || hit.kind !== 'note') return false
  if (typeof hit.source === 'string' && hit.source.startsWith('external:')) return true
  const ref = hit.source_ref
  return Boolean(ref && typeof ref === 'object' && typeof ref.path === 'string' && ref.path.startsWith('external:'))
}

/**
 * Format a reported reply cost as one compact segment, or '' when cost or
 * currency is missing/invalid. Never invents an amount or currency.
 */
export function formatReplyCost(cost, currency) {
  if (typeof cost !== 'number' || !Number.isFinite(cost) || cost < 0) return ''
  if (typeof currency !== 'string' || currency.trim().length === 0) return ''
  const code = currency.trim().toUpperCase()
  const symbol = code === 'CNY' || code === 'RMB' ? '¥' : code === 'USD' ? '$' : code === 'EUR' ? '€' : null
  const amount = cost === 0
    ? '0.00'
    : cost.toFixed(6).replace(/(\.\d{2}\d*?)0+$/, '$1')
  return symbol ? `${symbol}${amount}` : `${amount} ${code}`
}

/**
 * Italic status footer for routed Agape replies. Returns '' for a missing or
 * unknown route (including DSH title-generation replies, which carry no route).
 */
export function formatReplyStatus(reply) {
  if (!reply || typeof reply !== 'object' || !REPLY_ROUTES.has(reply.route)) return ''
  const parts = [reply.route]
  if (reply.route === 'refuse') {
    parts.push('cloud not called')
  } else {
    const provider = compactField(reply.provider)
    const model = compactField(reply.model)
    if (provider && model) parts.push(`${provider} / ${model}`)
    else if (provider) parts.push(provider)
    else if (model) parts.push(model)
  }
  if (Array.isArray(reply.memory)) {
    const external = reply.memory.filter(isExternalNote).length
    const count = `${reply.memory.length} ${reply.memory.length === 1 ? 'memory' : 'memories'}`
    parts.push(external > 0 ? `${count} (${external} external)` : count)
  }
  const cost = formatReplyCost(reply.cost, reply.currency)
  if (cost) parts.push(cost)
  return `*— ${parts.join(' · ')}*`
}

/** Error carrying the LlmFailure facts the installed runtime normalizes (own `code` + `failure`). */
function failureError(message, code) {
  const error = new Error(message)
  error.name = 'AgapeLlmError'
  error.code = code
  error.failure = Object.freeze({ message, code })
  return error
}

const ABORTED_MESSAGE = 'Agape Companion request was aborted'

/** Map sidecar/bridge failures onto DSH's provider-neutral LlmFailure codes. */
function mapBridgeFailure(error, signal) {
  if (signal?.aborted || (error instanceof BridgeError && error.code === 'aborted')) {
    return failureError(ABORTED_MESSAGE, 'ABORTED')
  }
  if (error instanceof BridgeError) {
    const message = typeof error.message === 'string' && error.message.length > 0
      ? error.message
      : 'Agape Companion sidecar request failed'
    switch (error.code) {
      case 'timeout':
        return failureError(message, 'TIMEOUT')
      case 'invalid_response':
      case 'response_too_large':
        return failureError(message, 'INVALID_RESPONSE')
      case 'invalid_params':
        return failureError(message, 'INVALID_REQUEST')
      case 'disposed':
      case 'child_unavailable':
      case 'spawn_failed':
      case 'child_error':
      case 'child_exited':
      case 'transport_error':
        return failureError(message, 'TRANSPORT')
      default:
        // Sidecar-reported errors carry their own (sanitized) code; DSH gets a stable class.
        return failureError(message, 'SERVER')
    }
  }
  return failureError('Agape Companion sidecar request failed', 'UNKNOWN')
}

/**
 * Translate one sidecar chat reply into the DSH StreamChunk protocol:
 * block-start, one text-delta with the complete reply, block-end, usage, finish(stop).
 * Routed replies append the italic status footer to the displayed text only.
 * Usage is approximate (see estimateTokens) and counts displayed text, including
 * that footer; the sidecar reports no token counts.
 */
export function replyChunks(reply, inputText) {
  const status = formatReplyStatus(reply)
  const text = status ? `${reply.text}\n\n${status}` : reply.text
  const inputTokens = estimateTokens(inputText)
  const outputTokens = estimateTokens(text)
  return [
    { type: 'block-start', index: 0, blockType: 'text' },
    { type: 'text-delta', index: 0, text },
    { type: 'block-end', index: 0, block: { type: 'text', text } },
    { type: 'usage', usage: { inputTokens, outputTokens, totalTokens: inputTokens + outputTokens } },
    { type: 'finish', reason: { kind: 'stop' } },
  ]
}

/**
 * Build the plain-object LlmAdapter (all default methods implemented, no import
 * of @deepseek-ai/dsh-llm required from a profile plugin).
 */
export function createAgapeAdapter({ cfg, bridge }) {
  if (!bridge || typeof bridge.request !== 'function') throw new TypeError('bridge.request is required')
  const timeoutMs = cfg && Number.isFinite(cfg.timeoutMs) && cfg.timeoutMs > 0 ? cfg.timeoutMs : 450000

  async function resolveModel(provider, model) {
    const id = typeof model === 'string' && model.length > 0 ? model : MODEL_ID
    return {
      provider,
      id,
      name: MODEL_NAME,
      description: MODEL_DESCRIPTION,
      inputModalities: ['text'],
      context: { contextWindow: CONTEXT_WINDOW },
    }
  }

  const adapter = {
    providerInfo(provider) {
      return { id: provider, name: PROVIDER_NAME }
    },
    providerRetryPolicy() {
      return undefined
    },
    imageRequestPricing() {
      return undefined
    },
    imageRequestTarget(_provider, _model, image) {
      return { width: image.width, height: image.height, maxImageBytes: image.bytes, imageTargetBytes: image.bytes }
    },
    listModels(provider) {
      if (provider !== PROVIDER_ID) return Promise.resolve([])
      return Promise.resolve([{ ...PROVIDER_MODEL, inputModalities: ['text'] }])
    },
    resolveModel,
    async prepareCall(provider, model, signal) {
      signal?.throwIfAborted?.()
      return {
        model: await resolveModel(provider, model, signal),
        stream: options => adapter.stream(options),
      }
    },
    async *stream(options) {
      const signal = options && options.signal
      if (signal?.aborted) throw failureError(ABORTED_MESSAGE, 'ABORTED')
      const purpose = options ? options.purpose : undefined
      if (purpose !== undefined && purpose !== null) {
        if (purpose === 'session-title') {
          // DSH's title generators call with purpose: 'session-title' and the same sessionId.
          // Answer locally so no internal prompt ever becomes an Agape memory turn.
          const title = buildDeterministicTitle(options.messages)
          for (const chunk of replyChunks({ text: title }, allUserText(options.messages))) yield chunk
          return
        }
        // Any other auxiliary purpose (compaction, auto-review, timeline-report, future ones)
        // must not call sidecar chat or persist anything in Agape memory.
        const label = [...(typeof purpose === 'string' ? purpose : String(purpose))]
          .map(char => CONTROL_RE.test(char) ? '?' : char)
          .join('')
          .slice(0, 64) || '(empty)'
        throw failureError(
          `Agape Companion serves user conversation only; DSH internal purpose "${label}" was not sent to the Agape sidecar`,
          'UNSUPPORTED_OPTION',
        )
      }
      const text = extractLatestUserText(options && options.messages)
      if (text.trim().length === 0) {
        throw failureError('Agape Companion needs a non-empty user text message', 'INVALID_REQUEST')
      }
      const sessionId = deriveSessionId(options)
      let reply
      try {
        reply = await bridge.request(
          'chat',
          { text, session_id: sessionId },
          { timeoutMs, signal },
        )
      } catch (error) {
        if (signal?.aborted) throw failureError(ABORTED_MESSAGE, 'ABORTED')
        throw mapBridgeFailure(error, signal)
      }
      if (signal?.aborted) throw failureError(ABORTED_MESSAGE, 'ABORTED')
      if (!reply || typeof reply !== 'object' || typeof reply.text !== 'string') {
        throw failureError('Agape Companion sidecar returned an unexpected chat reply', 'INVALID_RESPONSE')
      }
      if (reply.text.trim().length === 0) {
        throw failureError('Agape Companion returned an empty reply', 'EMPTY_RESPONSE')
      }
      for (const chunk of replyChunks(reply, text)) yield chunk
    },
  }
  return adapter
}

/**
 * Register provider `agape` on the injected `llm` service. Returns the
 * registration handle (callable disposer, also carries `replace`).
 */
export function registerLlmProvider(ctx, { cfg, bridge }) {
  if (!ctx || !ctx.llm || typeof ctx.llm.registerAdapter !== 'function') {
    throw new TypeError('ctx.llm.registerAdapter is required')
  }
  const adapter = createAgapeAdapter({ cfg, bridge })
  return ctx.llm.registerAdapter([PROVIDER_ID], adapter)
}
