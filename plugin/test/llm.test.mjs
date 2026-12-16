import test from 'node:test'
import assert from 'node:assert/strict'
import os from 'node:os'
import path from 'node:path'
import { EventEmitter } from 'node:events'
import { PassThrough } from 'node:stream'
import { fileURLToPath } from 'node:url'

import { BridgeError, createBridge } from '../bridge.js'
import { apply, resolveConfig } from '../index.js'
import {
  CONTEXT_WINDOW,
  MODEL_ID,
  MODEL_NAME,
  PROVIDER_ID,
  PROVIDER_NAME,
  buildDeterministicTitle,
  createAgapeAdapter,
  deriveSessionId,
  estimateTokens,
  extractLatestUserText,
  formatReplyCost,
  formatReplyStatus,
  registerLlmProvider,
  replyChunks,
  stripSystemReminders,
} from '../llm.js'

const srcDir = fileURLToPath(new URL('../../src', import.meta.url))

class FakeBridge {
  constructor(handler) {
    this.handler = handler
    this.calls = []
    this.disposed = false
  }

  request(method, params, options) {
    this.calls.push({ method, params, options })
    return Promise.resolve().then(() => this.handler(method, params, options))
  }

  dispose() {
    this.disposed = true
    return Promise.resolve()
  }
}

function makeCfg(raw = {}) {
  return resolveConfig({
    root: path.join(os.tmpdir(), 'agape-llm-unit-vault'),
    repoSrc: srcDir,
    ...raw,
  })
}

function makeAdapter(handler, raw) {
  const cfg = makeCfg(raw)
  const bridge = new FakeBridge(handler)
  const adapter = createAgapeAdapter({ cfg, bridge })
  return { cfg, bridge, adapter }
}

const user = (text) => ({ role: 'user', content: [{ type: 'text', text }] })
const assistant = (text) => ({ role: 'assistant', content: [{ type: 'text', text }] })
const system = (text) => ({ role: 'system', content: [{ type: 'text', text }] })
const tool = (text) => ({ role: 'tool', content: [{ type: 'text', text }] })

function baseOptions(overrides = {}) {
  return {
    provider: PROVIDER_ID,
    model: MODEL_ID,
    messages: [
      system('DSH SECRET SYSTEM PROMPT'),
      user('first question'),
      assistant('first answer'),
      tool('tool output not user'),
      { role: 'user', content: [{ type: 'text', text: 'latest ' }, { type: 'text', text: 'question' }] },
    ],
    system: 'one-shot system prompt',
    tools: [{ name: 'bash', description: 'shell', parameters: { type: 'object' } }],
    toolHistory: { tools: [], updates: [] },
    temperature: 0.2,
    maxTokens: 128,
    sessionId: 'session-abc',
    ...overrides,
  }
}

async function collect(iterable) {
  const chunks = []
  for await (const chunk of iterable) chunks.push(chunk)
  return chunks
}

// ---------------------------------------------------------------------------
// Contract shape, catalog and model metadata
// ---------------------------------------------------------------------------

test('adapter exposes every method the installed LlmAdapter contract calls', async () => {
  const { adapter } = makeAdapter(() => ({ text: 'x', route: 'local' }))
  for (const name of [
    'providerInfo', 'providerRetryPolicy', 'imageRequestPricing', 'imageRequestTarget',
    'listModels', 'resolveModel', 'prepareCall', 'stream',
  ]) {
    assert.equal(typeof adapter[name], 'function', name)
  }
  assert.equal(PROVIDER_ID, 'agape')
  assert.equal(MODEL_ID, 'agape-companion')
  assert.equal(PROVIDER_NAME, 'Agape Companion')
  assert.equal(MODEL_NAME, 'Agape Companion')
  assert.deepEqual(adapter.providerInfo(PROVIDER_ID), { id: 'agape', name: 'Agape Companion' })
  assert.equal(adapter.providerRetryPolicy(PROVIDER_ID), undefined)
  assert.equal(adapter.imageRequestPricing(PROVIDER_ID, MODEL_ID), undefined)
  assert.deepEqual(
    adapter.imageRequestTarget(PROVIDER_ID, MODEL_ID, { width: 10, height: 20, bytes: 30 }),
    { width: 10, height: 20, maxImageBytes: 30, imageTargetBytes: 30 },
  )
  const info = await adapter.resolveModel(PROVIDER_ID, MODEL_ID)
  assert.equal(info.provider, PROVIDER_ID)
  assert.equal(info.id, MODEL_ID)
  assert.equal(info.name, MODEL_NAME)
  assert.deepEqual(info.inputModalities, ['text'])
  assert.equal(Number.isInteger(info.context.contextWindow), true)
  assert.equal(info.context.contextWindow, CONTEXT_WINDOW)
  assert.equal(info.context.contextWindow > 0, true)
  assert.equal(typeof info.description, 'string')
  assert.ok(info.description.length > 0)
})

test('listModels advertises exactly the companion model so the DSH picker can select it', async () => {
  const { adapter } = makeAdapter(() => ({ text: 'x' }))
  const models = await adapter.listModels(PROVIDER_ID)
  assert.equal(models.length, 1)
  const [entry] = models
  assert.equal(entry.provider, PROVIDER_ID)
  assert.equal(entry.id, MODEL_ID)
  assert.equal(entry.name, MODEL_NAME)
  assert.deepEqual(entry.inputModalities, ['text'])
  assert.equal(typeof entry.description, 'string')
  assert.ok(entry.description.length > 0)
  assert.equal(new Set(models.map((model) => model.id)).size, models.length)
  // Mirrors LlmRuntime.isModelInCatalog(): membership comes from listModels().
  const inCatalog = async (provider, model) => (await adapter.listModels(provider))
    .some((item) => item.id === model)
  assert.equal(await inCatalog(PROVIDER_ID, MODEL_ID), true)
  assert.equal(await inCatalog(PROVIDER_ID, 'other-model'), false)
  assert.equal(await inCatalog('unknown-provider', MODEL_ID), false)
  assert.deepEqual(await adapter.listModels('other-provider'), [])
})

test('prepareCall binds exact model metadata and streams through the same adapter', async () => {
  const { adapter, bridge } = makeAdapter(() => ({ text: 'Prepared hello', route: 'local' }))
  const call = await adapter.prepareCall(PROVIDER_ID, MODEL_ID)
  assert.equal(call.model.provider, PROVIDER_ID)
  assert.equal(call.model.id, MODEL_ID)
  assert.equal(call.model.context.contextWindow, CONTEXT_WINDOW)
  assert.equal(typeof call.stream, 'function')
  const chunks = await collect(call.stream(baseOptions()))
  assert.equal(chunks.at(-1).type, 'finish')
  assert.equal(chunks.at(-1).reason.kind, 'stop')
  assert.equal(bridge.calls.length, 1)
  // The adapter resolves any exact model id (core routing accepts unlisted ids).
  const other = await adapter.resolveModel(PROVIDER_ID, 'custom-id')
  assert.equal(other.id, 'custom-id')
  assert.equal(other.provider, PROVIDER_ID)
})

test('registerLlmProvider requires ctx.llm.registerAdapter', () => {
  const { cfg } = makeAdapter(() => ({}))
  assert.throws(() => registerLlmProvider({}, { cfg, bridge: new FakeBridge(() => ({})) }), TypeError)
})

// ---------------------------------------------------------------------------
// Message extraction, forwarding and stream sequence
// ---------------------------------------------------------------------------

test('extractLatestUserText returns only the latest user message text blocks', () => {
  assert.equal(extractLatestUserText(baseOptions().messages), 'latest \nquestion')
  assert.equal(extractLatestUserText([system('s'), assistant('a'), tool('t')]), '')
  assert.equal(extractLatestUserText([user('old'), assistant('a')]), 'old')
  assert.equal(extractLatestUserText(undefined), '')
  assert.equal(extractLatestUserText([{ role: 'user', content: [{ type: 'image', attachment: {} }] }]), '')
  assert.equal(extractLatestUserText([user('  ')]), '')
  assert.equal(extractLatestUserText([user('  padded  ')]), 'padded')
})

test('stream forwards only {text, session_id} to sidecar chat and yields protocol-ordered chunks', async () => {
  const reply = {
    text: 'Hello from Agape.',
    route: 'local',
    provider: 'ollama',
    model: 'gemma4:e4b',
    reason: 'simple',
    reservation_id: null,
    memory: [],
    cost: 0,
    currency: 'CNY',
  }
  const { adapter, bridge, cfg } = makeAdapter(() => reply)
  const options = baseOptions()
  const chunks = await collect(adapter.stream(options))
  assert.equal(bridge.calls.length, 1)
  const call = bridge.calls[0]
  assert.equal(call.method, 'chat')
  assert.deepEqual(call.params, { text: 'latest \nquestion', session_id: 'session-abc' })
  assert.deepEqual(Object.keys(call.params).sort(), ['session_id', 'text'])
  assert.equal(call.options.timeoutMs, cfg.timeoutMs)
  assert.equal(call.options.signal, options.signal)
  const displayed = 'Hello from Agape.\n\n*— local · ollama / gemma4:e4b · 0 memories · ¥0.00*'
  const inputTokens = estimateTokens('latest \nquestion')
  const outputTokens = estimateTokens(displayed)
  assert.equal(inputTokens, Math.ceil([...'latest \nquestion'].length / 4))
  assert.equal(outputTokens, estimateTokens(displayed))
  assert.ok(outputTokens > estimateTokens('Hello from Agape.'))
  assert.deepEqual(chunks, [
    { type: 'block-start', index: 0, blockType: 'text' },
    { type: 'text-delta', index: 0, text: displayed },
    { type: 'block-end', index: 0, block: { type: 'text', text: displayed } },
    { type: 'usage', usage: { inputTokens, outputTokens, totalTokens: inputTokens + outputTokens } },
    { type: 'finish', reason: { kind: 'stop' } },
  ])
  assert.equal(chunks.filter((chunk) => chunk.type === 'finish').length, 1)
  assert.equal(chunks.filter((chunk) => chunk.type === 'usage').length, 1)
  assert.equal(chunks.findIndex((chunk) => chunk.type === 'finish'), chunks.length - 1)
})

for (const route of ['local', 'cloud', 'refuse']) {
  test(`route "${route}" reply is emitted as assistant text with a stop finish`, async () => {
    const reply = { text: `reply-${route}`, route, provider: route === 'cloud' ? 'deepseek' : 'ollama', model: 'm', reason: 'r' }
    const displayed = `${reply.text}\n\n${formatReplyStatus(reply)}`
    const { adapter } = makeAdapter(() => reply)
    const chunks = await collect(adapter.stream(baseOptions()))
    assert.equal(chunks.find((chunk) => chunk.type === 'text-delta').text, displayed)
    assert.deepEqual(chunks.find((chunk) => chunk.type === 'block-end').block, { type: 'text', text: displayed })
    assert.deepEqual(chunks.at(-1), { type: 'finish', reason: { kind: 'stop' } })
    assert.equal(chunks.at(-2).type, 'usage')
    assert.equal(chunks.at(-2).usage.outputTokens, estimateTokens(displayed))
  })
}

test('formatReplyCost formats known and unknown currencies and rejects invalid input', () => {
  assert.equal(formatReplyCost(0, 'CNY'), '¥0.00')
  assert.equal(formatReplyCost(0, 'RMB'), '¥0.00')
  assert.equal(formatReplyCost(0.0123, 'USD'), '$0.0123')
  assert.equal(formatReplyCost(0.5, 'EUR'), '€0.50')
  assert.equal(formatReplyCost(0.0123456, 'EUR'), '€0.012346')
  assert.equal(formatReplyCost(0.5, 'GBP'), '0.50 GBP')
  assert.equal(formatReplyCost(0.5, '  cny '), '¥0.50')
  const invalid = [
    [undefined, 'CNY'], [null, 'CNY'], ['0.5', 'CNY'], [Number.NaN, 'CNY'],
    [Infinity, 'CNY'], [-0.01, 'CNY'], [0.5, ''], [0.5, '   '], [0.5, null], [0.5, 42],
  ]
  for (const [cost, currency] of invalid) {
    assert.equal(formatReplyCost(cost, currency), '', JSON.stringify([cost, currency]))
  }
})

test('local, cloud and refuse footers use the compact route-first format', () => {
  const externalByRef = { kind: 'note', source: 'notes/a.md', source_ref: { path: 'external:Vault/a.md' } }
  const local = formatReplyStatus({
    text: 'body',
    route: 'local',
    provider: 'ollama',
    model: 'gemma4:e4b',
    reason: 'secret/path/reason',
    memory: [
      { kind: 'turn', source: 'turn:1' },
      { kind: 'note', source: 'notes/own.md' },
      externalByRef,
      { kind: 'note', source: 'external:Vault/b.md' },
      { kind: 'turn', source: 'external: not a note' },
    ],
    cost: 0,
    currency: 'CNY',
  })
  assert.equal(local, '*— local · ollama / gemma4:e4b · 5 memories (2 external) · ¥0.00*')
  assert.equal(local.includes('secret/path/reason'), false)
  assert.equal(formatReplyStatus({
    text: 'body',
    route: 'cloud',
    provider: 'deepseek',
    model: 'deepseek-chat',
    memory: [externalByRef],
    cost: 0.0123,
    currency: 'USD',
  }), '*— cloud · deepseek / deepseek-chat · 1 memory (1 external) · $0.0123*')
  assert.equal(formatReplyStatus({
    text: 'body',
    route: 'refuse',
    provider: 'ollama',
    model: 'ignored-model',
    reason: 'raw/path/reason',
    memory: [],
    cost: 0,
    currency: 'CNY',
  }), '*— refuse · cloud not called · 0 memories · ¥0.00*')
  assert.equal(formatReplyStatus({ route: 'local', provider: 'only-provider' }), '*— local · only-provider*')
  assert.equal(formatReplyStatus({ route: 'local', model: 'only-model' }), '*— local · only-model*')
  assert.equal(formatReplyStatus({ route: 'local' }), '*— local*')
})

test('replyChunks footers only routed replies and estimates displayed text', () => {
  const body = 'Body text.'
  const displayed = `${body}\n\n*— cloud · deepseek / deepseek-chat · 0 memories · €0.50*`
  const chunks = replyChunks({
    text: body,
    route: 'cloud',
    provider: 'deepseek',
    model: 'deepseek-chat',
    memory: [],
    cost: 0.5,
    currency: 'EUR',
  }, 'hello')
  assert.equal(chunks[1].text, displayed)
  assert.deepEqual(chunks[2].block, { type: 'text', text: displayed })
  const usage = chunks.find((chunk) => chunk.type === 'usage').usage
  assert.equal(usage.outputTokens, estimateTokens(displayed))
  assert.ok(usage.outputTokens > estimateTokens(body))
  assert.equal(usage.totalTokens, usage.inputTokens + usage.outputTokens)

  const titleChunks = replyChunks({ text: 'Agape conversation' }, 'ignored prompt')
  assert.equal(titleChunks[1].text, 'Agape conversation')
  assert.deepEqual(titleChunks[2].block, { type: 'text', text: 'Agape conversation' })
  assert.equal(titleChunks[3].usage.outputTokens, estimateTokens('Agape conversation'))
  for (const reply of [{ text: 'plain' }, { text: 'plain', route: 'other' }]) {
    const plain = replyChunks(reply, 'q')
    assert.equal(plain[1].text, 'plain')
    assert.deepEqual(plain[2].block, { type: 'text', text: 'plain' })
  }
  assert.equal(formatReplyStatus(null), '')
  assert.equal(formatReplyStatus({ text: 'title' }), '')
  assert.equal(formatReplyStatus({ text: 'title', route: 'session-title' }), '')
})

test('missing or malformed optional reply fields never throw and omit unavailable segments', () => {
  const weird = {
    text: 'Safe body.',
    route: 'local',
    provider: { broken: true },
    model: 42,
    reason: { raw: true },
    memory: 'not-an-array',
    cost: '0.5',
    currency: {},
  }
  const chunks = replyChunks(weird, 'q')
  assert.equal(chunks[1].text, 'Safe body.\n\n*— local*')
  assert.deepEqual(chunks[2].block, { type: 'text', text: 'Safe body.\n\n*— local*' })
  const malformedHits = {
    text: 'Hits.',
    route: 'local',
    memory: [
      null,
      5,
      { kind: 'note', source: 7, source_ref: 'bad' },
      { kind: 'note', source: 'external:Vault/c.md', source_ref: null },
    ],
    cost: 0,
    currency: 'CNY',
  }
  assert.equal(
    replyChunks(malformedHits, 'q')[1].text,
    'Hits.\n\n*— local · 4 memories (1 external) · ¥0.00*',
  )
})

// ---------------------------------------------------------------------------
// Session ids
// ---------------------------------------------------------------------------

test('session id uses the real DSH sessionId and derives a stable opaque fallback', async () => {
  const { adapter, bridge } = makeAdapter(() => ({ text: 'ok', route: 'local' }))
  const options = baseOptions()
  await collect(adapter.stream(options))
  await collect(adapter.stream(options))
  assert.equal(bridge.calls[0].params.session_id, 'session-abc')
  assert.equal(bridge.calls[1].params.session_id, 'session-abc')

  const noSession = { ...baseOptions(), sessionId: undefined }
  await collect(adapter.stream(noSession))
  await collect(adapter.stream({ ...noSession }))
  const fallback = bridge.calls[2].params.session_id
  assert.equal(fallback, bridge.calls[3].params.session_id)
  assert.match(fallback, /^dsh-[0-9a-f]{32}$/)
  assert.equal(fallback.includes('latest'), false)
  assert.equal(fallback.includes('question'), false)
  await collect(adapter.stream({ ...noSession, messages: [user('different first user text')] }))
  assert.notEqual(bridge.calls[4].params.session_id, fallback)

  const long = deriveSessionId({ sessionId: 'x'.repeat(500) })
  assert.match(long, /^dsh-[0-9a-f]{32}$/)
  assert.ok(long.length <= 200)
  assert.notEqual(long, 'x'.repeat(200))
  assert.equal(deriveSessionId({ sessionId: '  real-id  ' }), 'real-id')
  assert.equal(deriveSessionId({ sessionId: 'bad\u0000id' }).startsWith('dsh-'), true)
  assert.equal(deriveSessionId({ messages: [user('same')] }), deriveSessionId({ messages: [user('same')] }))
  assert.match(deriveSessionId({}), /^dsh-[0-9a-f]{32}$/)
})

// ---------------------------------------------------------------------------
// Cancellation and failures
// ---------------------------------------------------------------------------

test('pre-aborted GenerateOptions.signal makes no bridge call and rejects with ABORTED', async () => {
  const { adapter, bridge } = makeAdapter(() => ({ text: 'never', route: 'local' }))
  const controller = new AbortController()
  controller.abort()
  const options = { ...baseOptions(), signal: controller.signal }
  const seen = []
  await assert.rejects(async () => {
    for await (const chunk of adapter.stream(options)) seen.push(chunk)
  }, (error) => {
    assert.equal(error.code, 'ABORTED')
    assert.equal(error.failure.code, 'ABORTED')
    assert.equal(typeof error.failure.message, 'string')
    assert.ok(error.failure.message.length > 0)
    return true
  })
  assert.equal(seen.length, 0)
  assert.equal(bridge.calls.length, 0)
})

test('abort during an in-flight bridge call stops waiting and emits no chunks', async () => {
  const { adapter, bridge } = makeAdapter((_method, _params, options) => new Promise((_resolve, reject) => {
    options.signal.addEventListener('abort', () => reject(new BridgeError('aborted', 'sidecar request was aborted')), { once: true })
  }))
  const controller = new AbortController()
  const options = { ...baseOptions(), signal: controller.signal }
  const seen = []
  const running = (async () => {
    for await (const chunk of adapter.stream(options)) seen.push(chunk)
  })()
  await new Promise((resolve) => setTimeout(resolve, 15))
  assert.equal(bridge.calls.length, 1)
  assert.equal(bridge.calls[0].options.signal, controller.signal)
  controller.abort()
  await assert.rejects(running, (error) => error.code === 'ABORTED' && error.failure.code === 'ABORTED')
  assert.equal(seen.length, 0)
})

test('bridge failures map to DSH failure codes without leaking unexpected error text', async () => {
  const cases = [
    [new BridgeError('timeout', 'sidecar request timed out after 450000 ms'), 'TIMEOUT'],
    [new BridgeError('provider_error', 'provider said [redacted] Bearer [redacted]'), 'SERVER'],
    [new BridgeError('invalid_response', 'sidecar wrote a non-JSON line to stdout'), 'INVALID_RESPONSE'],
    [new BridgeError('child_unavailable', 'the Python sidecar failed to start repeatedly'), 'TRANSPORT'],
    [new Error('sk-should-not-surface'), 'UNKNOWN'],
  ]
  for (const [failure, code] of cases) {
    const { adapter } = makeAdapter(() => {
      throw failure
    })
    await assert.rejects(collect(adapter.stream(baseOptions())), (error) => {
      assert.equal(error.code, code)
      assert.equal(error.failure.code, code)
      assert.equal(error.failure.message, error.message)
      assert.equal(error.message.includes('sk-should-not-surface'), false)
      assert.ok(error.message.length > 0)
      return true
    })
  }
})

test('malformed or empty sidecar replies fail cleanly with INVALID_RESPONSE / EMPTY_RESPONSE', async () => {
  const cases = [
    [null, 'INVALID_RESPONSE'],
    [{ route: 'local' }, 'INVALID_RESPONSE'],
    [{ text: 42 }, 'INVALID_RESPONSE'],
    [{ text: '   ', route: 'refuse' }, 'EMPTY_RESPONSE'],
  ]
  for (const [reply, code] of cases) {
    const { adapter } = makeAdapter(() => reply)
    await assert.rejects(collect(adapter.stream(baseOptions())), (error) => (
      error.code === code && error.failure.code === code
    ))
  }
})

test('stream without a user text message rejects INVALID_REQUEST and never calls the sidecar', async () => {
  const { adapter, bridge } = makeAdapter(() => ({ text: 'x' }))
  await assert.rejects(
    collect(adapter.stream({ ...baseOptions(), messages: [system('only system'), assistant('a')] })),
    (error) => error.code === 'INVALID_REQUEST',
  )
  await assert.rejects(
    collect(adapter.stream({ ...baseOptions(), messages: [user('   ')] })),
    (error) => error.code === 'INVALID_REQUEST',
  )
  assert.equal(bridge.calls.length, 0)
})

// ---------------------------------------------------------------------------
// Real SidecarBridge: AbortSignal hook and secret redaction
// ---------------------------------------------------------------------------

function makeFakeChild() {
  const child = new EventEmitter()
  child.stdin = {
    lines: [],
    waiters: [],
    write(line, _encoding, callback) {
      const parsed = JSON.parse(line)
      this.lines.push(parsed)
      while (this.waiters.length > 0) this.waiters.shift()(parsed)
      if (typeof callback === 'function') callback()
      return true
    },
    on() {},
    off() {},
    end() {},
    destroy() {},
  }
  child.stdout = new PassThrough()
  child.stderr = new PassThrough()
  child.exitCode = null
  child.signalCode = null
  child.killed = false
  child.kill = () => {
    if (child.signalCode !== null || child.exitCode !== null) return false
    child.killed = true
    child.signalCode = 'SIGTERM'
    child.emit('exit', null, 'SIGTERM')
    return true
  }
  return child
}

function nextWritten(child, index = 0) {
  return new Promise((resolve) => {
    if (child.stdin.lines.length > index) {
      resolve(child.stdin.lines[index])
      return
    }
    const waiter = (line) => {
      if (child.stdin.lines.length > index) resolve(child.stdin.lines[index])
      else child.stdin.waiters.push(waiter)
    }
    child.stdin.waiters.push(waiter)
  })
}

async function waitForChild(children, index) {
  while (children.length <= index) await new Promise((resolve) => setTimeout(resolve, 1))
  return children[index]
}

test('SidecarBridge.request abort rejects at once, retires the active child and skips queued work', async () => {
  const cfg = makeCfg()
  const children = []
  let spawns = 0
  const bridge = createBridge(cfg, {
    env: { ...process.env, DEEPSEEK_API_KEY: 'sk-llm-test-secret' },
    spawn: () => {
      spawns += 1
      const child = makeFakeChild()
      children.push(child)
      return child
    },
  })
  const pre = new AbortController()
  pre.abort()
  await assert.rejects(
    bridge.request('chat', { text: 'x', session_id: 's' }, { signal: pre.signal }),
    (error) => error.code === 'aborted',
  )
  assert.equal(spawns, 0)

  const controller = new AbortController()
  const active = bridge.request('chat', { text: 'x', session_id: 's' }, { signal: controller.signal })
  const firstChild = await waitForChild(children, 0)
  const line = await nextWritten(firstChild, 0)
  assert.equal(line.method, 'chat')
  controller.abort()
  await assert.rejects(active, (error) => error.code === 'aborted')
  assert.equal(firstChild.killed, true)
  assert.equal(bridge._active, null)

  const blocker = bridge.request('ping', {})
  const secondChild = await waitForChild(children, 1)
  await nextWritten(secondChild, 0)
  const queuedController = new AbortController()
  const queued = bridge.request('chat', { text: 'queued' }, { signal: queuedController.signal })
  queuedController.abort()
  await assert.rejects(queued, (error) => error.code === 'aborted')
  assert.equal(secondChild.stdin.lines.length, 1)
  const blockerRejected = assert.rejects(blocker, (error) => error.code === 'disposed')
  await bridge.dispose()
  await blockerRejected
})

test('real bridge redacts DEEPSEEK_API_KEY from a sidecar error surfaced through the adapter', async () => {
  const cfg = makeCfg()
  const secret = 'sk-llm-test-secret'
  const children = []
  const bridge = createBridge(cfg, {
    env: { ...process.env, DEEPSEEK_API_KEY: secret },
    spawn: () => {
      const child = makeFakeChild()
      children.push(child)
      return child
    },
  })
  const adapter = createAgapeAdapter({ cfg, bridge })
  const running = collect(adapter.stream(baseOptions()))
  const child = await waitForChild(children, 0)
  const line = await nextWritten(child, 0)
  assert.deepEqual(line.params, { text: 'latest \nquestion', session_id: 'session-abc' })
  child.stdout.write(`${JSON.stringify({
    id: line.id,
    ok: false,
    error: { code: 'provider_error', message: `provider said ${secret} Bearer tok-abc` },
  })}\n`)
  await assert.rejects(running, (error) => {
    assert.equal(error.code, 'SERVER')
    assert.equal(error.failure.code, 'SERVER')
    assert.equal(error.message.includes(secret), false)
    assert.equal(error.message.includes('tok-abc'), false)
    assert.match(error.message, /\[redacted\]/)
    return true
  })
  await bridge.dispose()
})

// ---------------------------------------------------------------------------
// Plugin registration: five tools plus the provider
// ---------------------------------------------------------------------------

test('apply registers five tools plus the agape adapter and cleans both up idempotently', () => {
  const tools = new Map()
  const adapters = new Map()
  let cleanup = null
  const ctx = {
    tools: {
      register(definition) {
        tools.set(definition.name, definition)
        return () => tools.delete(definition.name)
      },
    },
    llm: {
      registerAdapter(providers, adapter) {
        for (const provider of providers) adapters.set(provider, adapter)
        return () => {
          for (const provider of providers) adapters.delete(provider)
        }
      },
    },
    effect(callback) {
      cleanup = callback()
    },
  }
  apply(ctx, { root: path.join(os.tmpdir(), 'agape-llm-apply-vault'), repoSrc: srcDir })
  assert.equal(tools.size, 5)
  assert.deepEqual([...adapters.keys()], ['agape'])
  const adapter = adapters.get('agape')
  assert.equal(adapter.providerInfo(PROVIDER_ID).name, 'Agape Companion')
  assert.equal(typeof adapter.stream, 'function')
  assert.equal(typeof cleanup, 'function')
  cleanup()
  assert.equal(tools.size, 0)
  assert.equal(adapters.size, 0)
  cleanup()
  assert.equal(tools.size, 0)
  assert.equal(adapters.size, 0)
})

// ---------------------------------------------------------------------------
// Bug fix: DSH system reminders must never be read as the human prompt
// ---------------------------------------------------------------------------

const reminderOnly = (inner) => `<system-reminder>\n${inner}\n</system-reminder>`
const TIME_REMINDER = reminderOnly(
  'Time sampled while preparing turn 1, step 1: 2026-12-15T20:53:33+07:00[Asia/Jakarta]\n'
  + 'Browser time zone for this request: unavailable. Ask the user to clarify otherwise-unqualified times.',
)

test('a trailing system-reminder-only user message is skipped; the real human prompt reaches sidecar chat', async () => {
  const { adapter, bridge } = makeAdapter(() => ({ text: 'Hello human.', route: 'local' }))
  const options = {
    ...baseOptions(),
    purpose: undefined,
    messages: [
      system('You are a helpful assistant.'),
      user('Hello Agape, are you there?'),
      assistant('First answer'),
      user(TIME_REMINDER),
    ],
  }
  assert.equal(extractLatestUserText(options.messages), 'Hello Agape, are you there?')
  const chunks = await collect(adapter.stream(options))
  assert.equal(bridge.calls.length, 1)
  assert.equal(bridge.calls[0].method, 'chat')
  assert.deepEqual(bridge.calls[0].params, { text: 'Hello Agape, are you there?', session_id: 'session-abc' })
  const wire = JSON.stringify(bridge.calls[0].params)
  for (const leaked of ['system-reminder', 'Time sampled', 'Browser time zone', 'DSH SECRET SYSTEM PROMPT']) {
    assert.equal(wire.includes(leaked), false, leaked)
  }
  assert.equal(
    chunks.find((chunk) => chunk.type === 'text-delta').text,
    'Hello human.\n\n*— local*',
  )
  assert.deepEqual(chunks.at(-1), { type: 'finish', reason: { kind: 'stop' } })
})

test('multiple and case-insensitive XML-ish system reminders are stripped from human text', () => {
  const message = {
    role: 'user',
    content: [{
      type: 'text',
      text: 'Keep this <SYSTEM-REMINDER source="ctx">hidden A</SYSTEM-REMINDER> middle '
        + '<system-reminder>hidden B <nested>x</nested></system-reminder> end',
    }],
  }
  const text = extractLatestUserText([message])
  assert.match(text, /^Keep this/)
  assert.match(text, /middle/)
  assert.match(text, /end$/)
  assert.equal(/system-reminder/i.test(text), false)
  assert.equal(text.includes('hidden'), false)
  assert.equal(extractLatestUserText([user('Real question <system-reminder/>')]), 'Real question')
  assert.equal(extractLatestUserText([user('Real question <system-reminder type="x" />')]), 'Real question')
  assert.equal(extractLatestUserText([user('Real question <system-reminder>cut off without close')]), 'Real question')
  assert.equal(stripSystemReminders(`a${TIME_REMINDER}b`).trim(), 'a b')
  assert.equal(stripSystemReminders(undefined), '')
})

test('reminder-only conversations yield no human text and never call sidecar chat', async () => {
  const { adapter, bridge } = makeAdapter(() => ({ text: 'must not be used', route: 'local' }))
  const options = { ...baseOptions(), messages: [system('s'), user(TIME_REMINDER), user(reminderOnly('another reminder'))] }
  assert.equal(extractLatestUserText(options.messages), '')
  await assert.rejects(collect(adapter.stream(options)), (error) => error.code === 'INVALID_REQUEST')
  assert.equal(bridge.calls.length, 0)
})

test('session-id fallback never seeds from reminder text', () => {
  const options = {
    messages: [
      user(reminderOnly('secret reminder seed words')),
      user('Actual human text'),
      user(TIME_REMINDER),
    ],
  }
  const id = deriveSessionId(options)
  assert.match(id, /^dsh-[0-9a-f]{32}$/)
  assert.equal(id, deriveSessionId({ messages: [user('Actual human text')] }))
  assert.equal(id.includes('secret'), false)
  const onlyReminder = deriveSessionId({ messages: [user(reminderOnly('only a reminder'))] })
  assert.match(onlyReminder, /^dsh-[0-9a-f]{32}$/)
  assert.equal(onlyReminder.includes('reminder'), false)
})

// ---------------------------------------------------------------------------
// Bug fix: auxiliary DSH purposes never touch Agape memory
// ---------------------------------------------------------------------------

test('session-title purpose returns a deterministic local title and never calls Agape chat', async () => {
  const { adapter, bridge } = makeAdapter(() => ({ text: 'SHOULD NOT BE USED', route: 'local' }))
  const prompt = `Generate the session title from this JSON array of human messages:\n${JSON.stringify([
    { seq: 9, text: 'Hello Agape, help me design the Ashua HUD floating panel' },
  ])}`
  const options = {
    provider: PROVIDER_ID,
    model: MODEL_ID,
    messages: [{ role: 'user', content: [{ type: 'text', text: prompt }] }],
    system: 'Create a concise title for an AI coding-assistant session from the supplied human messages.',
    sessionId: 'session-abc',
    purpose: 'session-title',
    maxTokens: 32,
  }
  const title = 'Hello Agape, help me design the Ashua HUD…'
  const chunks = await collect(adapter.stream(options))
  assert.equal(bridge.calls.length, 0)
  assert.equal(chunks.find((chunk) => chunk.type === 'text-delta').text, title)
  assert.deepEqual(chunks.find((chunk) => chunk.type === 'block-end').block, { type: 'text', text: title })
  assert.deepEqual(chunks.at(-1), { type: 'finish', reason: { kind: 'stop' } })
  assert.equal(chunks.at(-2).type, 'usage')
  assert.equal(chunks.at(-2).usage.outputTokens, estimateTokens(title))
  const again = await collect(adapter.stream(options))
  assert.deepEqual(again, chunks)
  assert.equal(title.includes('\n'), false)
  assert.ok([...title].length <= 60)
})

test('session-title update frame derives a one-line plain title from the first human message', async () => {
  const { adapter, bridge } = makeAdapter(() => ({ text: 'SHOULD NOT BE USED', route: 'local' }))
  const prompt = `Update the session title from this JSON object:\n${JSON.stringify({
    currentTitle: 'Old title',
    messages: [
      { seq: 1, text: 'Build the **memory** map overlay\nwith a live dot grid' },
      { seq: 4, text: 'continue' },
    ],
  })}`
  const { text } = await collect(adapter.stream({
    provider: PROVIDER_ID,
    model: MODEL_ID,
    messages: [{ role: 'user', content: [{ type: 'text', text: prompt }] }],
    sessionId: 'session-abc',
    purpose: 'session-title',
  })).then((chunks) => ({ text: chunks.find((chunk) => chunk.type === 'text-delta').text }))
  assert.equal(text, 'Build the memory map overlay with a live…')
  assert.equal(bridge.calls.length, 0)
  assert.equal(text.includes('\n'), false)
  assert.equal(text.includes('*'), false)
})

test('session-title with an unparseable prompt still answers locally with the fallback title', async () => {
  const { adapter, bridge } = makeAdapter(() => ({ text: 'SHOULD NOT BE USED', route: 'local' }))
  const chunks = await collect(adapter.stream({
    provider: PROVIDER_ID,
    model: MODEL_ID,
    messages: [{ role: 'user', content: [{ type: 'text', text: 'Generate the session title from this JSON array of human messages:\nnot json' }] }],
    sessionId: 'session-abc',
    purpose: 'session-title',
  }))
  assert.equal(chunks.find((chunk) => chunk.type === 'text-delta').text, 'Agape conversation')
  assert.equal(chunks.at(-1).reason.kind, 'stop')
  assert.equal(bridge.calls.length, 0)
  assert.equal(buildDeterministicTitle([]), 'Agape conversation')
})

for (const purpose of ['compaction', 'auto-review', 'timeline-report', 'future-purpose', '', 'session-title\nforged']) {
  test(`auxiliary purpose ${JSON.stringify(purpose)} fails UNSUPPORTED_OPTION without touching sidecar chat`, async () => {
    const { adapter, bridge } = makeAdapter(() => ({ text: 'must not be used', route: 'local' }))
    const options = { ...baseOptions(), purpose }
    const seen = []
    await assert.rejects(async () => {
      for await (const chunk of adapter.stream(options)) seen.push(chunk)
    }, (error) => {
      assert.equal(error.code, 'UNSUPPORTED_OPTION')
      assert.equal(error.failure.code, 'UNSUPPORTED_OPTION')
      assert.match(error.message, /was not sent to the Agape sidecar/)
      assert.equal(error.message.includes('\n'), false)
      assert.equal(error.message.includes('DSH SECRET SYSTEM PROMPT'), false)
      return true
    })
    assert.equal(seen.length, 0)
    assert.equal(bridge.calls.length, 0)
  })
}

test('ordinary conversation (purpose undefined) still routes to sidecar chat', async () => {
  const { adapter, bridge } = makeAdapter(() => ({ text: 'Ordinary reply', route: 'local' }))
  const options = { ...baseOptions(), purpose: undefined }
  const chunks = await collect(adapter.stream(options))
  assert.equal(bridge.calls.length, 1)
  assert.equal(bridge.calls[0].method, 'chat')
  assert.equal(
    chunks.find((chunk) => chunk.type === 'text-delta').text,
    'Ordinary reply\n\n*— local*',
  )
  assert.deepEqual(chunks.at(-1), { type: 'finish', reason: { kind: 'stop' } })
})
