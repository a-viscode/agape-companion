import test from 'node:test'
import assert from 'node:assert/strict'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

import { BridgeError } from '../bridge.js'
import { ConfigError, DEFAULT_ROOT, apply, inject, registerTools, resolveConfig } from '../index.js'

const repoRoot = fileURLToPath(new URL('../..', import.meta.url))
const srcDir = path.join(repoRoot, 'src')
const EXT_A = 'C:' + '\\tmp\\ext-vault-a'
const EXT_B = 'C:' + '\\tmp\\ext-vault-b'

class FakeBridge {
  constructor(handler) {
    this.handler = handler
    this.calls = []
    this.disposed = false
  }

  async request(method, params, options) {
    this.calls.push({ method, params, options })
    return this.handler(method, params, options)
  }

  dispose() {
    this.disposed = true
    return Promise.resolve()
  }
}

function makeRegistry() {
  const tools = new Map()
  const ctx = {
    tools: {
      register(definition) {
        if (tools.has(definition.name)) throw new Error(`duplicate tool ${definition.name}`)
        tools.set(definition.name, definition)
        return () => tools.delete(definition.name)
      },
    },
  }
  return { ctx, tools }
}

function setupTools(handler = () => ({}), rawConfig = {}) {
  const cfg = resolveConfig({
    root: path.join(os.tmpdir(), 'agape-tools-unit-vault'),
    repoSrc: srcDir,
    ...rawConfig,
  })
  const bridge = new FakeBridge(handler)
  const { ctx, tools } = makeRegistry()
  const dispose = registerTools(ctx, { cfg, bridge })
  return { cfg, bridge, tools, dispose }
}

// DSH accepts only a JSON Schema subset; walk every parameter/output schema so
// an unsupported keyword (anyOf, minLength, maximum, pattern, ...) fails here
// instead of at plugin activation.
const SUPPORTED_SCHEMA_KEYWORDS = new Set([
  'type', 'oneOf', 'properties', 'required', 'additionalProperties', 'items',
  'enum', 'const', 'description', 'title', 'default',
])

function assertSupportedSchema(schema, label) {
  if (schema === null || typeof schema !== 'object') return
  for (const key of Object.keys(schema)) {
    assert.ok(SUPPORTED_SCHEMA_KEYWORDS.has(key), `${label}.${key} is not in the supported JSON Schema subset`)
    if (key === 'properties') {
      for (const [property, subschema] of Object.entries(schema.properties)) {
        assertSupportedSchema(subschema, `${label}.properties.${property}`)
      }
    } else if (key === 'items') {
      assertSupportedSchema(schema.items, `${label}.items`)
    } else if (key === 'oneOf') {
      assert.ok(Array.isArray(schema.oneOf) && schema.oneOf.length > 0, `${label}.oneOf must be a non-empty array`)
      schema.oneOf.forEach((subschema, index) => assertSupportedSchema(subschema, `${label}.oneOf[${index}]`))
    }
  }
}

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

test('resolveConfig defaults, key set and default memory vault', () => {
  const cfg = resolveConfig()
  assert.equal(cfg.root, path.join(os.homedir(), '.agape-companion'))
  assert.equal(cfg.root, DEFAULT_ROOT)
  assert.equal(cfg.vaultDir, null)
  assert.deepEqual(cfg.readOnlyVaults, [])
  assert.equal(cfg.allowExternalMemoryToCloud, false)
  assert.equal(cfg.python, 'python')
  assert.equal(cfg.host, 'http://localhost:11434')
  assert.equal(cfg.model, 'gemma4:e4b')
  assert.equal(cfg.cloudModel, 'deepseek-chat')
  assert.equal(cfg.baseUrl, null)
  assert.equal(cfg.sessionCap, null)
  assert.equal(cfg.dayCap, null)
  assert.equal(cfg.monthCap, null)
  assert.equal(cfg.currency, 'CNY')
  assert.equal(cfg.timeoutMs, 450000)
  assert.ok(cfg.timeoutMs >= 420000)
  assert.equal(cfg.localTimeoutMs, 420000)
  assert.equal(cfg.init, false)
  assert.equal(cfg.repoSrc, path.resolve(repoRoot, 'src'))
  assert.equal(cfg.cwd, path.resolve(repoRoot, 'plugin'))
  assert.deepEqual(Object.keys(cfg).sort(), [
    'allowExternalMemoryToCloud', 'baseUrl', 'cloudModel', 'currency', 'cwd', 'dayCap', 'host',
    'init', 'localTimeoutMs', 'model', 'monthCap', 'python', 'readOnlyVaults', 'repoSrc', 'root',
    'sessionCap', 'timeoutMs', 'vaultDir',
  ])
})

test('resolveConfig accepts documented overrides and rejects invalid types/numbers', () => {
  const cfg = resolveConfig({
    root: 'C:\\tmp\\agape-override-vault',
    vaultDir: 'C:\\tmp\\agape-vault',
    readOnlyVaults: [EXT_A, EXT_B],
    allowExternalMemoryToCloud: true,
    python: 'C:\\Python315\\python.exe',
    host: 'https://localhost:11434',
    model: 'gemma4:latest',
    cloudModel: 'deepseek-reasoner',
    baseUrl: 'https://api.example.invalid/v1',
    sessionCap: '0.5',
    dayCap: '2',
    monthCap: 10,
    currency: 'IDR',
    timeoutMs: 1234,
    localTimeoutMs: 600000,
    init: true,
    repoSrc: 'relative-src',
    ignoredKey: 'never forwarded',
  })
  assert.equal(cfg.sessionCap, 0.5)
  assert.equal(cfg.dayCap, 2)
  assert.equal(cfg.monthCap, 10)
  assert.equal(cfg.currency, 'IDR')
  assert.equal(cfg.timeoutMs, 1234)
  assert.equal(cfg.localTimeoutMs, 600000)
  assert.equal(cfg.vaultDir, path.resolve('C:\\tmp\\agape-vault'))
  assert.deepEqual(cfg.readOnlyVaults, [
    path.resolve('C:\\tmp\\ext-vault-a'),
    path.resolve('C:\\tmp\\ext-vault-b'),
  ])
  assert.equal(cfg.allowExternalMemoryToCloud, true)
  assert.equal(cfg.init, true)
  assert.equal(cfg.repoSrc, path.resolve(repoRoot, 'plugin', 'relative-src'))
  assert.equal(Object.hasOwn(cfg, 'ignoredKey'), false)
  assert.equal(resolveConfig({ baseUrl: '' }).baseUrl, null)
  assert.equal(resolveConfig({ vaultDir: '' }).vaultDir, null)
  assert.deepEqual(resolveConfig({ readOnlyVaults: null }).readOnlyVaults, [])
  assert.equal(resolveConfig({ allowExternalMemoryToCloud: null }).allowExternalMemoryToCloud, false)
  assert.equal(resolveConfig({ root: 'C:\\tmp\\x', sessionCap: null, dayCap: null, monthCap: null }).sessionCap, null)

  const bad = [
    'not-an-object',
    [],
    { root: 123 },
    { root: '   ' },
    { root: 'C:\\tmp\\bad\nroot' },
    { python: 42 },
    { host: 'ftp://localhost' },
    { host: 'not a url' },
    { baseUrl: 'ftp://example.invalid' },
    { model: '' },
    { cloudModel: 'bad\nmodel' },
    { sessionCap: 0.5 },
    { dayCap: 1, monthCap: 2 },
    { sessionCap: 0, dayCap: 1, monthCap: 2 },
    { sessionCap: true, dayCap: 1, monthCap: 2 },
    { sessionCap: 'abc', dayCap: 1, monthCap: 2 },
    { currency: '' },
    { timeoutMs: 50 },
    { timeoutMs: 3600001 },
    { timeoutMs: '1000' },
    { timeoutMs: 10.5 },
    { localTimeoutMs: 50 },
    { localTimeoutMs: 3600001 },
    { localTimeoutMs: '1000' },
    { localTimeoutMs: 10.5 },
    { localTimeoutMs: true },
    { vaultDir: 123 },
    { vaultDir: 'C:\\tmp\\bad\nvault' },
    { readOnlyVaults: EXT_A },
    { readOnlyVaults: [123] },
    { readOnlyVaults: [''] },
    { readOnlyVaults: ['   '] },
    { readOnlyVaults: ['bad\nvault'] },
    { readOnlyVaults: ['x'.repeat(2001)] },
    { readOnlyVaults: Array.from({ length: 17 }, (_, index) => `vault-${index}`) },
    { allowExternalMemoryToCloud: 'yes' },
    { allowExternalMemoryToCloud: 1 },
    { init: 'yes' },
  ]
  for (const input of bad) {
    assert.throws(() => resolveConfig(input), ConfigError, JSON.stringify(input))
  }
})

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

test('registers exactly five tools with schemas, descriptions and renderers', () => {
  assert.deepEqual(inject, ['tools', 'llm'])
  const { tools, dispose } = setupTools()
  assert.deepEqual([...tools.keys()], [
    'agape_chat', 'agape_recall', 'agape_remember', 'agape_weekly_review', 'agape_status',
  ])
  for (const [name, definition] of tools) {
    assert.equal(definition.name, name)
    assert.equal(typeof definition.description, 'string')
    assert.ok(definition.description.length > 30)
    assert.equal(definition.parameters.type, 'object')
    assert.equal(definition.parameters.additionalProperties, false)
    assert.equal(typeof definition.execute, 'function')
    assert.equal(definition.output.schema.type, 'object')
    assert.equal(typeof definition.output.render, 'function')
    assertSupportedSchema(definition.parameters, `${name}.parameters`)
    assertSupportedSchema(definition.output.schema, `${name}.output.schema`)
  }
  const chat = tools.get('agape_chat')
  assert.deepEqual(chat.parameters.required, ['text'])
  assert.equal(chat.parameters.properties.text.type, 'string')
  assert.deepEqual(chat.output.schema.properties.reply.properties.provider.oneOf, [{ type: 'string' }, { type: 'null' }])
  assert.deepEqual(chat.output.schema.properties.reply.properties.model.oneOf, [{ type: 'string' }, { type: 'null' }])
  assert.deepEqual(chat.output.schema.properties.reply.properties.reservation_id.oneOf, [{ type: 'string' }, { type: 'null' }])
  assert.equal(chat.parameters.properties.session_id.type, 'string')
  assert.match(chat.description, /refuse/)
  assert.match(chat.description, /route/)
  const recall = tools.get('agape_recall')
  assert.deepEqual(recall.parameters.required, ['query'])
  assert.equal(recall.parameters.properties.limit.type, 'integer')
  assert.match(recall.parameters.properties.limit.description, /1-50/)
  assert.equal(recall.parameters.properties.token_budget.type, 'integer')
  assert.match(recall.parameters.properties.token_budget.description, /1-100000/)
  const remember = tools.get('agape_remember')
  assert.deepEqual(remember.parameters.required, ['role', 'content'])
  const weekly = tools.get('agape_weekly_review')
  assert.deepEqual(weekly.parameters.required, ['notes'])
  assert.equal(weekly.parameters.properties.today.type, 'string')
  assert.match(weekly.parameters.properties.today.description, /YYYY-MM-DD/)
  const status = tools.get('agape_status')
  assert.deepEqual(status.parameters.properties, {})
  assert.deepEqual(status.output.schema.properties.status.properties.spend.properties.session.oneOf, [{ type: 'number' }, { type: 'null' }])
  assert.deepEqual(status.output.schema.properties.status.properties.spend.properties.currency.oneOf, [{ type: 'string' }, { type: 'null' }])
  assert.match(status.description, /ping/i)
  dispose()
  assert.equal(tools.size, 0)
})

test('apply registers tools and cleans up through ctx.effect without spawning', () => {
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
  apply(ctx, { root: path.join(os.tmpdir(), 'agape-apply-unit-vault'), repoSrc: srcDir })
  assert.equal(tools.size, 5)
  assert.deepEqual([...adapters.keys()], ['agape'])
  assert.equal(typeof adapters.get('agape').stream, 'function')
  assert.equal(adapters.get('agape').providerInfo('agape').name, 'Agape Companion')
  assert.equal(typeof cleanup, 'function')
  cleanup()
  assert.equal(tools.size, 0)
  assert.equal(adapters.size, 0)
  cleanup()
  assert.equal(tools.size, 0)
  assert.equal(adapters.size, 0)
})

// ---------------------------------------------------------------------------
// Happy paths and rendering
// ---------------------------------------------------------------------------

test('agape_chat forwards only allow-listed fields and renders the route', async () => {
  const reply = {
    text: 'Hello, friend.',
    route: 'local',
    provider: 'ollama',
    model: 'gemma4:e4b',
    reason: 'local default',
    reservation_id: null,
    memory: [],
    cost: 0.0123,
    currency: 'CNY',
  }
  const { tools, bridge } = setupTools(() => reply)
  const chat = tools.get('agape_chat')
  // JSON.parse gives an own "__proto__" key while keeping Object.prototype.
  const args = JSON.parse(
    '{"text":"  Hello there  ","session_id":" s1 ","extra":"ignored","token_budget":1,"__proto__":{"polluted":true}}',
  )
  const result = await chat.execute(args)
  assert.deepEqual(result, { ok: true, reply })
  assert.equal({}.polluted, undefined)
  assert.equal(bridge.calls.length, 1)
  assert.equal(bridge.calls[0].method, 'chat')
  assert.deepEqual(bridge.calls[0].params, { text: '  Hello there  ', session_id: 's1' })
  assert.equal(bridge.calls[0].options.timeoutMs, 450000)
  const rendered = chat.output.render({}, result)[0].text
  assert.match(rendered, /Hello, friend\./)
  assert.match(rendered, /route: local/)
  assert.match(rendered, /provider: ollama \/ gemma4:e4b/)
  assert.match(rendered, /cost: ¥0\.0123/)
  await chat.execute({ text: 'again' })
  assert.deepEqual(bridge.calls[1].params, { text: 'again', session_id: 'default' })
})

test('agape_chat keeps route refuse as ok:true and render calls it out', async () => {
  const { tools } = setupTools(() => ({
    text: 'I cannot take this to the cloud right now.',
    route: 'refuse',
    provider: null,
    model: null,
    reason: 'session cap reached',
    reservation_id: null,
    memory: [],
    cost: 0,
    currency: 'CNY',
  }))
  const chat = tools.get('agape_chat')
  const result = await chat.execute({ text: 'phone a friend' })
  assert.equal(result.ok, true)
  assert.equal(result.reply.route, 'refuse')
  const rendered = chat.output.render({}, result)[0].text
  assert.match(rendered, /route: refuse/)
  assert.match(rendered, /reason: session cap reached/)
  assert.match(rendered, /cost: ¥0\.00/)
})

test('renderChat includes cost only when cost and currency are valid', async () => {
  const base = { text: 'Cost check', route: 'local', provider: 'ollama', model: 'm', reason: '', memory: [] }
  const invalid = [
    {},
    { cost: 0.5 },
    { currency: 'CNY' },
    { cost: Number.NaN, currency: 'CNY' },
    { cost: -0.1, currency: 'CNY' },
    { cost: '0.5', currency: 'CNY' },
    { cost: 0.5, currency: '   ' },
  ]
  for (const extra of invalid) {
    const { tools } = setupTools(() => ({ ...base, ...extra }))
    const result = await tools.get('agape_chat').execute({ text: 'hi' })
    assert.equal(result.ok, true)
    const rendered = tools.get('agape_chat').output.render({}, result)[0].text
    assert.equal(rendered.includes('cost:'), false)
  }
  const { tools } = setupTools(() => ({ ...base, cost: 0.0123, currency: 'USD' }))
  const result = await tools.get('agape_chat').execute({ text: 'hi' })
  assert.match(
    tools.get('agape_chat').output.render({}, result)[0].text,
    /\[route: local · provider: ollama \/ m · memory hits: 0 · cost: \$0\.0123\]$/,
  )
})

test('agape_recall forwards optional bounds, returns hits and renders provenance', async () => {
  const { tools, bridge } = setupTools(() => ({
    hits: [{ kind: 'turn', source: 'turn:t1', text: 'Rest on Sunday.', score: 1.2 }],
  }))
  const recall = tools.get('agape_recall')
  const result = await recall.execute({ query: 'Sunday', limit: 5, token_budget: 500, evil: 1 })
  assert.equal(result.ok, true)
  assert.equal(result.hits.length, 1)
  assert.deepEqual(bridge.calls[0], {
    method: 'recall',
    params: { query: 'Sunday', limit: 5, token_budget: 500 },
    options: { timeoutMs: 60000 },
  })
  await recall.execute({ query: 'Sunday' })
  assert.deepEqual(bridge.calls[1].params, { query: 'Sunday' })
  assert.match(recall.output.render({}, result)[0].text, /1 hit\(s\)/)
  assert.match(recall.output.render({}, result)[0].text, /\[turn · turn:t1\] Rest on Sunday\./)
})

test('agape_remember forwards role/content/session with a default session', async () => {
  const { tools, bridge } = setupTools((_method, params) => ({
    turn_id: 't1',
    session_id: params.session_id,
    role: params.role,
    content: params.content,
    created_at: '2026-12-15T00:00:00Z',
  }))
  const remember = tools.get('agape_remember')
  const result = await remember.execute({ role: ' user ', content: 'Remember this.', session_id: ' sess-1 ', extra: 'x' })
  assert.equal(result.ok, true)
  assert.equal(result.turn.session_id, 'sess-1')
  assert.deepEqual(bridge.calls[0].params, { session_id: 'sess-1', role: 'user', content: 'Remember this.' })
  assert.equal(bridge.calls[0].options.timeoutMs, 60000)
  await remember.execute({ role: 'assistant', content: 'Noted.' })
  assert.equal(bridge.calls[1].params.session_id, 'default')
  assert.match(remember.output.render({}, result)[0].text, /Remembered user turn t1 in session sess-1\./)
})

test('agape_weekly_review forwards notes and valid today only', async () => {
  const review = {
    runbook: 'weekly-review',
    path: 'vault/plans/2026-12-15-weekly-review.md',
    text: '# Weekly review',
    provider: 'ollama',
    model: 'gemma4:e4b',
    route: 'local',
  }
  const { tools, bridge } = setupTools(() => review)
  const weekly = tools.get('agape_weekly_review')
  const result = await weekly.execute({ notes: 'notes', today: '2026-12-15', extra: 'ignored' })
  assert.deepEqual(result, { ok: true, review })
  assert.deepEqual(bridge.calls[0], {
    method: 'weekly_review',
    params: { notes: 'notes', today: '2026-12-15' },
    options: { timeoutMs: 450000 },
  })
  const rendered = weekly.output.render({}, result)[0].text
  assert.match(rendered, /route: local/)
  assert.match(rendered, /2026-12-15-weekly-review\.md/)
  await weekly.execute({ notes: 'notes only' })
  assert.deepEqual(bridge.calls[1].params, { notes: 'notes only' })
  for (const today of ['2026-02-30', '2026-13-01', '15-12-2026', '2026-2-3', '2026-12-15T00:00:00Z']) {
    const before = bridge.calls.length
    const bad = await weekly.execute({ notes: 'n', today })
    assert.equal(bad.ok, false)
    assert.equal(bad.code, 'invalid_params')
    assert.match(bad.error, /today/)
    assert.equal(bridge.calls.length, before)
  }
  for (const leap of ['2024-02-29', '2026-01-31', '2026-12-31']) {
    const good = await weekly.execute({ notes: 'n', today: leap })
    assert.equal(good.ok, true, leap)
  }
})

test('agape_status combines ping and spend, caps timeouts and renders budget state', async () => {
  const { tools, bridge } = setupTools((method) => {
    if (method === 'ping') return { ok: true, name: 'agape-companion', version: '0.1.0' }
    return {
      session: 0.1, day: 0.2, month: 0.3, currency: 'CNY', configured: true,
      session_cap: 0.05, day_cap: 0.1, month_cap: 0.5, cloud_ready: true,
    }
  })
  const status = tools.get('agape_status')
  const result = await status.execute({})
  assert.equal(result.ok, true)
  assert.equal(result.status.ping.name, 'agape-companion')
  assert.equal(result.status.spend.configured, true)
  assert.deepEqual(bridge.calls.map((call) => call.method), ['ping', 'spend'])
  assert.equal(bridge.calls[0].options.timeoutMs, 15000)
  assert.equal(bridge.calls[1].options.timeoutMs, 15000)
  const rendered = status.output.render({}, result)[0].text
  assert.match(rendered, /Connected to agape-companion 0\.1\.0/)
  assert.equal(
    rendered,
    'Connected to agape-companion 0.1.0 · cloud ready · spent session ¥0.1 / day ¥0.2 / month ¥0.3 · caps session ¥0.05 / day ¥0.1 / month ¥0.5',
  )

  const unconfigured = setupTools((method) => {
    if (method === 'ping') return { ok: true, name: 'agape-companion', version: '0.1.0' }
    return { session: null, day: null, month: null, currency: null, configured: false }
  })
  const plain = await unconfigured.tools.get('agape_status').execute({})
  assert.equal(plain.ok, true)
  assert.match(unconfigured.tools.get('agape_status').output.render({}, plain)[0].text, /not configured/)

  const failing = setupTools((method) => {
    if (method === 'ping') return { ok: true, name: 'agape-companion', version: '0.1.0' }
    throw new BridgeError('budget_error', 'budget is unavailable')
  })
  const failed = await failing.tools.get('agape_status').execute({})
  assert.deepEqual(failed, { ok: false, code: 'budget_error', error: 'budget is unavailable' })
  assert.match(failing.tools.get('agape_status').output.render({}, failed)[0].text, /agape_status failed \[budget_error\]: budget is unavailable/)
})

test('agape_status renders cloud ready, missing key and caps-not-set states plainly', () => {
  const ping = { ok: true, name: 'agape-companion', version: '0.1.0' }
  const status = (spend) => ({ ok: true, status: { ping, spend } })
  const cases = [
    {
      name: 'ready',
      spend: {
        session: 0, day: 0, month: 0, currency: 'CNY', configured: true,
        session_cap: 0.05, day_cap: 0.10, month_cap: 0.50, cloud_ready: true,
      },
      expected: 'Connected to agape-companion 0.1.0 · cloud ready · spent session ¥0 / day ¥0 / month ¥0 · caps session ¥0.05 / day ¥0.1 / month ¥0.5',
    },
    {
      name: 'missing key',
      spend: {
        session: 0, day: 0, month: 0, currency: 'CNY', configured: true,
        session_cap: 0.05, day_cap: 0.10, month_cap: 0.50, cloud_ready: false,
      },
      expected: 'Connected to agape-companion 0.1.0 · local-only — cloud not configured: missing API key · spent session ¥0 / day ¥0 / month ¥0 · caps session ¥0.05 / day ¥0.1 / month ¥0.5',
    },
    {
      name: 'caps not set',
      spend: {
        session: null, day: null, month: null, currency: null, configured: false,
        session_cap: null, day_cap: null, month_cap: null, cloud_ready: false,
      },
      expected: 'Connected to agape-companion 0.1.0 · local-only — cloud not configured: caps not set · spent session not set / day not set / month not set · caps session not set / day not set / month not set',
    },
  ]
  for (const { spend, expected } of cases) {
    const { tools } = setupTools((method) => (method === 'ping' ? ping : spend))
    const rendered = tools.get('agape_status').output.render({}, status(spend))[0].text
    assert.equal(rendered, expected)
  }
})

// ---------------------------------------------------------------------------
// Validation and errors
// ---------------------------------------------------------------------------

test('argument validation rejects wrong types and ranges without calling the bridge', async () => {
  const { tools, bridge } = setupTools(() => ({
    hits: [],
    reply: { text: '', route: 'local' },
    turn: {},
    review: { text: '', path: '' },
  }))
  const chat = tools.get('agape_chat')
  const recall = tools.get('agape_recall')
  const remember = tools.get('agape_remember')
  const weekly = tools.get('agape_weekly_review')
  const status = tools.get('agape_status')
  const cases = [
    [chat, null, /arguments must be a JSON object/],
    [chat, [], /arguments must be a JSON object/],
    [chat, 'x', /arguments must be a JSON object/],
    [chat, {}, /text is required/],
    [chat, { text: '   ' }, /text must be a non-empty string/],
    [chat, { text: 5 }, /text must be a string/],
    [chat, { text: 'x'.repeat(20001) }, /text must be at most 20000 characters/],
    [chat, { text: 'hi', session_id: 7 }, /session_id must be a string/],
    [chat, { text: 'hi', session_id: 'a\nb' }, /session_id must not contain control characters/],
    [chat, { text: 'hi', session_id: '' }, /session_id must be a non-empty string/],
    [recall, {}, /query is required/],
    [recall, { query: 1 }, /query must be a string/],
    [recall, { query: 'q', limit: 0 }, /limit must be an integer between 1 and 50/],
    [recall, { query: 'q', limit: 51 }, /limit must be an integer between 1 and 50/],
    [recall, { query: 'q', limit: 1.5 }, /limit must be an integer between 1 and 50/],
    [recall, { query: 'q', limit: '5' }, /limit must be an integer between 1 and 50/],
    [recall, { query: 'q', limit: true }, /limit must be an integer between 1 and 50/],
    [recall, { query: 'q', token_budget: 0 }, /token_budget must be an integer between 1 and 100000/],
    [recall, { query: 'q', token_budget: 100001 }, /token_budget must be an integer between 1 and 100000/],
    [remember, {}, /role is required/],
    [remember, { role: 'user' }, /content is required/],
    [remember, { role: '', content: 'x' }, /role must be a non-empty string/],
    [remember, { role: 'user', content: 'x'.repeat(20001) }, /content must be at most 20000 characters/],
    [remember, { role: 'u'.repeat(33), content: 'x' }, /role must be at most 32 characters/],
    [weekly, {}, /notes is required/],
    [weekly, { notes: '   ' }, /notes must be a non-empty string/],
    [weekly, { notes: 'x'.repeat(20001) }, /notes must be at most 20000 characters/],
    [weekly, { notes: 'n', today: '2026/12/15' }, /today must be a valid date/],
    [weekly, { notes: 'n', today: '2026-02-30' }, /today must be a valid date/],
    [weekly, { notes: 'n', today: 20261215 }, /today must be a string/],
    [status, null, /arguments must be a JSON object/],
    [status, [], /arguments must be a JSON object/],
  ]
  for (const [tool, args, pattern] of cases) {
    const result = await tool.execute(args)
    assert.equal(result.ok, false, `${tool.name}: ${JSON.stringify(args)}`)
    assert.equal(result.code, 'invalid_params')
    assert.match(result.error, pattern)
  }
  assert.equal(bridge.calls.length, 0)
  for (const tool of tools.values()) {
    const rendered = tool.output.render({}, { ok: false, code: 'invalid_params', error: 'bad args' })[0].text
    assert.match(rendered, new RegExp(`^${tool.name} failed \\[invalid_params\\]: bad args$`))
  }
})

test('bridge failures surface safe errors and unexpected throw text is not echoed', async () => {
  const secret = 'sk-tools-secret-do-not-print'
  let { tools } = setupTools(() => {
    throw new BridgeError('provider_error', 'provider rejected key [redacted]')
  })
  const chatResult = await tools.get('agape_chat').execute({ text: 'hi' })
  assert.deepEqual(chatResult, { ok: false, code: 'provider_error', error: 'provider rejected key [redacted]' })

  tools = setupTools(() => {
    throw new Error(`unexpected failure with ${secret}`)
  }).tools
  const recallResult = await tools.get('agape_recall').execute({ query: 'q' })
  assert.deepEqual(recallResult, { ok: false, code: 'bridge_error', error: 'sidecar request failed' })
  assert.ok(!JSON.stringify(recallResult).includes(secret))
  assert.ok(!tools.get('agape_recall').output.render({}, recallResult)[0].text.includes(secret))

  tools = setupTools(() => ({ hits: 'not-an-array' })).tools
  const shapeResult = await tools.get('agape_recall').execute({ query: 'q' })
  assert.deepEqual(shapeResult, {
    ok: false,
    code: 'invalid_response',
    error: 'sidecar returned an unexpected recall result',
  })

  tools = setupTools(() => ({
    text: 'only text',
    route: 'local',
    provider: null,
    model: null,
    reason: '',
    reservation_id: null,
    memory: [],
  })).tools
  const valid = await tools.get('agape_chat').execute({ text: 'hi' })
  assert.equal(valid.ok, true)
  assert.deepEqual(Object.keys(valid.reply).sort(), [
    'memory', 'model', 'provider', 'reason', 'reservation_id', 'route', 'text',
  ])
  const badChatReply = await setupTools(() => ({ nope: true })).tools.get('agape_chat').execute({ text: 'hi' })
  assert.deepEqual(badChatReply, {
    ok: false,
    code: 'invalid_response',
    error: 'sidecar returned an unexpected chat reply',
  })
})

test('short tool timeouts are capped by timeoutMs', async () => {
  const { tools, bridge } = setupTools((method) => {
    if (method === 'ping') return { ok: true, name: 'agape-companion', version: '0.1.0' }
    if (method === 'spend') return { configured: false, session: null, day: null, month: null, currency: null }
    return { hits: [] }
  }, { timeoutMs: 400 })
  const statusResult = await tools.get('agape_status').execute({})
  assert.equal(statusResult.ok, true)
  assert.equal(bridge.calls[0].options.timeoutMs, 400)
  assert.equal(bridge.calls[1].options.timeoutMs, 400)
  await tools.get('agape_recall').execute({ query: 'q' })
  assert.equal(bridge.calls[2].options.timeoutMs, 400)
})
