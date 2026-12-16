import test from 'node:test'
import assert from 'node:assert/strict'
import { spawn as realSpawn } from 'node:child_process'
import { mkdtemp, writeFile, rm } from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

import { BridgeError, buildSidecarArgs, createBridge } from '../bridge.js'
import { resolveConfig } from '../index.js'

const repoRoot = fileURLToPath(new URL('../..', import.meta.url))
const srcDir = path.join(repoRoot, 'src')
const SECRET = 'sk-test-very-secret-key-12345'
const EXT_A = 'C:' + '\\tmp\\ext-vault-a'
const EXT_B = 'C:' + '\\tmp\\ext-vault-b'

// Fake sidecar spoken to over real pipes. `python -m agape_companion.sidecar ...`
// is translated by the test spawn wrapper to `node fake-sidecar.mjs ...`.
const FIXTURE_SOURCE = [
  "import readline from 'node:readline'",
  'const key = process.env.DEEPSEEK_API_KEY || ""',
  'if (process.env.FAKE_EXIT_ON_START === "1") {',
  '  process.stderr.write("startup failed key=" + key + " auth=Bearer start-secret-token\\n", () => process.exit(4))',
  '} else {',
  '  const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity })',
  '  let activeCount = 0',
  '  const send = (obj) => process.stdout.write(JSON.stringify(obj) + "\\n")',
  '  rl.on("line", (raw) => {',
  '    const text = raw.trim()',
  '    if (!text) return',
  '    let req',
  '    try { req = JSON.parse(text) } catch { return }',
  '    const p = (req && req.params) || {}',
  '    activeCount += 1',
  '    const reply = (result) => { activeCount -= 1; send({ id: req.id, ok: true, result }) }',
  '    const echo = () => ({ method: req.method, params: p, activeAtStart: activeCount, pid: process.pid })',
  '    if (req.method === "crash") {',
  '      process.stderr.write("boom key=" + key + " auth=Bearer crash-secret-token " + (process.env.FAKE_STDERR || "") + "\\n", () => process.exit(3))',
  '      return',
  '    }',
  '    if (req.method === "hang") return',
  '    if (req.method === "oversized") {',
  '      process.stdout.write(JSON.stringify({ id: req.id, ok: true, result: { blob: "x".repeat(Number(p.bytes) || 4096) } }) + "\\n")',
  '      return',
  '    }',
  '    if (req.method === "oversizedNoNewline") {',
  '      process.stdout.write("x".repeat(Number(p.bytes) || 4096))',
  '      return',
  '    }',
  '    if (req.method === "invalid") { process.stdout.write("this is not json\\n"); return }',
  '    if (req.method === "stray") {',
  '      send({ id: "not-" + req.id, ok: true, result: { stray: true } })',
  '      process.stdout.write("\\n\\n")',
  '      process.stdout.write(JSON.stringify({ id: req.id, ok: true, result: { clean: true } }) + "\\n")',
  '      return',
  '    }',
  '    if (p.envelopeError) {',
  '      process.stdout.write(JSON.stringify({ id: req.id, ok: false, error: { code: "provider_error", message: "provider said " + key + " Bearer envelope-token-555" } }) + "\\n")',
  '      return',
  '    }',
  '    if (p.chunked) {',
  '      const line = JSON.stringify({ id: req.id, ok: true, result: { chunked: true, pid: process.pid } }) + "\\n"',
  '      const cut = Math.floor(line.length / 2)',
  '      process.stdout.write(line.slice(0, cut))',
  '      setTimeout(() => { process.stdout.write(line.slice(cut) + (p.afterChunk ? "\\n" : "")) }, 20)',
  '      return',
  '    }',
  '    if (p.delayMs) {',
  '      setTimeout(() => { reply(echo()) }, Number(p.delayMs))',
  '      return',
  '    }',
  '    reply(echo())',
  '  })',
  '  rl.on("close", () => process.exit(0))',
  '}',
].join('\n')

function waitForExit(child, timeoutMs = 2000) {
  return new Promise((resolve) => {
    if (child.exitCode !== null || child.signalCode !== null) {
      resolve()
      return
    }
    const timer = setTimeout(resolve, timeoutMs)
    child.once('exit', () => {
      clearTimeout(timer)
      resolve()
    })
  })
}

async function setup(t, { config = {}, env = {}, bridgeOptions = {} } = {}) {
  const dir = await mkdtemp(path.join(os.tmpdir(), 'agape-bridge-test-'))
  const fixturePath = path.join(dir, 'fake-sidecar.mjs')
  await writeFile(fixturePath, FIXTURE_SOURCE, 'utf8')
  const root = path.join(dir, 'vault')
  const cfg = resolveConfig({ root, repoSrc: srcDir, ...config })
  const calls = []
  const children = []
  const spawnImpl = (cmd, args, options) => {
    calls.push({ cmd, args, options })
    const child = realSpawn(process.execPath, [fixturePath, ...args], options)
    children.push(child)
    return child
  }
  const bridge = createBridge(cfg, {
    spawn: spawnImpl,
    env: { ...process.env, DEEPSEEK_API_KEY: SECRET, ...env },
    ...bridgeOptions,
  })
  t.after(async () => {
    await bridge.dispose()
    await rm(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
  })
  return { bridge, calls, children, cfg, dir, root }
}

test('buildSidecarArgs is deterministic and rejects partial caps', () => {
  const cfg = resolveConfig({
    root: 'C:\\tmp\\agape-vault',
    baseUrl: 'https://example.invalid/v1',
    readOnlyVaults: [EXT_A, EXT_B],
    allowExternalMemoryToCloud: true,
    sessionCap: 0.5,
    dayCap: 2,
    monthCap: 10,
    currency: 'IDR',
    init: true,
  })
  assert.deepEqual(buildSidecarArgs(cfg), [
    '-m', 'agape_companion.sidecar',
    '--root', 'C:\\tmp\\agape-vault',
    '--host', 'http://localhost:11434',
    '--model', 'gemma4:e4b',
    '--cloud-model', 'deepseek-chat',
    '--base-url', 'https://example.invalid/v1',
    '--session-cap', '0.5',
    '--day-cap', '2',
    '--month-cap', '10',
    '--currency', 'IDR',
    '--local-timeout', '420',
    '--read-only-vault', 'C:\\tmp\\ext-vault-a',
    '--read-only-vault', 'C:\\tmp\\ext-vault-b',
    '--allow-external-memory-to-cloud',
    '--init',
  ])
  const minimal = resolveConfig({ root: 'C:\\tmp\\agape-vault' })
  assert.deepEqual(buildSidecarArgs(minimal), [
    '-m', 'agape_companion.sidecar',
    '--root', 'C:\\tmp\\agape-vault',
    '--host', 'http://localhost:11434',
    '--model', 'gemma4:e4b',
    '--cloud-model', 'deepseek-chat',
    '--currency', 'CNY',
    '--local-timeout', '420',
  ])
  const separate = resolveConfig({
    root: 'C:\\tmp\\agape-data',
    vaultDir: 'C:\\tmp\\agape-vault',
    localTimeoutMs: 450500,
  })
  const separateArgs = buildSidecarArgs(separate)
  assert.equal(separateArgs[separateArgs.indexOf('--root') + 1], 'C:\\tmp\\agape-data')
  assert.deepEqual(separateArgs.slice(-4), [
    '--local-timeout', '450.5', '--vault-dir', 'C:\\tmp\\agape-vault',
  ])
  assert.equal(buildSidecarArgs(minimal).includes('--vault-dir'), false)
  assert.equal(buildSidecarArgs(minimal).includes('--read-only-vault'), false)
  assert.equal(buildSidecarArgs(minimal).includes('--allow-external-memory-to-cloud'), false)
  const withExternal = resolveConfig({
    root: 'C:\\tmp\\agape-vault',
    readOnlyVaults: [EXT_A],
  })
  assert.deepEqual(buildSidecarArgs(withExternal).slice(-2), [
    '--read-only-vault', 'C:\\tmp\\ext-vault-a',
  ])
  assert.throws(
    () => buildSidecarArgs({ ...minimal, readOnlyVaults: EXT_A }),
    (err) => err instanceof BridgeError && err.code === 'invalid_config',
  )
  assert.throws(
    () => buildSidecarArgs({ ...minimal, readOnlyVaults: [''] }),
    (err) => err instanceof BridgeError && err.code === 'invalid_config',
  )
  assert.throws(
    () => buildSidecarArgs({ ...minimal, allowExternalMemoryToCloud: 'yes' }),
    (err) => err instanceof BridgeError && err.code === 'invalid_config',
  )
  assert.throws(
    () => buildSidecarArgs({ ...minimal, sessionCap: 0.5, dayCap: null, monthCap: null }),
    (err) => err instanceof BridgeError && err.code === 'invalid_config',
  )
})

test('spawns lazily with argv, inherited env and no shell; reuses one child', async (t) => {
  const { bridge, calls } = await setup(t, { config: { sessionCap: 1, dayCap: 2, monthCap: 3, init: true } })
  assert.equal(calls.length, 0)
  const first = await bridge.request('echo', { a: 1 })
  const second = await bridge.request('echo', { a: 2 })
  assert.equal(calls.length, 1)
  assert.deepEqual(first.params, { a: 1 })
  assert.deepEqual(second.params, { a: 2 })
  assert.equal(first.pid, second.pid)
  const call = calls[0]
  assert.equal(call.cmd, 'python')
  assert.ok(Array.isArray(call.args))
  assert.deepEqual(call.args.slice(0, 2), ['-m', 'agape_companion.sidecar'])
  for (const part of ['--root', '--session-cap', '--day-cap', '--month-cap', '--init']) {
    assert.ok(call.args.includes(part), part)
  }
  assert.equal(call.options.shell, undefined)
  assert.equal(call.options.windowsHide, true)
  assert.deepEqual(call.options.stdio, ['pipe', 'pipe', 'pipe'])
  assert.equal(call.options.env.PYTHONUTF8, '1')
  assert.ok(call.options.env.PYTHONPATH.split(path.delimiter).includes(srcDir))
  assert.equal(call.options.env.DEEPSEEK_API_KEY, SECRET)
  assert.ok(!JSON.stringify(call.args).includes(SECRET))
  assert.ok(!JSON.stringify(call.args).includes('DEEPSEEK_API_KEY'))
})

test('frames lines across chunks, ignores blank lines and stray ids', async (t) => {
  const { bridge, calls } = await setup(t)
  const stray = await bridge.request('stray', {})
  assert.deepEqual(stray, { clean: true })
  const chunked = await bridge.request('chunked', { chunked: true, afterChunk: true })
  assert.equal(chunked.chunked, true)
  assert.equal(calls.length, 1)
})

test('serializes concurrent requests in FIFO order', async (t) => {
  const { bridge, calls } = await setup(t)
  const order = []
  const p1 = bridge.request('slow', { delayMs: 120 }).then((value) => {
    order.push('slow')
    return value
  })
  const p2 = bridge.request('echo', { tag: 2 }).then((value) => {
    order.push('echo2')
    return value
  })
  const p3 = bridge.request('echo', { tag: 3 }).then((value) => {
    order.push('echo3')
    return value
  })
  const [r1, r2, r3] = await Promise.all([p1, p2, p3])
  assert.deepEqual(order, ['slow', 'echo2', 'echo3'])
  assert.equal(r1.activeAtStart, 1)
  assert.equal(r2.activeAtStart, 1)
  assert.equal(r3.activeAtStart, 1)
  assert.equal(r2.params.tag, 2)
  assert.equal(r3.params.tag, 3)
  assert.equal(calls.length, 1)
})

test('times out, rejects queued work cleanly and respawns lazily', async (t) => {
  const { bridge, calls, children } = await setup(t)
  const first = await bridge.request('echo', {})
  const hung = bridge.request('hang', {}, { timeoutMs: 150 })
  const next = bridge.request('echo', { tag: 'after-timeout' })
  await assert.rejects(
    hung,
    (err) => err instanceof BridgeError && err.code === 'timeout' && /timed out after 150 ms/.test(err.message),
  )
  const result = await next
  assert.equal(result.params.tag, 'after-timeout')
  assert.notEqual(result.pid, first.pid)
  assert.equal(calls.length, 2)
  await waitForExit(children[0], 2000)
  assert.ok(children[0].exitCode !== null || children[0].signalCode !== null)
})

test('maps a sidecar error envelope to BridgeError with redaction and keeps the child', async (t) => {
  const { bridge, calls } = await setup(t)
  await assert.rejects(
    bridge.request('echo', { envelopeError: true }),
    (err) => {
      assert.ok(err instanceof BridgeError)
      assert.equal(err.code, 'provider_error')
      assert.ok(!err.message.includes(SECRET))
      assert.ok(!err.message.includes('envelope-token-555'))
      assert.match(err.message, /\[redacted\]/)
      return true
    },
  )
  await bridge.request('echo', { ok: true })
  assert.equal(calls.length, 1)
})

test('child exit rejects the active request with a sanitized stderr tail, then respawns', async (t) => {
  const { bridge, calls } = await setup(t, {
    env: { FAKE_STDERR: 'tail-marker\u0007\u001b[31m Bearer inline-token-98765' },
  })
  await assert.rejects(
    bridge.request('crash', {}),
    (err) => {
      assert.ok(err instanceof BridgeError)
      assert.equal(err.code, 'child_exited')
      assert.match(err.message, /exit code 3/)
      assert.match(err.message, /tail-marker/)
      assert.match(err.message, /\[redacted\]/)
      assert.ok(!err.message.includes(SECRET))
      assert.ok(!err.message.includes('crash-secret-token'))
      assert.ok(!err.message.includes('inline-token-98765'))
      assert.ok(!/[\u0000-\u001f\u007f]/.test(err.message))
      assert.ok(err.message.length < 700)
      return true
    },
  )
  assert.equal(calls.length, 1)
  const again = await bridge.request('echo', { tag: 'respawned' })
  assert.equal(again.params.tag, 'respawned')
  assert.equal(calls.length, 2)
})

test('bounds repeated startup failures and sanitizes their stderr', async (t) => {
  const { bridge, calls } = await setup(t, { env: { FAKE_EXIT_ON_START: '1' } })
  const results = await Promise.allSettled(
    Array.from({ length: 5 }, (_, index) => bridge.request('echo', { index })),
  )
  assert.equal(calls.length, 3)
  const rejected = results.map((result) => {
    assert.equal(result.status, 'rejected')
    return result.reason
  })
  assert.ok(rejected.every((err) => err instanceof BridgeError))
  assert.equal(rejected[0].code, 'child_exited')
  assert.ok(rejected.slice(3).every((err) => err.code === 'child_unavailable'))
  for (const err of rejected) assert.ok(!err.message.includes(SECRET), err.message)
  assert.match(rejected[0].message, /\[redacted\]/)
  await assert.rejects(
    bridge.request('echo', {}),
    (err) => err instanceof BridgeError && err.code === 'child_unavailable',
  )
  assert.equal(calls.length, 3)
})

test('rejects corrupt stdout and oversized lines, then recovers on a fresh child', async (t) => {
  const invalid = await setup(t)
  await assert.rejects(
    invalid.bridge.request('invalid', {}),
    (err) => err instanceof BridgeError && err.code === 'invalid_response',
  )
  const ok1 = await invalid.bridge.request('echo', { tag: 'after-invalid' })
  assert.equal(ok1.params.tag, 'after-invalid')
  assert.equal(invalid.calls.length, 2)

  const oversized = await setup(t, { bridgeOptions: { maxBufferBytes: 512 } })
  await assert.rejects(
    oversized.bridge.request('oversized', { bytes: 4096 }),
    (err) => err instanceof BridgeError && err.code === 'response_too_large',
  )
  const ok2 = await oversized.bridge.request('echo', { tag: 'after-oversized' })
  assert.equal(ok2.params.tag, 'after-oversized')
  assert.equal(oversized.calls.length, 2)

  const noNewline = await setup(t, { bridgeOptions: { maxBufferBytes: 512 } })
  await assert.rejects(
    noNewline.bridge.request('oversizedNoNewline', { bytes: 4096 }),
    (err) => err instanceof BridgeError && err.code === 'response_too_large',
  )
  const ok3 = await noNewline.bridge.request('echo', { tag: 'after-unterminated' })
  assert.equal(ok3.params.tag, 'after-unterminated')
  assert.equal(noNewline.calls.length, 2)
})

test('dispose rejects active and queued requests, kills the child and refuses later calls', async (t) => {
  const { bridge, calls, children } = await setup(t)
  const first = await bridge.request('echo', {})
  assert.equal(first.method, 'echo')
  const p1 = bridge.request('hang', {})
  const p2 = bridge.request('echo', { tag: 'queued' })
  await new Promise((resolve) => setTimeout(resolve, 30))
  const done = bridge.dispose()
  await assert.rejects(p1, (err) => err instanceof BridgeError && err.code === 'disposed')
  await assert.rejects(p2, (err) => err instanceof BridgeError && err.code === 'disposed')
  await done
  await waitForExit(children[0], 2000)
  assert.ok(children[0].exitCode !== null || children[0].signalCode !== null)
  await assert.rejects(
    bridge.request('echo', {}),
    (err) => err instanceof BridgeError && err.code === 'disposed',
  )
  assert.equal(await bridge.dispose(), undefined)
  assert.equal(bridge.disposed, true)
  assert.equal(bridge.pid, null)
  assert.equal(calls.length, 1)
})

test('a synchronous spawn failure rejects with a sanitized spawn_failed error', async () => {
  const root = path.join(os.tmpdir(), 'agape-sync-spawn-fail-does-not-exist')
  const cfg = resolveConfig({ root, repoSrc: srcDir })
  const bridge = createBridge(cfg, {
    env: { ...process.env, DEEPSEEK_API_KEY: SECRET },
    spawn: () => {
      throw new Error(`spawn failed for key ${SECRET}`)
    },
  })
  await assert.rejects(
    bridge.request('echo', {}),
    (err) => {
      assert.ok(err instanceof BridgeError)
      assert.equal(err.code, 'spawn_failed')
      assert.ok(!err.message.includes(SECRET))
      assert.match(err.message, /\[redacted\]/)
      return true
    },
  )
  await bridge.dispose()
})
