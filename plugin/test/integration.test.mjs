import test from 'node:test'
import assert from 'node:assert/strict'
import { mkdtemp, rm } from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

import { createBridge } from '../bridge.js'
import { registerTools, resolveConfig } from '../index.js'

const repoRoot = fileURLToPath(new URL('../..', import.meta.url))
const srcDir = path.join(repoRoot, 'src')

test('real Python sidecar: init, ping, remember, recall and status through bridge and tools', async (t) => {
  const tmpDir = await mkdtemp(path.join(os.tmpdir(), 'agape-real-sidecar-'))
  const root = path.join(tmpDir, 'vault')
  const cfg = resolveConfig({ root, repoSrc: srcDir, init: true, timeoutMs: 30000 })
  const bridge = createBridge(cfg)
  const tools = new Map()
  const ctx = {
    tools: {
      register(definition) {
        tools.set(definition.name, definition)
        return () => tools.delete(definition.name)
      },
    },
  }
  const disposeTools = registerTools(ctx, { cfg, bridge })
  t.after(async () => {
    disposeTools()
    await bridge.dispose()
    await rm(tmpDir, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
  })

  // Lazy: nothing spawned until the first request.
  assert.equal(bridge.pid, null)
  const ping = await bridge.request('ping', {})
  assert.equal(ping.ok, true)
  assert.equal(ping.name, 'agape-companion')
  assert.equal(typeof ping.version, 'string')
  assert.equal(path.resolve(String(ping.root)).toLowerCase(), path.resolve(root).toLowerCase())
  assert.equal(typeof bridge.pid, 'number')

  const remembered = await bridge.request('remember', {
    session_id: 'dsh-integration',
    role: 'user',
    content: 'My priority is to rest on Sunday.',
  })
  assert.equal(remembered.session_id, 'dsh-integration')
  assert.equal(remembered.role, 'user')
  assert.match(remembered.turn_id, /.+/)

  const recalled = await bridge.request('recall', { query: 'rest Sunday', limit: 5, token_budget: 800 })
  assert.ok(Array.isArray(recalled.hits))
  assert.ok(recalled.hits.length >= 1, JSON.stringify(recalled))
  assert.ok(recalled.hits.some((hit) => String(hit.text).includes('rest on Sunday')), JSON.stringify(recalled))

  // Same bridge/child through the registered tools.
  const status = await tools.get('agape_status').execute({})
  assert.equal(status.ok, true)
  assert.equal(status.status.ping.name, 'agape-companion')
  assert.equal(status.status.spend.configured, false)
  assert.match(tools.get('agape_status').output.render({}, status)[0].text, /not configured/)

  const stored = await tools.get('agape_remember').execute({
    role: 'assistant',
    content: 'Noted: Sunday rest is a priority.',
    session_id: 'dsh-integration',
  })
  assert.equal(stored.ok, true)
  assert.equal(stored.turn.role, 'assistant')

  const toolRecall = await tools.get('agape_recall').execute({ query: 'Sunday rest priority', limit: 3 })
  assert.equal(toolRecall.ok, true)
  assert.ok(toolRecall.hits.length >= 1, JSON.stringify(toolRecall))
  assert.ok(toolRecall.hits.some((hit) => String(hit.text).includes('Sunday rest is a priority')), JSON.stringify(toolRecall))
  assert.match(tools.get('agape_recall').output.render({}, toolRecall)[0].text, /hit\(s\)/)

  // Validation happens in JS before any sidecar request.
  const bad = await tools.get('agape_chat').execute({ text: '' })
  assert.equal(bad.ok, false)
  assert.equal(bad.code, 'invalid_params')

  assert.equal(typeof bridge.pid, 'number')
  disposeTools()
  assert.equal(tools.size, 0)
  await bridge.dispose()
  assert.equal(bridge.pid, null)
  await assert.rejects(bridge.request('ping', {}), (err) => err.code === 'disposed')
})
