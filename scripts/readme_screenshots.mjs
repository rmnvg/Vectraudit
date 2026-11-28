// Capture the README's screenshots from the running application.
//
//   node scripts/readme_screenshots.mjs OUT_DIR
//
// Starts the RAG demo (`vectraudit demo`, built once and cached) and a workbench on the
// example pipelines, drives each view in Chromium like a user would, and writes PNGs into
// OUT_DIR. Nothing is mocked: the numbers on screen are the application's own.
import { spawn, spawnSync } from 'node:child_process'
import { mkdir, mkdtemp } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { chromium } from '../frontend/node_modules/@playwright/test/index.mjs'

const root = resolve(import.meta.dirname, '..')
const out = resolve(process.argv[2] ?? join(root, 'docs/screenshots'))
const cli = join(root, '.venv/bin/vectraudit')
const servers = []
let stopping = false

function serve(args, port, ready) {
  const server = spawn(cli, [...args, '--port', String(port)], { cwd: root, stdio: ['ignore', 'ignore', 'pipe'] })
  let errors = ''
  server.stderr.on('data', chunk => { errors += chunk })
  server.on('exit', (code, signal) => {
    if (!stopping) console.error(`${args[0]} server exited (${code ?? signal}):\n${errors.slice(-2000)}`)
  })
  servers.push(server)
  return (async () => {
    for (let i = 0; i < 900; i++) {
      if (server.exitCode !== null) throw new Error(errors)
      try { if ((await fetch(`http://127.0.0.1:${port}${ready}`)).ok) return `http://127.0.0.1:${port}` } catch {}
      await new Promise(r => setTimeout(r, 200))
    }
    throw new Error(`server on ${port} did not start`)
  })()
}

async function shot(page, name, options = {}) {
  await page.waitForTimeout(600) // let charts finish their transitions
  await page.screenshot({ path: join(out, `${name}.png`), ...options })
  console.log(`wrote ${name}.png`)
}

await mkdir(out, { recursive: true })
let browser
try {
  browser = await chromium.launch({ headless: true, args: ['--enable-gpu', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] })
  // A fresh page per view: hash-only navigation keeps state from the previous view.
  async function open(url) {
    const page = await browser.newPage({ viewport: { width: 1400, height: 900 } })
    page.on('pageerror', e => console.error('page error:', String(e)))
    // The server computes ground truth and projections in the background, so pages can be
    // slow to load while it does.
    await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 180000 })
    await page.waitForLoadState('networkidle', { timeout: 180000 }).catch(() => {})
    return page
  }

  // --- FAISS debugger on the RAG demo (IVF-PQ over 10,000 passage chunks) ---------------
  const demo = await serve(['demo', '--no-browser'], 8791, '/api/info')

  let page = await open(`${demo}/#/query?row=7&nprobe=4&k=10`)
  await page.getByText('Misses by reason').waitFor({ timeout: 60000 })
  await shot(page, 'query-explorer')

  page = await open(`${demo}/#/overview`)
  await shot(page, 'overview')

  page = await open(`${demo}/#/tuner`)
  const run = page.getByRole('button', { name: 'Run sweep', exact: true })
  await run.click()
  await page.getByRole('button', { name: 'Sweeping…' }).waitFor({ timeout: 30000 }).catch(() => {})
  await run.waitFor({ timeout: 300000 })
  await page.waitForFunction(() => !document.body.innerText.includes('Sweeping…'), null, { timeout: 300000 })
  await page.waitForLoadState('networkidle')
  await shot(page, 'tuner', { fullPage: true })

  page = await open(`${demo}/#/quantization`)
  await page.waitForFunction(() => /error|distortion/i.test(document.body.innerText), null, { timeout: 120000 })
  await page.waitForTimeout(2000)
  await shot(page, 'quantization')

  // --- Retrieval workbench, with a recorded run of the example pipelines ----------------
  const workspace = await mkdtemp(join(tmpdir(), 'vectraudit-readme-'))
  const ran = spawnSync(cli, ['workbench', 'run', 'examples/workbench/manifest.json', '--out', workspace], { cwd: root, encoding: 'utf8' })
  if (ran.status !== 0) throw new Error(ran.stderr)
  const workbench = await serve(['workbench', 'serve', workspace], 8793, '/api/workbench')
  page = await open(workbench)
  await page.getByRole('button', { name: 'Use starter example' }).waitFor()
  await shot(page, 'workbench-home')
} finally {
  stopping = true
  await browser?.close()
  for (const server of servers) server.kill()
}
