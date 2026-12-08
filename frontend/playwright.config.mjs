import { defineConfig } from '@playwright/test'
import { env } from 'node:process'
import { fileURLToPath } from 'node:url'

const frontend = fileURLToPath(new URL('.', import.meta.url))
const defaultPython = fileURLToPath(new URL('../.venv/bin/python', import.meta.url))
const quote = (value) => "'" + value.replaceAll("'", "'\\''") + "'"
const python = quote(env.PHASE0_E2E_PYTHON || defaultPython)
const serverEnv = ['PATH', 'TMPDIR', 'LANG', 'LC_ALL']
  .filter((name) => env[name] !== undefined)
  .map((name) => `${name}=${quote(env[name])}`)
  .join(' ')

function port(name, fallback) {
  const value = Number(env[name] ?? fallback)
  if (!Number.isInteger(value) || value < 1024 || value > 65535) {
    throw new Error(`${name} must be an integer port between 1024 and 65535`)
  }
  return value
}

const mainPort = port('PHASE0_E2E_PORT', 8318)
const unavailablePort = port('PHASE0_E2E_UNAVAILABLE_PORT', 8319)
if (mainPort === unavailablePort) throw new Error('Browser QA ports must be distinct')

export const baseURL = `http://127.0.0.1:${mainPort}`
export const unavailableURL = `http://127.0.0.1:${unavailablePort}`

function server(port, url, mode, extra = '') {
  return {
    cwd: frontend,
    command: `exec /usr/bin/env -i ${serverEnv} ${python} -I -B ../tests/serve_phase0_browser_qa.py --port ${port} --log .browser-qa/${mode}.log ${extra}`,
    url,
    reuseExistingServer: false,
    timeout: 60_000,
    gracefulShutdown: { signal: 'SIGTERM', timeout: 5_000 },
  }
}

const browserEnv = Object.fromEntries(
  ['PATH', 'HOME', 'TMPDIR', 'LANG', 'LC_ALL', 'SYSTEMROOT', 'DISPLAY']
    .filter((name) => env[name] !== undefined)
    .map((name) => [name, env[name]]),
)

export default defineConfig({
  testDir: './e2e',
  testMatch: '**/*.pw.mjs',
  workers: 1,
  retries: 0,
  forbidOnly: Boolean(env.CI),
  reporter: 'list',
  use: {
    browserName: 'chromium',
    baseURL,
    timezoneId: 'UTC',
    serviceWorkers: 'block',
    launchOptions: { env: browserEnv },
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
  },
  projects: [
    { name: 'desktop', use: { viewport: { width: 1440, height: 900 } } },
    {
      name: 'mobile-375',
      use: { viewport: { width: 375, height: 812 }, isMobile: true, hasTouch: true },
    },
  ],
  webServer: [
    server(mainPort, `${baseURL}/api/v1/tickers/TSLA/themes`, 'populated'),
    server(unavailablePort, unavailableURL, 'unavailable', '--unavailable'),
  ],
})
