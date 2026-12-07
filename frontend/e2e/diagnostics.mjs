import { test as base, expect } from '@playwright/test'
import { randomUUID } from 'node:crypto'
import { baseURL, unavailableURL } from '../playwright.config.mjs'

export { expect }

export const test = base.extend({
  qa: [async ({ context, page, request }, use, testInfo) => {
    const log = []
    const failures = []
    const held = new Map()
    const expected503 = new Set()
    const tickerFaults = new Set()
    const expectedAbort = new Set()
    const sources = new Set()
    let intentional503s = 0

    context.on('response', (response) => {
      const status = response.status()
      const url = response.url()
      log.push(`HTTP ${status} ${url}`)
      if (status === 503 && expected503.has(url)) intentional503s++
      else if (status >= 400) failures.push(`HTTP ${status} ${url}`)
    })
    context.on('requestfailed', (req) => {
      const reason = req.failure()?.errorText
      log.push(`request failed: ${reason} ${req.url()}`)
      if (!(reason === 'net::ERR_ABORTED' && expectedAbort.has(req.url()))) {
        failures.push(`request failed: ${reason} ${req.url()}`)
      }
    })
    function observe(tab) {
      tab.on('pageerror', (error) => {
        log.push(`page error: ${error.stack || error.message}`)
        failures.push(`page error: ${error.message}`)
      })
    }
    observe(page)
    context.on('page', observe)
    const consoleErrors = []
    context.on('console', (msg) => {
      log.push(`console ${msg.type()}: ${msg.text()} ${msg.location().url}`)
      if (msg.type() === 'error') consoleErrors.push(msg)
    })

    await context.route('**/*', async (route) => {
      const req = route.request()
      const url = new URL(req.url())
      log.push(`request: ${req.method()} ${req.url()}`)
      if (url.origin === baseURL || url.origin === unavailableURL) {
        const key = held.get(req.url())
        const missingDb = tickerFaults.has(req.url())
        if (key || missingDb) {
          const headers = req.headers()
          if (key) headers['x-browser-qa-gate'] = key
          if (missingDb) headers['x-browser-qa-missing-db'] = '1'
          return route.continue({ headers })
        }
        return route.continue()
      }
      if (url.origin === 'https://fonts.googleapis.com' && url.pathname === '/css2' &&
          req.resourceType() === 'stylesheet') {
        return route.fulfill({ contentType: 'text/css', body: '/* offline QA */' })
      }
      if (sources.has(req.url()) && req.isNavigationRequest() && url.hostname.endsWith('.example')) {
        return route.fulfill({ contentType: 'text/html', body: '<title>Offline source</title>' })
      }
      failures.push(`unexpected external request: ${req.url()}`)
      return route.abort('blockedbyclient')
    })

    const openGates = new Set()
    const release = async (key) => {
      const result = await request.post(`${baseURL}/__browser_gate/${key}/release`)
      expect(result.ok()).toBe(true)
      openGates.delete(key)
    }
    try {
      await use({
        gate(path, { cancelled = false } = {}) {
          const url = new URL(path, baseURL).href
          const key = randomUUID()
          held.set(url, key)
          if (cancelled) expectedAbort.add(url)
          openGates.add(key)
          return {
            async arrived() {
              const result = await request.get(`${baseURL}/__browser_gate/${key}/arrived`)
              expect(result.ok()).toBe(true)
            },
            async release() {
              await release(key)
              held.delete(url)
            },
          }
        },
        expectUnavailable(path) { expected503.add(new URL(path, unavailableURL).href) },
        failTickerThemes(ticker) {
          const url = new URL(`/api/v1/tickers/${ticker}/themes`, baseURL).href
          tickerFaults.add(url)
          expected503.add(url)
        },
        allowOfflineSource(url) { sources.add(url) },
      })
    } finally {
      try {
        for (const key of openGates) await release(key)
        for (const msg of consoleErrors) {
          if (intentional503s > 0 &&
              /^Failed to load resource: the server responded with a status of 503\b/.test(msg.text()) &&
              expected503.has(msg.location().url)) {
            intentional503s--
          } else failures.push(`console error: ${msg.text()} ${msg.location().url}`)
        }
        expect(failures, log.join('\n')).toEqual([])
      } finally {
        // Keep the captured events available even when the actual assertion
        // failed before ordinary test teardown. CI uploads only on failure.
        await testInfo.attach('browser-console-network', {
          body: log.join('\n'),
          contentType: 'text/plain',
        })
      }
    }
  }, { auto: true }],
})

export async function expectNoHorizontalOverflow(page) {
  await expect.poll(() => page.evaluate(() => ({
    scroll: Math.max(document.body.scrollWidth, document.documentElement.scrollWidth),
    viewport: document.documentElement.clientWidth,
  }))).toEqual({ scroll: page.viewportSize().width, viewport: page.viewportSize().width })
}
