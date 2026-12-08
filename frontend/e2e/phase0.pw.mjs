import { expect, expectNoHorizontalOverflow, test } from './diagnostics.mjs'
import { unavailableURL } from '../playwright.config.mjs'

const tickers = ['TSLA', 'NVDA', 'AMD', 'AAPL', 'META']
const themes = (ticker) => `/api/v1/tickers/${ticker}/themes`
const tickerButton = (page, ticker) => page.getByRole('button', { name: new RegExp(`^${ticker} —`) })
const loading = (page) => page.getByText('Loading current coverage…', { exact: true })
const stale = (page) => page.getByText(/^Data may be delayed\./)

async function choose(page, ticker) {
  const [response] = await Promise.all([
    page.waitForResponse((r) => new URL(r.url()).pathname === themes(ticker)),
    tickerButton(page, ticker).click(),
  ])
  expect(response.status()).toBe(200)
  expect((await response.json()).ticker).toBe(ticker)
  await expect(tickerButton(page, ticker)).toHaveClass(/\bactive\b/)
  await expect(loading(page)).toHaveCount(0)
}

async function openOfflineSource(page, qa, link, url) {
  expect(new URL(url).hostname).toMatch(/\.example$/)
  await expect(link).toHaveAttribute('href', url)
  await expect(link).toHaveAttribute('target', '_blank')
  qa.allowOfflineSource(url)
  const [popup] = await Promise.all([page.waitForEvent('popup'), link.click()])
  await expect(popup).toHaveURL(url)
  await expect(popup).toHaveTitle('Offline source')
  await popup.close()
}

test.beforeAll(async ({ request }) => {
  // Docs and the QA gate/static routes are not part of the documented API.
  const schema = await request.get('/openapi.json')
  expect(schema.status()).toBe(200)
  expect(Object.keys((await schema.json()).paths).sort()).toEqual([
    '/api/v1/meta/status',
    '/api/v1/tickers',
    '/api/v1/tickers/{ticker}/themes',
    '/test',
  ])

  // Playwright's server probe checks liveness; this HTTP assertion proves
  // that the real API is using the seeded SQLite DB and current A3 artifact.
  const response = await request.get(themes('TSLA'))
  expect(response.status()).toBe(200)
  expect(await response.json()).toMatchObject({
    ticker: 'TSLA',
    date: '2026-07-23',
    themes: [
      {
        id: 'key-TSLA-2026-07-23-0',
        label: 'Coverage summary',
        degraded: false,
        sentences: [
          { text: 'Coverage leads with this story.' },
          { text: 'Outlets repeat the report.' },
        ],
      },
      { id: 'key-TSLA-2026-07-23-1', degraded: true },
    ],
  })
})

test('loads the built page, renders SQLite themes and opens the cited sources', async ({ page, qa }) => {
  const gate = qa.gate(themes('TSLA'))
  await page.goto('/')
  await gate.arrived()
  await expect(loading(page)).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Ticker Narratives', exact: true })).toBeVisible()
  await expectNoHorizontalOverflow(page)

  const result = page.waitForResponse((r) => new URL(r.url()).pathname === themes('TSLA'))
  await gate.release()
  const response = await result
  const { themes: [current, degraded] } = await response.json()
  const tabs = page.getByRole('navigation', { name: 'Ticker Narratives' }).getByRole('button')
  await expect(tabs).toHaveCount(5)
  await expect(tabs).toHaveText(tickers.map((ticker) => new RegExp(`^${ticker} —`)))
  await expect(page.getByText('Data as of 14:30', { exact: true })).toBeVisible()
  await expect(page.getByText('AI-generated from cited sources. Informational only — not investment advice.')).toBeVisible()
  const cards = page.getByRole('article')
  await expect(cards).toHaveCount(2)
  await expect(cards.first().getByRole('heading')).toHaveText('Coverage summary')
  await expect(cards.first().getByText('01', { exact: true })).toBeVisible()
  await expect(cards.first().getByText('3 stories · 3 outlets')).toBeVisible()
  await expect(cards.first().getByText('Coverage leads with this story.')).toBeVisible()
  await expect(cards.first().getByText('Outlets repeat the report.')).toBeVisible()

  const sentence = cards.first().locator('.summary-copy p').first()
  const numberedLinks = sentence.getByRole('link')
  const citedURLs = current.sentences[0].citation_ids.map(
    (id) => current.citations.find((citation) => citation.id === id).url,
  )
  await expect(numberedLinks).toHaveCount(3)
  for (const [i, url] of citedURLs.entries()) {
    await expect(numberedLinks.nth(i)).toHaveText(String(i + 1))
    await expect(numberedLinks.nth(i)).toHaveAttribute('href', url)
  }
  await openOfflineSource(page, qa, numberedLinks.first(), citedURLs[0])
  await cards.first().getByText('Stories (3)', { exact: true }).click()
  const story = current.stories[0]
  await openOfflineSource(page, qa, cards.first().getByRole('link', { name: story.headline }), story.url)

  await expect(cards.last().getByRole('heading')).toHaveText(degraded.label)
  await expect(cards.last().getByText('Summary unavailable — source stories are still available')).toBeVisible()
  await expect(cards.last().locator('.summary-copy')).toHaveCount(0)
  await cards.last().getByText('Stories (2)', { exact: true }).click()
  await expect(cards.last().getByRole('link', { name: degraded.stories[0].headline })).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Other coverage' })).toBeVisible()
  await expectNoHorizontalOverflow(page)
})

test('navigates all tickers and distinguishes Other-only, empty, stale and fresh', async ({ page }) => {
  await page.goto('/')
  await expect(page.getByRole('heading', { name: 'Coverage summary' })).toBeVisible()
  await expect(stale(page)).toHaveCount(0)
  await choose(page, 'NVDA')
  await expect(page.getByRole('heading', { name: 'Other coverage' })).toBeVisible()
  await page.getByText('Stories (3)', { exact: true }).click()
  await expect(page.getByRole('link', { name: 'NVDA 2026-07-23 t0 story 0' })).toBeVisible()
  await expect(page.getByText(/No current coverage/)).toHaveCount(0)
  await expectNoHorizontalOverflow(page)

  await choose(page, 'AMD')
  await expect(page.getByText('No current coverage for AMD.')).toBeVisible()
  await expect(page.getByRole('article')).toHaveCount(0)
  await expectNoHorizontalOverflow(page)

  await choose(page, 'AAPL')
  await expect(page.getByRole('heading', { name: 'Services demand' })).toBeVisible()
  await expect(stale(page)).toContainText('12:00')
  await expectNoHorizontalOverflow(page)

  await choose(page, 'META')
  await expect(page.getByRole('heading', { name: 'Coverage summary' })).toBeVisible()
  await expect(stale(page)).toHaveCount(0)
  await page.getByRole('article').getByText('Stories (2)', { exact: true }).click()
  await expect(page.getByRole('link', { name: 'META 2026-07-23 t0 story 0' })).toBeVisible()
  await expectNoHorizontalOverflow(page)

  await choose(page, 'TSLA')
  await expect(page.getByRole('article')).toHaveCount(2)
  await expect(stale(page)).toHaveCount(0)
})

test('cancels a pending ticker request and never replaces newer content', async ({ page, qa }) => {
  await page.goto('/')
  await expect(page.getByRole('article')).toHaveCount(2)
  const gate = qa.gate(themes('AAPL'), { cancelled: true })
  await tickerButton(page, 'AAPL').click()
  await gate.arrived()
  await expect(loading(page)).toBeVisible()
  await expect(page.getByRole('article')).toHaveCount(0)

  const cancelled = page.waitForEvent('requestfailed', {
    predicate: (req) => new URL(req.url()).pathname === themes('AAPL'),
  })
  await choose(page, 'AMD')
  expect((await cancelled).failure()?.errorText).toBe('net::ERR_ABORTED')
  await gate.release()
  await expect(page.getByText('No current coverage for AMD.')).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Services demand' })).toHaveCount(0)
  await expect(tickerButton(page, 'AMD')).toHaveClass(/\bactive\b/)
  await expectNoHorizontalOverflow(page)
})

test('a ticker-only SQLite 503 hides prior coverage and allows a different ticker to recover', async ({ page, qa }) => {
  const meta = ['/api/v1/tickers', '/api/v1/meta/status'].map(
    (path) => page.waitForResponse((r) => new URL(r.url()).pathname === path),
  )
  await page.goto('/')
  for (const response of await Promise.all(meta)) expect(response.status()).toBe(200)
  const cards = page.getByRole('article')
  await expect(cards).toHaveCount(2)
  await expect(page.getByRole('heading', { name: 'Other coverage' })).toBeVisible()

  qa.failTickerThemes('AAPL')
  const gate = qa.gate(themes('AAPL'))
  const failed = page.waitForResponse((r) => new URL(r.url()).pathname === themes('AAPL'))
  await tickerButton(page, 'AAPL').click()
  await gate.arrived()
  await expect(tickerButton(page, 'AAPL')).toHaveClass(/\bactive\b/)
  await expect(loading(page)).toBeVisible()
  await expect(cards).toHaveCount(0)
  await expect(page.getByRole('heading', { name: 'Other coverage' })).toHaveCount(0)
  await gate.release()
  const response = await failed
  expect(response.status()).toBe(503)
  expect(await response.json()).toEqual({ detail: 'Coverage is temporarily unavailable.' })

  const error = page.getByText('Coverage is temporarily unavailable. Please try again shortly.')
  await expect(error).toBeVisible()
  await expect(loading(page)).toHaveCount(0)
  await expect(cards).toHaveCount(0)
  await expect(page.getByRole('heading', { name: 'Other coverage' })).toHaveCount(0)
  await expect(page.getByText(/No current coverage/)).toHaveCount(0)
  await expect(tickerButton(page, 'META')).toBeVisible()
  await expectNoHorizontalOverflow(page)

  await choose(page, 'META')
  await expect(error).toHaveCount(0)
  await expect(cards).toHaveCount(1)
  await cards.first().getByText('Stories (2)', { exact: true }).click()
  await expect(cards.first().getByRole('link', { name: 'META 2026-07-23 t0 story 0' })).toBeVisible()
  await expectNoHorizontalOverflow(page)
})

test('a pending stale ticker must not show the previous ticker timestamp (#69)', async ({ page, qa }, testInfo) => {
  await page.goto('/')
  await expect(page.getByRole('article')).toHaveCount(2)
  const stamp = page.locator('.data-stamp')
  await expect(stamp).toHaveText('Data as of 14:30')
  const gate = qa.gate(themes('AAPL'))
  await tickerButton(page, 'AAPL').click()
  await gate.arrived()
  await expect(tickerButton(page, 'AAPL')).toHaveClass(/\bactive\b/)
  await expect(loading(page)).toBeVisible()
  await expect(page.getByRole('article')).toHaveCount(0)
  // Capture both visible freshness surfaces atomically while AAPL is held.
  const previousTimes = (await page.locator('.data-stamp:visible, .stale-banner:visible').allTextContents())
    .map((text) => text.trim())
    .filter((text) => text.includes('14:30'))
  await gate.release()
  await expect(page.getByRole('heading', { name: 'Services demand' })).toBeVisible()
  await expect(stamp).toHaveText('Data as of 12:00')
  await expect(stale(page)).toContainText('12:00')
  await expectNoHorizontalOverflow(page)

  // Strict, assertion-scoped xfail: do not exempt setup, SQLite, recovery,
  // layout, or diagnostic failures. Remove this guard when #69 is fixed.
  try {
    expect(previousTimes, 'AAPL must not display the previous TSLA timestamp').toEqual([])
  } catch (error) {
    if (
      previousTimes.length !== 2 ||
      previousTimes[0] !== 'Data as of 14:30' ||
      previousTimes[1] !== 'Data may be delayed. Last successful update: 14:30.'
    ) throw error
    testInfo.annotations.push({
      type: 'expected failure',
      description: '#69: TSLA timestamp leaks into both AAPL freshness surfaces while loading',
    })
    console.log('Expected failure (#69): pending AAPL displayed TSLA’s timestamp.')
    return
  }
  throw new Error('Unexpected pass for #69: remove the xfail and keep the timestamp assertion.')
})

test('renders the unavailable state for a real SQLite 503, with no fixture fallback', async ({ page, qa }) => {
  const paths = ['/api/v1/tickers', '/api/v1/meta/status', themes('TSLA')]
  for (const path of paths) qa.expectUnavailable(path)
  const responses = paths.map((path) => page.waitForResponse((r) => r.url() === unavailableURL + path))
  await page.goto(unavailableURL)
  for (const response of await Promise.all(responses)) {
    expect(response.status()).toBe(503)
    expect(await response.json()).toEqual({ detail: 'Coverage is temporarily unavailable.' })
  }
  await expect(page.getByText('Coverage is temporarily unavailable. Please try again shortly.')).toBeVisible()
  await expect(loading(page)).toHaveCount(0)
  await expect(page.getByText(/No current coverage/)).toHaveCount(0)
  await expect(page.getByRole('article')).toHaveCount(0)
  await expectNoHorizontalOverflow(page)
})
