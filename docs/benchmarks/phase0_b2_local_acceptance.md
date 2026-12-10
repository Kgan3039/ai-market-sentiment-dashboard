# Phase 0 Ticker Page: Local Browser Acceptance

Issue #69. This is local browser evidence against the real FastAPI routes
and SQLite reader using seeded data. It does not replace private-host
acceptance or claim that synthetic stories are live market coverage.

## Refresh behavior

- The built page re-fetches ticker metadata, status, and the selected
  ticker's themes every 60 seconds while visible, and immediately on
  returning to a hidden tab. Reads bypass the browser cache.
- The page uses the selected ticker's API freshness flag and timestamp
  together. The API owns the weekday and U.S. Eastern market-hours rule:
  age must exceed 60 minutes during the session to show the stale banner.
- During a ticker switch, the stamp may show the selected ticker's
  metadata while themes load, but never the previous ticker's timestamp
  or coverage. Successful same-ticker content stays visible during a
  refresh; failures show the existing unavailable state. The next
  successful refresh recovers without a page reload.

## Local verification

The B2 frontend changes were combined with #125 at `b1b342a` in a
temporary checkout. The known #69 expected failure was replaced in that
checkout with a normal assertion for both freshness surfaces. Run
`npm run test:e2e` from `frontend/` using the harness's documented Python
environment.

- All 12 Chromium scenarios passed on desktop and at 375px: five tickers,
  citation popups, Other Coverage, loading, success, empty, stale, degraded,
  unavailable, ticker-only recovery, and request cancellation. Publisher URLs
  were simulated offline; no claim is made about live publisher availability.
- Two additional local Chromium checks advanced the seeded API clock past
  60 minutes in-session, then to market close. The next minute refresh
  showed and then cleared the stale banner at both viewports. Frontend
  regression tests also cover returning to the tab and recovery after a 503.

## Page load

Five independent navigations per viewport using fresh browser contexts,
headless Chromium 159.0.8154.6 (Playwright 1.65.2), one worker. The production
Vite build and isolated Phase 0 Uvicorn API were served on loopback with no
network or CPU throttling, after the server was ready. The seed contained
17 raw items, 17 stories, four themes, and two summary artifacts. Fonts and
citations used the harness's offline behavior. Device: Apple arm64,
10 logical CPUs, macOS 26.7.4.

Measured `performance.now()` from the new document's navigation time origin
after asserting that all five tabs, the initial TSLA summary, and Other
Coverage were visible. This includes browser assertion overhead but excludes
browser launch, server startup, and build time.

| Viewport | Samples (ms) | Median | Max |
|---|---|---:|---:|
| Desktop (1440 x 900) | 156.3, 148.5, 128.2, 141.7, 125.6 | 141.7 ms | 156.3 ms |
| Mobile (375 x 812) | 125.1, 137.5, 131.5, 127.8, 125.9 | 127.8 ms | 137.5 ms |

All samples met the 2-second target for this local condition. To reproduce,
add a Playwright test to the #125 harness using its `diagnostics.mjs` fixture:

```js
await page.goto('/', { waitUntil: 'domcontentloaded' })
await expect(page.getByRole('navigation', { name: 'Ticker Narratives' })
  .getByRole('button')).toHaveCount(5)
await expect(page.getByRole('heading', { name: 'Coverage summary' })).toBeVisible()
await expect(page.getByRole('heading', { name: 'Other coverage' })).toBeVisible()
const elapsed = await page.evaluate(() => performance.now())
expect(elapsed).toBeLessThan(2000)
```

Run that test with Playwright's `--repeat-each=5` for the two configured
projects. The remaining steps are to make the #69 assertion permanent once
#125 lands, link this evidence in #69, and repeat browser and timing checks
against #76's deployed SQLite API with real coverage and documented network
conditions.
