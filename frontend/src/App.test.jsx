import React from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";

import App from "./App";
import { resolveApiBaseUrl } from "./api";

const dataAsOf = "2026-07-15T15:30:00Z";

const tickers = [
  { ticker: "TSLA", company_name: "Tesla", data_as_of: dataAsOf, theme_count: 1, is_stale: false },
  { ticker: "NVDA", company_name: "NVIDIA", data_as_of: dataAsOf, theme_count: 1, is_stale: false },
  { ticker: "AMD", company_name: "Advanced Micro Devices", data_as_of: dataAsOf, theme_count: 0, is_stale: false },
  { ticker: "AAPL", company_name: "Apple", data_as_of: dataAsOf, theme_count: 1, is_stale: false },
  { ticker: "META", company_name: "Meta Platforms", data_as_of: dataAsOf, theme_count: 1, is_stale: false },
];

const story = {
  id: "tsla-1",
  headline: "Tesla delivery coverage remains in focus",
  outlet: "Fixture Markets",
  url: "https://example.com/tsla-deliveries",
  published_at: "2026-07-15T13:15:00Z",
};

function makeThemePayload(overrides = {}) {
  return {
    ticker: "TSLA",
    date: "2026-07-15",
    data_as_of: dataAsOf,
    themes: [
      {
        id: "tsla-deliveries",
        label: "Delivery updates",
        rank: 1,
        sentences: [
          { text: "Coverage today focused on Tesla delivery updates.", citation_ids: ["tsla-1"] },
          { text: "Several outlets discussed the latest reported figures.", citation_ids: ["tsla-1"] },
        ],
        citations: [story],
        stories: [story],
        outlet_count: 1,
        story_count: 1,
        degraded: false,
      },
    ],
    other_coverage: { outlet_count: 0, story_count: 0, stories: [] },
    ...overrides,
  };
}

function jsonResponse(payload, ok = true, status = ok ? 200 : 500) {
  return Promise.resolve({
    ok,
    status,
    json: async () => payload,
  });
}

function mockApi({
  themePayload = makeThemePayload(),
  themePayloads = {},
  tickerItems = tickers,
  status = {},
  fail = false,
} = {}) {
  vi.stubGlobal(
    "fetch",
    vi.fn((url) => {
      if (fail) return jsonResponse({ detail: "Temporary failure" }, false);
      if (url.endsWith("/api/v1/tickers")) return jsonResponse({ data_as_of: dataAsOf, tickers: tickerItems });
      if (url.endsWith("/api/v1/meta/status")) {
        return jsonResponse({ data_as_of: dataAsOf, is_stale: false, last_runs: [], ...status });
      }
      const themeMatch = url.match(/\/api\/v1\/tickers\/([^/]+)\/themes$/);
      if (themeMatch) {
        const ticker = themeMatch[1];
        return jsonResponse(
          themePayloads[ticker] || { ...themePayload, ticker },
        );
      }
      throw new Error(`Unexpected request: ${url}`);
    }),
  );
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  vi.useRealTimers();
});

describe("Ticker Narratives states", () => {
  it("uses same-origin API requests in production and keeps the local development default", () => {
    expect(resolveApiBaseUrl({ DEV: false })).toBe("");
    expect(resolveApiBaseUrl({ DEV: true })).toBe("http://localhost:8000");
    expect(
      resolveApiBaseUrl({ DEV: false, VITE_API_BASE_URL: "https://api.example.test" }),
    ).toBe("https://api.example.test");
  });

  it("renders the approved loading state while requests are pending", () => {
    vi.stubGlobal("fetch", vi.fn(() => new Promise(() => {})));

    render(<App />);

    expect(screen.getByText("Loading current coverage…")).toBeInTheDocument();
  });

  it("renders all fixture-backed tickers and cited theme content on success", async () => {
    mockApi();

    render(<App />);

    expect(await screen.findByRole("heading", { name: "Delivery updates" })).toBeInTheDocument();
    expect(screen.getAllByRole("button")).toHaveLength(5);
    for (const label of [
      "TSLA — Tesla",
      "NVDA — NVIDIA",
      "AMD — Advanced Micro Devices",
      "AAPL — Apple",
      "META — Meta Platforms",
    ]) {
      expect(screen.getByRole("button", { name: new RegExp(label) })).toBeInTheDocument();
    }
    expect(screen.getByRole("navigation", { name: "Ticker Narratives" })).toBeInTheDocument();
    for (const citationLink of screen.getAllByTitle("Open source: Tesla delivery coverage remains in focus")) {
      expect(citationLink).toHaveAttribute("href", story.url);
      expect(citationLink).toHaveAttribute("target", "_blank");
    }
    expect(
      screen.getByText("AI-generated from cited sources. Informational only — not investment advice."),
    ).toBeInTheDocument();
  });

  it("loads the selected ticker's theme endpoint", async () => {
    const nvdaPayload = makeThemePayload({
      ticker: "NVDA",
      themes: [
        {
          ...makeThemePayload().themes[0],
          id: "nvda-infrastructure",
          label: "AI infrastructure",
        },
      ],
    });
    mockApi({ themePayloads: { NVDA: nvdaPayload } });

    render(<App />);

    const nvdaTab = await screen.findByRole("button", { name: /NVDA — NVIDIA/ });
    fireEvent.click(nvdaTab);

    expect(
      await screen.findByRole("heading", { name: "AI infrastructure" }),
    ).toBeInTheDocument();
    expect(nvdaTab).toHaveClass("active");
    expect(fetch).toHaveBeenCalledWith(
      expect.stringContaining("/api/v1/tickers/NVDA/themes"),
      expect.objectContaining({ signal: expect.any(AbortSignal) }),
    );
  });

  it("renders the approved error state when an API request fails", async () => {
    mockApi({ fail: true });

    render(<App />);

    expect(
      await screen.findByText("Coverage is temporarily unavailable. Please try again shortly."),
    ).toBeInTheDocument();
  });

  it("renders the approved empty state when a ticker has no coverage", async () => {
    mockApi({ themePayload: makeThemePayload({ themes: [] }) });

    render(<App />);

    expect(await screen.findByText("No current coverage for TSLA.")).toBeInTheDocument();
    expect(screen.getByText("Check back after the next update.")).toBeInTheDocument();
  });

  it("renders the stale banner from API freshness data", async () => {
    mockApi({
      tickerItems: tickers.map((item) =>
        item.ticker === "TSLA" ? { ...item, is_stale: true } : item,
      ),
    });

    render(<App />);

    expect(
      await screen.findByText(/Data may be delayed\. Last successful update: \d{2}:\d{2}\./),
    ).toBeInTheDocument();
  });

  it("does not borrow a stale flag from the global pipeline status", async () => {
    mockApi({ status: { is_stale: true } });
    render(<App />);
    await screen.findByRole("heading", { name: "Delivery updates" });
    expect(screen.queryByText(/Data may be delayed/)).not.toBeInTheDocument();
  });

  it("refreshes visible coverage each minute and refreshes again on return", async () => {
    vi.useFakeTimers();
    let visibility = "visible";
    vi.spyOn(document, "visibilityState", "get").mockImplementation(() => visibility);
    let stale = false;
    let unavailable = false;
    let payload = makeThemePayload();
    const fetchMock = vi.fn((url) => {
      if (unavailable) return jsonResponse({}, false, 503);
      if (url.endsWith("/tickers")) {
        return jsonResponse({ tickers: [{ ...tickers[0], data_as_of: payload.data_as_of, is_stale: stale }] });
      }
      if (url.endsWith("/meta/status")) return jsonResponse({ is_stale: stale });
      return jsonResponse(payload);
    });
    vi.stubGlobal("fetch", fetchMock);
    const { unmount } = render(<App />);
    await act(async () => {});
    expect(screen.getByRole("heading", { name: "Delivery updates" })).toBeVisible();
    expect(screen.queryByText(/Data may be delayed/)).not.toBeInTheDocument();

    stale = true;
    await act(async () => vi.advanceTimersByTimeAsync(60_000));
    expect(screen.getByText(/Data may be delayed/)).toBeVisible();
    expect(fetchMock).toHaveBeenCalledTimes(6);

    visibility = "hidden";
    await act(async () => vi.advanceTimersByTimeAsync(120_000));
    expect(fetchMock).toHaveBeenCalledTimes(6);

    visibility = "visible";
    stale = false;
    payload = makeThemePayload({ data_as_of: "2026-07-15T16:45:00Z", themes: [] });
    await act(async () => document.dispatchEvent(new Event("visibilitychange")));
    expect(screen.getByText("No current coverage for TSLA.")).toBeVisible();
    expect(screen.queryByText(/Data may be delayed/)).not.toBeInTheDocument();
    expect(fetchMock).toHaveBeenCalledTimes(9);

    unavailable = true;
    await act(async () => vi.advanceTimersByTimeAsync(60_000));
    expect(screen.getByText(/Coverage is temporarily unavailable/)).toBeVisible();
    unavailable = false;
    await act(async () => vi.advanceTimersByTimeAsync(60_000));
    expect(screen.getByText("No current coverage for TSLA.")).toBeVisible();
    expect(screen.queryByText(/Coverage is temporarily unavailable/)).not.toBeInTheDocument();

    unmount();
    await act(async () => vi.advanceTimersByTimeAsync(60_000));
    expect(fetchMock).toHaveBeenCalledTimes(15);
  });

  it("renders the degraded state without an uncited summary", async () => {
    mockApi({
      themePayload: makeThemePayload({
        themes: [
          {
            ...makeThemePayload().themes[0],
            sentences: [],
            degraded: true,
          },
        ],
      }),
    });

    render(<App />);

    expect(
      await screen.findByText("Summary unavailable — source stories are still available"),
    ).toBeInTheDocument();
    expect(screen.queryByText("Coverage today focused on Tesla delivery updates.")).not.toBeInTheDocument();
  });
});
