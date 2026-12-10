import React, { useEffect, useState } from "react";
import "./App.css";
import { API_BASE } from "./api";

const REFRESH_INTERVAL_MS = 60_000;

function formatTickerLabel(ticker) {
  return ticker.company_name ? `${ticker.ticker} — ${ticker.company_name}` : ticker.ticker;
}

function formatTime(value) {
  if (!value) return "--:--";
  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime())) return "--:--";
  return new Intl.DateTimeFormat("en-US", {
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  }).format(parsed);
}

async function requestJson(path, signal) {
  const response = await fetch(`${API_BASE}${path}`, { signal, cache: "no-store" });
  if (!response.ok) throw new Error(`Request failed with status ${response.status}`);
  return response.json();
}

function CitationLinks({ sentence, citations }) {
  const citationById = new Map(citations.map((citation) => [citation.id, citation]));

  return (
    <sup className="citation-links" aria-label="Cited sources">
      {sentence.citation_ids.map((citationId, index) => {
        const citation = citationById.get(citationId);
        if (!citation) return null;
        return (
          <a
            key={citationId}
            href={citation.url}
            target="_blank"
            rel="noreferrer"
            title={`Open source: ${citation.headline}`}
          >
            {index + 1}
          </a>
        );
      })}
    </sup>
  );
}

function StoryList({ stories }) {
  if (!stories.length) return null;

  return (
    <details className="story-list">
      <summary>Stories ({stories.length})</summary>
      <ul>
        {stories.map((story) => (
          <li key={story.id}>
            <a href={story.url} target="_blank" rel="noreferrer">
              {story.headline}
            </a>
            <span>{story.outlet}</span>
          </li>
        ))}
      </ul>
    </details>
  );
}

function ThemeCard({ theme }) {
  return (
    <article className="theme-card">
      <div className="theme-card-heading">
        <span className="theme-rank">{String(theme.rank).padStart(2, "0")}</span>
        <div>
          <p className="eyebrow">Theme</p>
          <h3>{theme.label}</h3>
        </div>
        <span className="coverage-count">
          {theme.story_count} {theme.story_count === 1 ? "story" : "stories"} · {theme.outlet_count}{" "}
          {theme.outlet_count === 1 ? "outlet" : "outlets"}
        </span>
      </div>

      {theme.degraded ? (
        <p className="degraded-copy">Summary unavailable — source stories are still available</p>
      ) : (
        <div className="summary-copy">
          {theme.sentences.map((sentence, index) => (
            <p key={`${theme.id}-${index}`}>
              {sentence.text}
              <CitationLinks sentence={sentence} citations={theme.citations} />
            </p>
          ))}
        </div>
      )}

      <div className="source-block">
        <p className="source-heading">Cited sources</p>
        <div className="citation-list">
          {theme.citations.map((citation) => (
            <a
              key={citation.id}
              className="citation-chip"
              href={citation.url}
              target="_blank"
              rel="noreferrer"
            >
              <span>{citation.outlet}</span>
              Open source
            </a>
          ))}
        </div>
      </div>

      <StoryList stories={theme.stories} />
    </article>
  );
}

export default function App() {
  const [tickers, setTickers] = useState([]);
  const [activeTicker, setActiveTicker] = useState("TSLA");
  const [themesPayload, setThemesPayload] = useState(null);
  const [pageMetaError, setPageMetaError] = useState(false);
  const [themeErrorTicker, setThemeErrorTicker] = useState(null);
  const [refresh, setRefresh] = useState(0);

  useEffect(() => {
    function refreshIfVisible() {
      if (document.visibilityState === "visible") setRefresh((value) => value + 1);
    }

    document.title = "Ticker Narratives";
    const timer = window.setInterval(refreshIfVisible, REFRESH_INTERVAL_MS);
    document.addEventListener("visibilitychange", refreshIfVisible);
    return () => {
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", refreshIfVisible);
    };
  }, []);

  useEffect(() => {
    const controller = new AbortController();

    async function loadPageMeta() {
      try {
        // Status remains an availability check; freshness on this page is per ticker.
        const [tickerPayload] = await Promise.all([
          requestJson("/api/v1/tickers", controller.signal),
          requestJson("/api/v1/meta/status", controller.signal),
        ]);
        if (controller.signal.aborted) return;
        setTickers(tickerPayload.tickers);
        setPageMetaError(false);
        setActiveTicker((currentTicker) =>
          tickerPayload.tickers.some((ticker) => ticker.ticker === currentTicker)
            ? currentTicker
            : tickerPayload.tickers[0]?.ticker || "TSLA"
        );
      } catch (requestError) {
        if (!controller.signal.aborted && requestError.name !== "AbortError") {
          setPageMetaError(true);
        }
      }
    }

    loadPageMeta();
    return () => controller.abort();
  }, [refresh]);

  useEffect(() => {
    const controller = new AbortController();

    async function loadThemes() {
      try {
        const payload = await requestJson(`/api/v1/tickers/${activeTicker}/themes`, controller.signal);
        if (!controller.signal.aborted) {
          if (payload.ticker !== activeTicker) throw new Error("Ticker response did not match request");
          setThemesPayload(payload);
          setThemeErrorTicker(null);
        }
      } catch (requestError) {
        if (!controller.signal.aborted && requestError.name !== "AbortError") {
          setThemesPayload(null);
          setThemeErrorTicker(activeTicker);
        }
      }
    }

    loadThemes();
    return () => controller.abort();
  }, [activeTicker, refresh]);

  const activeTickerData = tickers.find((ticker) => ticker.ticker === activeTicker);
  const currentThemes = themesPayload?.ticker === activeTicker ? themesPayload : null;
  const dataAsOf = currentThemes?.data_as_of || activeTickerData?.data_as_of;
  const staleAsOf = activeTickerData?.is_stale ? activeTickerData.data_as_of : null;
  const activeLabel = formatTickerLabel(activeTickerData || { ticker: activeTicker });
  const hasThemeError = themeErrorTicker === activeTicker;
  const hasError = pageMetaError || hasThemeError;
  const isLoading = !hasError && !currentThemes;

  return (
    <main className="narratives-app">
      <div className="topographic-wash" aria-hidden="true" />
      <header className="masthead">
        <div>
          <h1>Ticker Narratives</h1>
        </div>
        <p className="data-stamp">Data as of {formatTime(dataAsOf)}</p>
      </header>

      {staleAsOf ? (
        <p className="stale-banner">Data may be delayed. Last successful update: {formatTime(staleAsOf)}.</p>
      ) : null}

      <nav className="ticker-tabs" aria-label="Ticker Narratives">
        {tickers.map((ticker) => (
          <button
            key={ticker.ticker}
            className={ticker.ticker === activeTicker ? "ticker-tab active" : "ticker-tab"}
            type="button"
            onClick={() => setActiveTicker(ticker.ticker)}
          >
            {formatTickerLabel(ticker)}
            {typeof ticker.theme_count === "number" ? <span>{ticker.theme_count}</span> : null}
          </button>
        ))}
      </nav>

      <section className="narratives-heading" aria-labelledby="coverage-heading">
        <p>Key narratives around today’s move</p>
        <h2 id="coverage-heading">Themes dominating current coverage</h2>
        <span>{activeLabel}</span>
      </section>

      {isLoading ? <section className="state-card">Loading current coverage…</section> : null}
      {hasError ? <section className="state-card error">Coverage is temporarily unavailable. Please try again shortly.</section> : null}

      {!hasError && currentThemes?.themes.length === 0 && !currentThemes.other_coverage?.story_count ? (
        <section className="state-card">
          <p>No current coverage for {activeTicker}.</p>
          <p>Check back after the next update.</p>
        </section>
      ) : null}

      {!hasError && currentThemes?.themes.length ? (
        <section className="theme-grid">
          {currentThemes.themes.map((theme) => (
            <ThemeCard key={theme.id} theme={theme} />
          ))}
        </section>
      ) : null}

      {!hasError && currentThemes?.other_coverage?.story_count ? (
        <section className="other-coverage">
          <div>
            <p className="eyebrow">Other coverage</p>
            <h2>Other coverage</h2>
          </div>
          <StoryList stories={currentThemes.other_coverage.stories} />
        </section>
      ) : null}

      <footer>AI-generated from cited sources. Informational only — not investment advice.</footer>
    </main>
  );
}
