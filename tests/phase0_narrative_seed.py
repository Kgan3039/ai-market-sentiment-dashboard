"""Offline narrative seeds shared by API, contract and browser tests."""

from __future__ import annotations

import dataclasses
import itertools
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ai import summarization
from nlp.dedup.selection import cluster_fingerprint_for
from phase0.models import (
    ExcludedStoryRecord,
    OtherCoverageRecord,
    StoryMemberRecord,
    StoryRecord,
    ThemeRecord,
    ThemeSetRecord,
)
from phase0.repository import Phase0Repository
from phase0.summary_lifecycle import SOURCE_GENERATED, ensure_summary
from phase0.summary_runner import PRODUCTION_MAX_ATTEMPTS

DAY = "2026-07-23"
VERSION = "v1"
#: 11:00 ET on a Thursday: inside the market session.
NOW = datetime(2026, 7, 23, 15, 0, tzinfo=timezone.utc)
OUTLETS = ("Reuters", "Bloomberg", "CNBC")
UNIVERSE = ["TSLA", "NVDA", "AMD", "AAPL", "META"]
GENERATED_LABEL = "Coverage summary"
_ITEMS = itertools.count(1)
_RUNS = itertools.count(1)
ID_LINE_RE = re.compile(r"- id: (\S+)")


class Clock:
    def __init__(self) -> None:
        self.now = NOW - timedelta(minutes=30)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, minutes: int) -> None:
        self.now = self.now + timedelta(minutes=minutes)


@dataclasses.dataclass
class World:
    path: Path
    repository: Phase0Repository
    clock: Clock


class Client:
    """A fake provider with the production client's model and output cap.

    The first sentence cites every evidence story in *reverse* order, so a
    reader that re-sorted citations would be caught.
    """

    def __init__(self, *, model=summarization.DEFAULT_MODEL) -> None:
        self.model = model
        self.max_output_tokens = summarization.DEFAULT_MAX_OUTPUT_TOKENS
        self.calls = 0

    def generate(self, system_prompt, user_prompt, response_schema):
        self.calls += 1
        ids = ID_LINE_RE.findall(user_prompt)
        return response_schema.model_validate(
            {
                "label": GENERATED_LABEL,
                "sentences": [
                    {
                        "text": "Coverage leads with this story.",
                        "citation_ids": list(reversed(ids)),
                    },
                    {"text": "Outlets repeat the report.", "citation_ids": ids[:1]},
                ],
            }
        )


@dataclasses.dataclass
class Seeded:
    theme_ids: dict[str, int]
    theme_keys: dict[str, str]
    #: label -> member story ids; "other" and "excluded" too.
    story_ids: dict[str, list[int]]


def _insert_item(repository, ticker, day, outlet, published_at):
    index = next(_ITEMS)
    [result] = repository.admin.insert_raw_items(
        [
            {
                "source": f"yahoo:{outlet}",
                "ticker": ticker,
                "title": f"{outlet} headline {index}",
                "description": f"{outlet} standfirst {index}.",
                "url": f"https://{outlet.lower()}.example/{index}",
                "canonical_url": f"https://{outlet.lower()}.example/{index}",
                "published_at": published_at or f"{day}T09:00:00+00:00",
                "fetched_at": f"{day}T11:00:00+00:00",
                "raw_json": {"index": index},
            }
        ]
    )
    return result.item_id


def _story(ticker, day, item_id, title, outlet, stage, published_at):
    fingerprint = cluster_fingerprint_for(ticker, [str(item_id)])
    return StoryRecord(
        cluster_fingerprint=fingerprint,
        canonical_title=title,
        members=(
            StoryMemberRecord(
                raw_item_id=item_id,
                position=0,
                outlet=outlet,
                url=f"https://{outlet.lower()}.example/{item_id}",
                canonical_url=f"https://{outlet.lower()}.example/{item_id}",
            ),
        ),
        canonical_item_id=item_id,
        outlet=outlet,
        outlet_count=1,
        published_at=published_at,
        canonical_url=f"https://{outlet.lower()}.example/{item_id}",
        content_hash=f"h-{fingerprint[:8]}",
        stage=stage,
        member_story_keys=(fingerprint,),
        algorithm_version="m3.1",
        config_fingerprint="cfg",
        model_name="fake",
        model_revision="r1",
        embedding_dimension=4,
    )


def seed(
    world,
    ticker="TSLA",
    day=DAY,
    *,
    themes=(("Alpha", 2, 1), ("Beta", 1, 2)),
    other=0,
    excluded=0,
    stage="m3.semantic",
    with_theme_set=True,
    story_count_delta=0,
    published_at=None,
) -> Seeded:
    """One partition, through the real reconciliation paths.

    ``themes`` is ``(label, story count, salience rank)``.  Every story has
    one raw item; outlets rotate.  ``published_at`` maps a story title to a
    timestamp (``None`` for absent); otherwise stories are stamped in
    creation order.
    """

    repository = world.repository
    published_at = published_at or {}
    groups: list[tuple[str, list[str]]] = [
        (label, [f"{ticker} {day} t{n} story {i}" for i in range(count)])
        for n, (label, count, _) in enumerate(themes)
    ]
    groups.append(("other", [f"{ticker} {day} other {i}" for i in range(other)]))
    groups.append(
        ("excluded", [f"{ticker} {day} excluded {i}" for i in range(excluded)])
    )
    records = []
    sequence = 0
    for _, titles in groups:
        for title in titles:
            outlet = OUTLETS[sequence % len(OUTLETS)]
            stamp = published_at.get(title, f"{day}T10:{sequence:02d}:00+00:00")
            item = _insert_item(repository, ticker, day, outlet, stamp)
            records.append(_story(ticker, day, item, title, outlet, stage, stamp))
            sequence += 1
    with repository.stage_run(
        run_id=f"seed-{next(_RUNS)}",
        stage="stories",
        trading_day=day,
        pipeline_version=VERSION,
        ticker=ticker,
    ) as run:
        repository.reconcile_stories(
            run=run,
            ticker=ticker,
            trading_day=day,
            pipeline_version=VERSION,
            stories=records,
        )
    rows = repository.stories_for_day(day, ticker)
    by_title = {row["canonical_title"]: row["id"] for row in rows}
    story_ids = {label: [by_title[t] for t in titles] for label, titles in groups}
    if not with_theme_set:
        return Seeded({}, {}, story_ids)
    items = {
        row["id"]: [member["raw_item_id"] for member in _members(world, row["id"])]
        for row in rows
    }
    theme_records = []
    for n, (label, _, rank) in enumerate(themes):
        members = story_ids[label]
        theme_records.append(
            ThemeRecord(
                fingerprint=f"fp-{ticker}-{day}-{n}-{members[0]}",
                theme_key=f"key-{ticker}-{day}-{n}",
                label=label,
                label_source="canonical_story_title",
                story_ids=tuple(members),
                citation_item_ids=tuple(i for s in members for i in items[s]),
                status="ready",
                salience_rank=rank,
                story_count=len(members),
            )
        )
    # Positions run opposite to story ids, so ordering by position is visible.
    other_ids = story_ids["other"]
    with repository.stage_run(
        run_id=f"seed-{next(_RUNS)}",
        stage="themes",
        trading_day=day,
        pipeline_version=VERSION,
        ticker=ticker,
    ) as run:
        repository.reconcile_themes(
            run=run,
            ticker=ticker,
            trading_day=day,
            pipeline_version=VERSION,
            theme_set=ThemeSetRecord(
                method="hdbscan",
                method_reason="clustered",
                source_metadata={"story_count": len(rows) + story_count_delta},
                config_fingerprint="cfg",
                algorithm_version="m5.1",
                model_name="fake",
                model_revision="r1",
                embedding_dimension=4,
            ),
            themes=theme_records,
            other_coverage=[
                OtherCoverageRecord(
                    story_id=story_id,
                    reason="clustering_noise",
                    position=len(other_ids) - 1 - index,
                )
                for index, story_id in enumerate(other_ids)
            ],
            excluded=[
                ExcludedStoryRecord(story_id=story_id, reason="no_encodable_text")
                for story_id in story_ids["excluded"]
            ],
            terminal=True,
        )
    population = repository.read.theme_population(ticker, day, VERSION)
    return Seeded(
        {theme.label: theme.theme_id for theme in population.themes},
        {theme.label: theme.theme_key for theme in population.themes},
        story_ids,
    )


def seed_m2_only(world, ticker="NVDA", day=DAY) -> Seeded:
    """Stories at m2.exact and no theme set, as the theme stage leaves them."""

    seeded = seed(
        world,
        ticker,
        day,
        themes=(("Exact", 3, 1),),
        stage="m2.exact",
        with_theme_set=False,
    )
    with world.repository.stage_run(
        run_id=f"seed-{next(_RUNS)}",
        stage="themes",
        trading_day=day,
        pipeline_version=VERSION,
        ticker=ticker,
    ) as run:
        run.record_degradation("m5_requires_semantic_stories")
        world.repository.clear_theme_set(
            run=run,
            ticker=ticker,
            trading_day=day,
            pipeline_version=VERSION,
            terminal=True,
        )
    return seeded


def _members(world, story_id):
    with world.repository.admin.connect_writable() as connection:
        return [
            dict(row)
            for row in connection.execute(
                "SELECT * FROM story_members WHERE story_id = ? ORDER BY position",
                (story_id,),
            )
        ]


def summarize(world, theme_id, ticker="TSLA", day=DAY, client=None):
    client = client or Client()
    with world.repository.stage_run(
        run_id=f"sum-{next(_RUNS)}",
        stage="summaries",
        trading_day=day,
        pipeline_version=VERSION,
        ticker=ticker,
    ) as run:
        outcome = ensure_summary(
            world.repository,
            run=run,
            ticker=ticker,
            trading_day=day,
            pipeline_version=VERSION,
            theme_id=theme_id,
            client=client,
            max_attempts=PRODUCTION_MAX_ATTEMPTS,
        )
    assert outcome.source == SOURCE_GENERATED
    return outcome


#: A real-shaped M5 label: a canonical headline, Unicode, over 120 chars.
LONG_UNICODE_LABEL = (
    "Tesla’s Grünheide Gigafactory expansion — and Shanghai 上海 output "
    "guidance — draw renewed analyst scrutiny across Europe and Asia this week"
)
#: AAPL's runs complete here: over an hour before NOW, inside the session.
STALE_AT = datetime(2026, 7, 23, 12, 0, tzinfo=timezone.utc)


def seed_frontend_world(path: Path) -> World:
    clock = Clock()
    repository = Phase0Repository(path, clock=clock)
    repository.migrate()
    world = World(path, repository, clock)

    # AAPL first, at an old instant: its partition is stale while the
    # global freshness anchor (the newest run, below) stays fresh.
    fresh_at = clock.now
    clock.now = STALE_AT
    seed(world, "AAPL", themes=(("Services demand", 2, 1),))
    clock.now = fresh_at

    tsla = seed(
        world,
        "TSLA",
        themes=(("Alpha", 3, 1), (LONG_UNICODE_LABEL, 2, 2)),
        other=2,
        excluded=1,
    )
    summarize(world, tsla.theme_ids["Alpha"], ticker="TSLA")

    seed_m2_only(world, "NVDA")

    meta = seed(
        world,
        "META",
        themes=(("Gamma", 2, 1),),
        other=2,
        published_at={
            f"META {DAY} t0 story 0": None,
            f"META {DAY} other 0": None,
        },
    )
    summarize(world, meta.theme_ids["Gamma"], ticker="META")
    # AMD: nothing persisted.
    return world
