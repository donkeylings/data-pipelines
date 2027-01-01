"""Where broadcasts are heard. In an area with poor reception a missing broadcast means nothing."""

import polars as pl

from shiplab import store

AREAS = [20 + i / 2 for i in range(22)]  # half degrees of longitude, 20 to 31


def label(tracks):
    """Per half degree and hour: how many ships were heard, and how steadily.

    The feed changes within a day, so the label is per hour. Ships under way send every few seconds and
    ships at anchor every 3 minutes, so steady means most ships are heard again within 5 minutes.
    """
    frame = tracks.sort("mmsi", "time").with_columns(
        hour=pl.col("time").dt.truncate("1h"),
        area=(pl.col("lon") * 2).floor() / 2,
        # a ship that isn't heard again is silent from its last message to the end of the data
        gap=(
            pl.col("time").shift(-1).over("mmsi").fill_null(pl.col("time").max()) - pl.col("time")
        ).dt.total_seconds()
        / 60,
    )
    heard = frame.group_by("hour", "area").agg(
        ships=pl.col("mmsi").n_unique(), steady_share=(pl.col("gap") <= 5).mean()
    )
    grid = heard.select("hour").unique().join(pl.DataFrame({"area": AREAS}), how="cross")
    return (
        grid.join(heard, on=["hour", "area"], how="left")
        .with_columns(pl.col("ships").fill_null(0), pl.col("steady_share").fill_null(0.0))
        .with_columns(
            label=pl.when(pl.col("ships") == 0)
            .then(pl.lit("none"))
            .when((pl.col("ships") >= 3) & (pl.col("steady_share") >= 0.9))
            .then(pl.lit("steady"))
            .otherwise(pl.lit("patchy"))
        )
        .sort("hour", "area")
    )


def build(day):
    tracks = store.read("silver/tracks", pl.col("date") == day)
    if tracks is None or tracks.is_empty():
        raise SystemExit(f"no tracks for {day}: run `shiplab ais` first")
    table = label(tracks)
    store.replace("silver/reception", table.with_columns(date=pl.lit(day)), "date", day)
    return dict(table.group_by("label").len().iter_rows())
