"""Rules that stop the pipeline. On Databricks these would be expectations."""

import pandera.polars as pa
import polars as pl

from shiplab import store

LARGE = 100  # metres
MIN_LARGE_SEEN = 0.9
TRACKS = pa.DataFrameSchema(
    {
        "mmsi": pa.Column(pl.Int64, pa.Check.gt(0)),
        "lon": pa.Column(pl.Float64, pa.Check.in_range(19.9, 31.6)),
        "lat": pa.Column(pl.Float64, pa.Check.in_range(58.3, 61.4)),
        "sog": pa.Column(pl.Float64, pa.Check.in_range(0, 102.3)),
    },
    unique=["mmsi", "minute"],
)


class Failed(SystemExit):
    """Ends the program with exit code 1 and the reason."""


def check_tracks(day, whole_day=True):
    frame = store.read("silver/tracks", pl.col("date") == day)
    if frame is None or frame.is_empty():
        raise Failed(f"{day}: no tracks")
    try:
        TRACKS.validate(frame, lazy=True)
    except pa.errors.SchemaErrors as error:
        raise Failed(f"{day}: bad tracks\n{error.failure_cases}") from None
    hours = set(frame["time"].dt.hour().unique())
    missing = sorted(set(range(24 if whole_day else max(hours) + 1)) - hours)
    if missing:
        raise Failed(f"{day}: no ships heard in hours {missing} (UTC)")
    return f"{day}: tracks ok"


def check_match(matches, reception):
    """Large ships in areas with steady reception are visible. If many aren't, the coordinates are off."""
    steady = reception.filter(pl.col("label") == "steady")["area"].to_list()
    from rasterio.warp import transform

    lon, _ = transform("EPSG:32635", "EPSG:4326", matches["x"].to_list(), matches["y"].to_list())
    area = (pl.Series("area", lon, dtype=pl.Float64) * 2).floor() / 2
    large = matches.with_columns(area).filter(
        (pl.col("length") >= LARGE) & pl.col("area").is_in(steady) & (pl.col("minutes_from_image") <= 2)
    )
    if large.height < 10:
        return f"only {large.height} large ships with steady reception: too few to judge the image"
    seen = large["seen"].mean()
    text = f"{large['seen'].sum()} of {large.height} large ships have a dot"
    if seen < MIN_LARGE_SEEN:
        raise Failed(f"{text}, less than {MIN_LARGE_SEEN:.0%}: the image is probably misplaced")
    return text
