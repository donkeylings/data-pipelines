"""Rules that stop the pipeline. On Databricks these would be expectations."""

import pandera.polars as pa
import polars as pl

from shiplab import store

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
