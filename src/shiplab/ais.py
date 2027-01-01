"""Ship broadcasts: the recorder's hourly files, then one clean position per ship and minute."""

import gzip
import json
import tempfile
import zlib
from datetime import date as Date
from pathlib import Path

import polars as pl

from shiplab import store

MAX_KNOTS = 60  # faster than any ship in the gulf, so a higher speed between two positions is an error
SHARED_ID = 0.2  # an ID that leaps in this share of its messages is used by more than one ship
TRACK_SCHEMA = {
    "mmsi": pl.Int64,
    "time": pl.Datetime("ms", "UTC"),
    "lon": pl.Float64,
    "lat": pl.Float64,
    "sog": pl.Float64,
    "cog": pl.Float64,
    "status": pl.Int64,
}
SHIP_SCHEMA = {
    "mmsi": pl.Int64,
    "time": pl.Datetime("ms", "UTC"),
    "name": pl.String,
    "imo": pl.Int64,
    "type": pl.Int64,
    "length": pl.Int64,
    "destination": pl.String,
}


def ingest(source, day):
    """Copy the recorder's files for one day to bronze, unchanged. Returns how many were new or had grown."""
    files = sorted((Path(source) / day).glob("*.jsonl.gz"))
    return sum(store.put_file(f, f"bronze/ais/date={day}/{f.name}") for f in files)


def lines(path):
    """Every complete line. A file cut off by a crash, or still being written, ends early without an error."""
    with gzip.open(path, "rt", encoding="utf-8") as file:
        try:
            for line in file:
                if line.endswith("\n"):
                    yield line
        except (EOFError, zlib.error):
            return


def parse(paths):
    """(positions, ship details, number of broken lines)"""
    positions, ships, broken = [], {}, 0
    for path in paths:
        for line in lines(path):
            try:
                row = json.loads(line)
                _, mmsi, kind = row["topic"].split("/")
                msg = row["msg"]
                if kind == "location":
                    positions.append(
                        (
                            int(mmsi),
                            int(msg["time"]) * 1000,
                            float(msg["lon"]),
                            float(msg["lat"]),
                            float(msg.get("sog") or 0),
                            float(msg.get("cog") or 0),
                            int(msg.get("navStat", 15)),
                        )
                    )
                elif kind == "metadata":
                    ships[int(mmsi)] = (
                        int(mmsi),
                        int(msg["timestamp"]),
                        (msg.get("name") or "").strip(),
                        int(msg.get("imo") or 0),
                        int(msg.get("type") or 0),
                        int(msg.get("refA") or 0) + int(msg.get("refB") or 0),
                        (msg.get("destination") or "").strip(),
                    )
            except (ValueError, KeyError, TypeError):
                broken += 1
    return (
        pl.DataFrame(positions, schema=TRACK_SCHEMA, orient="row"),
        pl.DataFrame(list(ships.values()), schema=SHIP_SCHEMA, orient="row"),
        broken,
    )


def _leaps(frame):
    """Adds `back` and `ahead`: would it take an impossible speed from the position before, or to the next?"""

    def too_fast(step):
        north = (pl.col("lat") - pl.col("lat").shift(step).over("mmsi")) * 60
        east = (pl.col("lon") - pl.col("lon").shift(step).over("mmsi")) * 60 * pl.col("lat").radians().cos()
        miles = (north**2 + east**2).sqrt()
        hours = (
            pl.col("time") - pl.col("time").shift(step).over("mmsi")
        ).dt.total_milliseconds().abs() / 3.6e6
        return ((miles > 0.5) & (miles / pl.max_horizontal(hours, 1 / 360) > MAX_KNOTS)).fill_null(False)

    return frame.with_columns(back=too_fast(1), ahead=too_fast(-1))


def clean(positions):
    """(one row per ship and minute, what was removed per ship)"""
    frame = positions.unique(["mmsi", "time"], keep="last").sort("mmsi", "time")
    frame = _leaps(frame)
    per_ship = frame.group_by("mmsi").agg(
        messages=pl.len(), leaps=pl.col("back").sum(), share=pl.col("back").mean()
    )
    shared = per_ship.filter((pl.col("share") > SHARED_ID) & (pl.col("messages") >= 10))
    frame = frame.join(shared, on="mmsi", how="anti")
    edge = pl.col("time") == pl.col("time").first().over("mmsi")
    last = pl.col("time") == pl.col("time").last().over("mmsi")
    for _ in range(3):  # a few corrupt messages in a row need more than one look
        bad = (pl.col("back") & pl.col("ahead")) | (edge & pl.col("ahead")) | (last & pl.col("back"))
        frame = _leaps(frame.filter(~bad).select(list(TRACK_SCHEMA)))
    tracks = (
        frame.select(list(TRACK_SCHEMA))
        .with_columns(minute=pl.col("time").dt.truncate("1m"))
        .unique(["mmsi", "minute"], keep="last", maintain_order=True)
        .sort("mmsi", "minute")
    )
    issues = per_ship.filter(pl.col("leaps") > 0).with_columns(
        kind=pl.when(pl.col("mmsi").is_in(shared["mmsi"].implode()))
        .then(pl.lit("shared id or false position"))
        .otherwise(pl.lit("single leaps"))
    )
    return tracks, issues.drop("share")


def build(day):
    """Silver tables for one day, from bronze."""
    Date.fromisoformat(day)
    with tempfile.TemporaryDirectory() as folder:
        paths = []
        for name in store.list_files(f"bronze/ais/date={day}/"):
            paths.append(Path(folder) / Path(name).name)
            store.get_file(name, paths[-1])
        positions, ships, broken = parse(paths)
    if positions.is_empty():
        raise SystemExit(f"no ship positions for {day}")
    # a message can carry a time from the day before or, with a wrong clock, from any other day
    kept = positions.filter(pl.col("time").dt.date().cast(pl.String) == day)
    tracks, issues = clean(kept)
    for table, frame in (("tracks", tracks), ("ships", ships), ("track_issues", issues)):
        store.replace(f"silver/{table}", frame.with_columns(date=pl.lit(day)), "date", day)
    return {
        "messages": positions.height,
        "other_days": positions.height - kept.height,
        "broken_lines": broken,
        "rows": tracks.height,
        "ships": tracks["mmsi"].n_unique(),
        "ships_with_issues": issues.height,
    }
