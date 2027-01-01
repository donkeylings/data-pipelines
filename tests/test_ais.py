import gzip
import json

import polars as pl
import pytest

from shiplab import ais, quality, reception, store

DAY = "2026-12-31"
MIDNIGHT = 1798675200  # the day's start, UTC


def location(mmsi, second, lon, lat, sog=10.0):
    msg = dict(time=MIDNIGHT + second, lon=lon, lat=lat, sog=sog, cog=90.0, navStat=0)
    return json.dumps(dict(received=0, topic=f"vessels-v2/{mmsi}/location", msg=msg))


def metadata(mmsi, name):
    msg = dict(timestamp=MIDNIGHT * 1000, name=name, type=70, refA=100, refB=50, imo=1, destination="X")
    return json.dumps(dict(received=0, topic=f"vessels-v2/{mmsi}/metadata", msg=msg))


def write(folder, lines, name="00-0000"):
    path = folder / DAY / f"{name}.jsonl.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as file:
        file.write("".join(line + "\n" for line in lines))
    return path


def sailing(mmsi, minutes=120, lon=24.0):
    """A made-up ship that reports every 30 seconds at about 10 knots."""
    return [location(mmsi, i * 30, lon + i * 0.0028 / 2, 59.9) for i in range(minutes * 2)]


def test_one_row_per_ship_and_minute(tmp_path):
    write(tmp_path, [metadata(1, " TEST "), *sailing(1), *sailing(2, lon=25)])
    ais.ingest(tmp_path, DAY)
    summary = ais.build(DAY)
    assert (summary["rows"], summary["ships"], summary["ships_with_issues"]) == (240, 2, 0)
    ship = store.read("silver/ships").row(0, named=True)
    assert (ship["name"], ship["length"]) == ("TEST", 150)


def test_running_again_changes_nothing(tmp_path):
    write(tmp_path, sailing(1))
    assert ais.ingest(tmp_path, DAY) == 1
    first = ais.build(DAY)
    assert ais.ingest(tmp_path, DAY) == 0
    assert ais.build(DAY) == first
    assert store.read("silver/tracks").height == 120


def test_a_file_that_grew_is_copied_again(tmp_path):
    write(tmp_path, sailing(1, 10))
    ais.ingest(tmp_path, DAY)
    write(tmp_path, sailing(1, 20))
    assert ais.ingest(tmp_path, DAY) == 1
    assert ais.build(DAY)["rows"] == 20


def test_cut_off_file_and_broken_lines(tmp_path):
    path = write(tmp_path, ["not json", '{"topic": "x"}', *sailing(1)])
    path.write_bytes(path.read_bytes()[:-60])
    positions, _, broken = ais.parse([path])
    assert broken == 2
    assert 0 < positions.height < 240


def test_a_single_corrupt_position_is_removed(tmp_path):
    lines = sailing(1)
    lines[100] = location(1, 3000, 30.0, 61.0)
    positions, _, _ = ais.parse([write(tmp_path, lines)])
    tracks, issues = ais.clean(positions)
    assert tracks["lon"].max() < 25
    assert tracks.height == 120
    assert issues["kind"].to_list() == ["single leaps"]


def test_two_ships_with_one_id_are_left_out_but_counted(tmp_path):
    other = [location(1, i * 30 + 15, 29.0, 60.2, 0) for i in range(240)]
    positions, _, _ = ais.parse([write(tmp_path, [*sailing(1), *other, *sailing(2)])])
    tracks, issues = ais.clean(positions)
    assert tracks["mmsi"].unique().to_list() == [2]
    assert issues["kind"].to_list() == ["shared id or false position"]


def test_reception_labels(tmp_path):
    steady = [line for m in range(1, 5) for line in sailing(m, 50)]
    # in the east, four ships heard every 20 minutes
    patchy = [location(m, i * 1200, 29.1, 60.2, 0) for m in range(11, 15) for i in range(3)]
    write(tmp_path, steady + patchy)
    ais.ingest(tmp_path, DAY)
    ais.build(DAY)
    reception.build(DAY)
    labels = dict(store.read("silver/reception").select("area", "label").iter_rows())
    assert (labels[24.0], labels[29.0], labels[22.0]) == ("steady", "patchy", "none")


def test_missing_hours_fail(tmp_path):
    write(tmp_path, sailing(1))
    ais.ingest(tmp_path, DAY)
    ais.build(DAY)
    assert quality.check_tracks(DAY, whole_day=False)
    with pytest.raises(SystemExit, match="no ships heard in hours"):
        quality.check_tracks(DAY)


def test_position_outside_the_gulf_fails(tmp_path):
    write(tmp_path, [location(1, 60, 5.0, 59.9)])
    ais.ingest(tmp_path, DAY)
    ais.build(DAY)
    with pytest.raises(SystemExit, match="bad tracks"):
        quality.check_tracks(DAY, whole_day=False)


def test_other_days_survive_a_rebuild(tmp_path):
    write(tmp_path, sailing(1))
    ais.ingest(tmp_path, DAY)
    ais.build(DAY)
    old = store.read("silver/tracks").with_columns(date=pl.lit("2026-12-30"))
    store.replace("silver/tracks", old, "date", "2026-12-30")
    ais.build(DAY)
    assert store.read("silver/tracks")["date"].value_counts().sort("date")["count"].to_list() == [120, 120]
