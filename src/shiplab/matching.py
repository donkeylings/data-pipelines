"""Gold: compare the broadcasts with the dots of one radar image."""

import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl

from shiplab import images, store

WINDOW = timedelta(minutes=12)
MINUTES = timedelta(minutes=10)
FIXED_METRES = 160  # a dot this close to one in the older reference images is a rock, a buoy or a turbine
UNKNOWN, SHIP, NOT_SHIP = "unknown", "ship", "not ship"


def ships_near(middle):
    """Every ship heard around the image's time, in the matcher's form."""
    tracks = store.read("silver/tracks", pl.col("time").is_between(middle - WINDOW, middle + WINDOW))
    if tracks is None or tracks.is_empty():
        raise SystemExit(f"no ship positions around {middle:%Y-%m-%d %H:%M}: build the tracks first")
    days = tracks["date"].unique().to_list()
    info = store.read("silver/ships", pl.col("date").is_in(days)).sort("time").unique("mmsi", keep="last")
    info = {r["mmsi"]: r for r in info.to_dicts()}
    out = []
    for (mmsi,), rows in tracks.sort("time").group_by("mmsi", maintain_order=True):
        about = info.get(mmsi, {})
        points = [
            [r["time"].timestamp() * 1000, r["lon"], r["lat"], r["sog"], r["cog"], r["status"]]
            for r in rows.to_dicts()
        ]
        out.append(
            dict(
                m=mmsi,
                n=about.get("name", ""),
                t=about.get("type", 0),
                len=about.get("length", 0),
                imo=about.get("imo", 0),
                d=about.get("destination", ""),
                p=points,
            )
        )
    return out


def references(image, folder):
    """Dots of older images, to tell what never moves, and of this winter's earlier images."""
    paths = []
    for name in store.list_files("reference/dots/"):
        paths.append(Path(folder) / Path(name).name)
        store.get_file(name, paths[-1])
    if not paths:
        raise SystemExit("no reference images: run `shiplab seed FOLDER` first")
    old = len(paths)
    others = store.read("silver/dots", pl.col("image") < image)
    for other in [] if others is None else sorted(others["image"].unique()):
        paths.append(Path(folder) / f"{other}.npz")
        images.save_npz(other, paths[-1])
    return paths, old


def nearest(points, others):
    """Distance from each point to the nearest of the others, in metres."""
    from scipy.spatial import cKDTree

    return cKDTree(others).query(points)[0]


def label(dots, ships, fixed):
    """A dot is a ship when a broadcast explains it, not a ship when it never moves, and else unknown.

    Unknown dots stay out of training: many are fishing vessels and boats that the feed leaves out.
    """
    points = dots.select("x", "y").to_numpy()
    taken = [s["dot"][:2] for s in ships if s["dot"]]
    is_ship = nearest(points, np.array(taken)) < 1 if taken else np.zeros(len(points), bool)
    is_fixed = nearest(points, fixed) < FIXED_METRES
    return dots.with_columns(
        label=pl.Series(np.where(is_ship, SHIP, np.where(is_fixed, NOT_SHIP, UNKNOWN))),
        mmsi=pl.Series(_owner(points, ships), dtype=pl.Int64),
    )


def _owner(points, ships):
    owner = [None] * len(points)
    for ship in ships:
        if ship["dot"]:
            distance = np.hypot(*(points - ship["dot"][:2]).T)
            if distance.min() < 1:
                owner[int(distance.argmin())] = ship["m"]
    return owner


def match(product, image_path, folder):
    """Writes gold/matches (one row per broadcasting ship at sea) and gold/dots (labelled, for training)."""
    image = images.key(product)
    start, end = images.span(product)
    middle = start + (end - start) / 2
    ships = ships_near(middle)
    folder = Path(folder)
    paths, old = references(image, folder)
    dots_file, ships_file, still_file = folder / "now.npz", folder / "ships.json", folder / "still.json"
    images.save_npz(image, dots_file)
    ships_file.write_text(json.dumps(ships))
    still_file.write_text(json.dumps([[p[1], p[2]] for s in ships for p in s["p"] if p[3] < 1]))
    times = f"{start.timestamp() * 1000},{end.timestamp() * 1000}"
    heading = 194 if start.hour < 12 else 346
    result = folder / "match.json"
    files = [dots_file, ships_file, still_file, ",".join(map(str, paths)), image_path]
    print(images.run("match", *files, times, heading, result).splitlines()[0])
    result = json.loads(result.read_text())
    fixed = np.concatenate([np.load(p)["D"][:, :2] for p in paths[:old]])
    dots = store.read("silver/dots", pl.col("image") == image).sort("dot")
    gold = label(dots, result["S"], fixed).with_columns(time=pl.lit(middle), passed=pl.lit(middle.date()))
    store.replace("gold/dots", gold, "image", image)
    rows = [
        dict(
            mmsi=s["m"],
            name=s["n"],
            type=s["t"],
            length=s["len"],
            x=s["x"],
            y=s["y"],
            speed=s["sog"],
            minutes_from_image=s["dt"],
            seen=s["dot"] is not None,
            offset=float(np.hypot(s["dot"][0] - s["x"], s["dot"][1] - s["y"])) if s["dot"] else None,
            contrast=s["dot"][2] if s["dot"] else None,
        )
        for s in result["S"]
    ]
    matches = pl.DataFrame(rows, infer_schema_length=None).with_columns(
        pl.col("offset", "contrast").cast(pl.Float64), time=pl.lit(middle), image=pl.lit(image)
    )
    store.replace("gold/matches", matches, "image", image)
    return matches, gold
