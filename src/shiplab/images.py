"""Radar images: which ones show the gulf, and the dots in them that could be ships."""

import json
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from datetime import date as Date
from pathlib import Path

import cv2
import numpy as np
import polars as pl

from shiplab import store

BUCKET = "https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/"
CORE = Path(__file__).parent / "core"
# the sea from the Archipelago Sea to St. Petersburg, roughly
GULF = [(22.3, 59.2), (22.3, 59.9), (25, 60.25), (27, 60.55), (28.7, 60.75), (30.2, 60.1)]
GULF += [(30.2, 59.8), (28.2, 59.45), (25.5, 59.45), (23.5, 59.1)]
WINDOW = timedelta(minutes=12)  # broadcasts this close to an image are compared with it
MIN_SHARE = 5.0  # percent of the gulf an image has to show
# Both kinds of image that the satellites take of the gulf, and the band files to search: the main one first,
# then the one used where radio interference spoils it. Wide images have 40 m pixels instead of 10 m.
MODES = {"IW/DV": ("iw-vh", "iw-vv"), "EW/DH": ("ew-hv", "ew-hh")}
DOT_COLUMNS = ["x", "y", "contrast", "pixels", "length", "brightness", "shore", "other_band"]


def fetch(path, attempts=3):
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(BUCKET + path, timeout=60) as reply:
                return reply.read().decode()
        except OSError:
            if attempt == attempts - 1:
                raise


def _mask(corners):
    image = np.zeros((400, 1000), "u1")
    points = [((np.clip(x, 0, 60) - 21.5) * 100, (np.clip(y, 50, 70) - 58.5) * 150) for x, y in corners]
    return cv2.fillPoly(image, [np.array(points).round().astype("i4")], 1) > 0


def share(product):
    """Percent of the gulf that the image shows."""
    corners = json.loads(fetch(f"{product}/productInfo.json"))["footprint"]["coordinates"]
    while isinstance(corners[0][0], list):
        corners = corners[0]
    gulf = _mask(GULF)
    return round(100 * float((_mask([c[:2] for c in corners]) & gulf).sum() / gulf.sum()), 1)


def span(product):
    parts = product.rsplit("/", 1)[1].split("_")
    return tuple(datetime.strptime(p, "%Y%m%dT%H%M%S").replace(tzinfo=UTC) for p in parts[4:6])


def listing(day):
    """Every image of the usable kinds that was taken on the day, anywhere on earth."""
    found = []
    for mode in MODES:
        prefix, token = f"GRD/{day.year}/{day.month}/{day.day}/{mode}/", ""
        while True:
            more = f"&continuation-token={urllib.parse.quote(token, safe='')}" if token else ""
            page = fetch(f"?list-type=2&delimiter=/&prefix={prefix}{more}")
            found += re.findall(r"<Prefix>(GRD/[^<]+/S1[^<]+)/</Prefix>", page)
            match = re.search(r"<NextContinuationToken>([^<]+)", page)
            if not match:
                break
            token = match[1]
    return found


def bands(product):
    return MODES["/".join(product.split("/")[4:6])]


def overhead(product):
    """The satellites only cross the gulf early in the morning and late in the afternoon."""
    time = span(product)[0].strftime("%H%M")
    return "0400" <= time <= "0530" or "1510" <= time <= "1640"


def find(day):
    """Update the list of images for one day. Returns the ones that still have to be processed."""
    known = store.read("bronze/passes", pl.col("date") == day)
    known = {} if known is None else {r["product"]: r for r in known.to_dicts()}
    fresh = [p for p in listing(Date.fromisoformat(day)) if overhead(p) and p not in known]
    with ThreadPoolExecutor(8) as pool:
        for product, percent in zip(fresh, pool.map(share, fresh), strict=True):
            if percent > 0:
                start, end = span(product)
                satellite = product.rsplit("/", 1)[1][:3]
                known[product] = dict(
                    product=product, start=start, end=end, satellite=satellite, share=percent
                )
    if known:
        frame = pl.DataFrame([{k: v for k, v in r.items() if k != "date"} for r in known.values()])
        store.replace("bronze/passes", frame.with_columns(date=pl.lit(day)), "date", day)
    return sorted(p for p, r in known.items() if r["share"] >= MIN_SHARE and ships_heard(p) and not done(p))


def key(product):
    """Short name of an image: the moment it was taken, such as 20261231T155600."""
    return span(product)[0].strftime("%Y%m%dT%H%M%S")


def done(product):
    """Matching is the last step, so an image that failed halfway is tried again."""
    matches = store.read("gold/matches", pl.col("image") == key(product))
    return matches is not None and not matches.is_empty()


def ships_heard(product):
    """Without broadcasts from that time there is nothing to compare the image with."""
    start, end = span(product)
    tracks = store.read("silver/tracks", pl.col("time").is_between(start - WINDOW, end + WINDOW))
    return tracks is not None and not tracks.is_empty()


def address(product, band):
    return f"{BUCKET}{product}/measurement/{band}.tiff"


def download(product, folder):
    band = bands(product)[0]
    return save(address(product, band), Path(folder) / f"{band}.tiff")


def save(url, path):
    for _ in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as reply, open(path, "wb") as file:
                shutil.copyfileobj(reply, file, 1 << 20)
                if file.tell() == int(reply.headers["Content-Length"]):
                    return path
        except OSError as error:
            print("download failed:", error, flush=True)
    raise RuntimeError(f"couldn't download {url}")


def run(script, *args):
    """The detector and the matcher were written and tuned for the ship map, and run as they are."""
    result = subprocess.run(
        [sys.executable, CORE / f"{script}.py", *map(str, args)], capture_output=True, text=True
    )
    if result.returncode:
        raise RuntimeError(f"{script} failed: {result.stderr.strip()[-2000:]}")
    return result.stdout


def detect(product, folder):
    """Find the dots and save them. Returns the image's path, for the matching step."""
    image = download(product, folder)
    out = Path(folder) / "dots.npz"
    second = address(product, bands(product)[1])
    print(run("radar", image, CORE / "land100.json", out, second).strip(), flush=True)
    with np.load(out) as data:
        dots, interference = data["D"], float(data["bad"])
    if not len(dots):
        raise RuntimeError("no dots at all: the image is probably empty or broken")
    frame = pl.DataFrame({name: dots[:, i].astype("f8") for i, name in enumerate(DOT_COLUMNS)})
    frame = frame.with_row_index("dot").with_columns(
        pl.col("dot").cast(pl.Int64), product=pl.lit(product), interference=pl.lit(interference)
    )
    store.replace("silver/dots", frame.with_columns(image=pl.lit(key(product))), "image", key(product))
    return image


def save_npz(image, path):
    """The saved dots of one image, in the form the matcher reads."""
    dots = store.read("silver/dots", pl.col("image") == image).sort("dot")
    bad = dots["interference"][0]
    np.savez(path, D=dots.select(DOT_COLUMNS).to_numpy(), bad=bad)


def recent(days, today=None):
    today = today or datetime.now(UTC).date()
    return [(today - timedelta(i)).isoformat() for i in reversed(range(days))]


def scratch():
    return tempfile.TemporaryDirectory(prefix="shiplab-")
