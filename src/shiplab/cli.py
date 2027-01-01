"""shiplab ais DAY --source /srv/ais   broadcasts to bronze and silver, then the quality rules
shiplab passes --days 3             which radar images are new (prints one product per line)
shiplab radar PRODUCT               one image: dots, matching and the quality rule
shiplab seed FOLDER                 copy the older reference images to the store, once"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from shiplab import ais, images, matching, quality, reception, store


def main():
    parser = argparse.ArgumentParser(
        prog="shiplab", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("ais")
    one.add_argument("day", nargs="?", default=datetime.now(UTC).date().isoformat())
    one.add_argument("--source", help="the recorder's folder; leave out to rebuild from bronze")
    one.add_argument("--partial", action="store_true", help="the day isn't complete")
    two = commands.add_parser("passes")
    two.add_argument("--days", type=int, default=3)
    two.add_argument("--json", action="store_true", help="print a JSON list, for the workflow")
    three = commands.add_parser("radar")
    three.add_argument("product")
    four = commands.add_parser("seed")
    four.add_argument("folder")
    args = parser.parse_args()
    if args.command == "ais":
        if args.source:
            print("new files in bronze:", ais.ingest(args.source, args.day))
        print(json.dumps(ais.build(args.day)))
        print("reception:", reception.build(args.day))
        if not args.partial:
            print(quality.check_tracks(args.day))
    elif args.command == "passes":
        found = [p for day in images.recent(args.days) for p in images.find(day)]
        print(json.dumps(found) if args.json else "\n".join(found))
    elif args.command == "radar":
        start, _ = images.span(args.product)
        with images.scratch() as folder:
            image = images.detect(args.product, folder)
            matches, dots = matching.match(args.product, image, folder)
        print(dict(dots.group_by("label").len().iter_rows()))
        hour = start.replace(minute=0, second=0)
        heard = store.read("silver/reception", pl.col("hour") == hour)
        print(quality.check_match(matches, heard))
    elif args.command == "seed":
        files = sorted(f for f in Path(args.folder).glob("*.npz") if not f.name.startswith("20"))
        print("copied", sum(store.put_file(f, f"reference/dots/{f.name}") for f in files), "of", len(files))
