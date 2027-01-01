"""shiplab ais DAY --source /srv/ais   broadcasts to bronze and silver, then the quality rules"""

import argparse
import json
from datetime import UTC, datetime

from shiplab import ais, quality, reception


def main():
    parser = argparse.ArgumentParser(
        prog="shiplab", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("ais")
    one.add_argument("day", nargs="?", default=datetime.now(UTC).date().isoformat())
    one.add_argument("--source", help="the recorder's folder; leave out to rebuild from bronze")
    one.add_argument("--partial", action="store_true", help="the day isn't complete")
    args = parser.parse_args()
    if args.command == "ais":
        if args.source:
            print("new files in bronze:", ais.ingest(args.source, args.day))
        print(json.dumps(ais.build(args.day)))
        print("reception:", reception.build(args.day))
        if not args.partial:
            print(quality.check_tracks(args.day))
