# data-pipelines

Turns the home lab's ship broadcasts and radar images into tables that say which ships are where they claim to be.

## Ship tracks

```sh
uv run shiplab ais 2026-12-31 --source /srv/ais
```

| Step | Table | What it holds |
| --- | --- | --- |
| bronze | `bronze/ais/date=…/` | The recorder's hourly files, unchanged |
| silver | `tracks` | One position per ship and minute |
| silver | `ships` | Name, type and length, as broadcast |
| silver | `track_issues` | Ships that leapt impossibly far, and how often |
| silver | `reception` | For each half degree and hour: is reception steady, patchy or none? |

Running a day again replaces that day, so nothing is ever counted twice. The command fails when a rule in
`quality.py` is broken, for example when an hour has no ships at all.

## Radar images

```sh
uv run shiplab seed FOLDER          # once: older images that show what never moves
uv run shiplab passes --days 3      # new Sentinel-1 images of the gulf, sharp (IW) and wide (EW)
uv run shiplab radar PRODUCT        # find the dots in one image and match them with the ships
```

| Step | Table | What it holds |
| --- | --- | --- |
| bronze | `passes` | Every image of the gulf: time, satellite, share of the gulf it shows |
| silver | `dots` | Every bright dot in an image. The image itself is deleted |
| gold | `matches` | Every broadcasting ship at sea during the pass, and whether radar saw it |
| gold | `dots` | The dots with a label: ship, not ship (it never moves) or unknown |

Build the day's ship tracks first: `passes` leaves out images with no ships to compare, and lists an image again until
its matching is done. One image takes about 80 seconds on four PC cores and **6.5 GB of memory**.
`core/` holds the detector and matcher from the ship map, with one change: it downloads with Python instead of curl.

## The container image

GitHub builds it for the Pi (arm64). A pull request only tests the build. A merge to `main` publishes it as
`ghcr.io/donkeylings/data-pipelines`, tagged with the commit. Arguments are the same as for `shiplab` above.

It starts from [Red Hat's hardened Python image](https://developers.redhat.com/articles/2026/04/28/exploring-distroless-containers-project-hummingbird),
which has no shell and no package manager. To look around inside, use the `-builder` version of the same image.

## Where the tables live

`SHIPLAB_STORE` is either a local folder, or `s3://` for the lab's storage. With `s3://`, also set
`AWS_ENDPOINT_URL`, `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`.

## Ground rules

Code only. Recordings, leads and ship names stay on the home machines. The tests use made-up ships.

Ship positions: Fintraffic / digitraffic.fi, CC BY 4.0.
Radar images: contains modified Copernicus Sentinel data.

Coastline: `src/shiplab/core/land100.json` is made from
[@geo-maps/earth-lands-100m](https://www.npmjs.com/package/@geo-maps/earth-lands-100m) 0.6.0.
© [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), available under the
[Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/). This covers that file only, not the code.
