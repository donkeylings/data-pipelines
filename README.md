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

## Where the tables live

`SHIPLAB_STORE` is either a local folder, or `s3://` for the lab's storage. With `s3://`, also set
`AWS_ENDPOINT_URL`, `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`.

## Ground rules

Code only. Recordings, leads and ship names stay on the home machines. The tests use made-up ships.

Ship positions: Fintraffic / digitraffic.fi, CC BY 4.0.
