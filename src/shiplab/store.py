"""Where the tables and files live: an S3 bucket set, or a local folder for tests.

SHIPLAB_STORE is either a folder or "s3://". In the second case every layer is its own bucket
(bronze, silver, gold, reference) and the usual AWS_* variables say how to reach it.
"""

import os
import shutil
from pathlib import Path

import boto3
import polars as pl
from botocore.exceptions import ClientError
from deltalake import DeltaTable, write_deltalake

ROOT = os.environ.get("SHIPLAB_STORE", "data")
S3 = ROOT == "s3://"


def options():
    if not S3:
        return None
    url = os.environ["AWS_ENDPOINT_URL"]
    return {
        "AWS_ENDPOINT_URL": url,
        "AWS_ACCESS_KEY_ID": os.environ["AWS_ACCESS_KEY_ID"],
        "AWS_SECRET_ACCESS_KEY": os.environ["AWS_SECRET_ACCESS_KEY"],
        "AWS_REGION": os.environ.get("AWS_REGION", "us-east-1"),
        "AWS_ALLOW_HTTP": str(url.startswith("http://")).lower(),
        "aws_conditional_put": "etag",
    }


def uri(table):
    return f"s3://{table}" if S3 else str(Path(ROOT).resolve() / table)


def read(table, where=None):
    """The table as a data frame, or None when it doesn't exist yet. `where` is a polars expression."""
    if not DeltaTable.is_deltatable(uri(table), options()):
        return None
    frame = pl.scan_delta(uri(table), storage_options=options())
    return (frame if where is None else frame.filter(where)).collect()


def replace(table, frame, key, value):
    """Put `frame` in place of every row whose `key` is `value`, so a repeated run never duplicates."""
    kwargs = {"storage_options": options()}
    if DeltaTable.is_deltatable(uri(table), options()):
        kwargs["predicate"] = f"{key} = '{value}'"
    write_deltalake(
        uri(table), frame.to_arrow(), mode="overwrite", partition_by=[key], schema_mode="merge", **kwargs
    )


def _client():
    return boto3.client("s3", endpoint_url=os.environ["AWS_ENDPOINT_URL"])


def put_file(path, name):
    """Copy a file to the store unless it's already there with the same size. True when it was copied."""
    path = Path(path)
    if S3:
        bucket, key = name.split("/", 1)
        client = _client()
        try:
            if client.head_object(Bucket=bucket, Key=key)["ContentLength"] == path.stat().st_size:
                return False
        except ClientError as error:
            if error.response["Error"]["Code"] not in ("404", "NoSuchKey"):
                raise
        client.upload_file(str(path), bucket, key)
        return True
    target = Path(ROOT) / name
    if target.exists() and target.stat().st_size == path.stat().st_size:
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, target)
    return True


def list_files(prefix):
    if S3:
        bucket, key = prefix.split("/", 1)
        pages = _client().get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=key)
        return sorted(f"{bucket}/{item['Key']}" for page in pages for item in page.get("Contents", []))
    root = Path(ROOT)
    return sorted(str(p.relative_to(root)) for p in (root / prefix).rglob("*") if p.is_file())


def get_file(name, path):
    if S3:
        bucket, key = name.split("/", 1)
        _client().download_file(bucket, key, str(path))
    else:
        shutil.copyfile(Path(ROOT) / name, path)
