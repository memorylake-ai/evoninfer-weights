#!/usr/bin/env python3
"""Download verified model parts to two GGUF files. Requires Python 3.9+ on macOS or Linux."""

import argparse
import concurrent.futures
import fcntl
import hashlib
import http.client
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

BASE = "https://github.com/memorylake-ai/evoninfer-weights/releases/download/iq1-research-v1/"
BLOCK = 2 << 20
MANIFEST_SHA256 = "6adbe90a3208ce0d877a0605be554495d8a6157ec1248d51441eca982874e946"


def matches(fd, start, asset):
    """Hash exactly one range without changing the shared file position."""
    h = hashlib.sha256()
    left = asset["bytes"]
    while left:
        chunk = os.pread(fd, min(BLOCK, left), start)
        if not chunk:
            return False
        h.update(chunk)
        start += len(chunk)
        left -= len(chunk)
    return h.hexdigest() == asset["sha256"]


def fetch(fd, start, asset, opener=urllib.request.urlopen):
    """Retry a failed part only. Other verified ranges remain resumable."""
    name = asset["file"]
    for attempt in range(4):
        try:
            with opener(BASE + name, timeout=90) as response:
                if response.status != 200 or not response.url.startswith("https://"):
                    raise OSError("Unexpected download response")
                left = asset["bytes"]
                position = start
                h = hashlib.sha256()
                while left:
                    chunk = response.read(min(BLOCK, left))
                    if not chunk:
                        raise OSError("Incomplete part")
                    h.update(chunk)
                    if os.pwrite(fd, chunk, position) != len(chunk):
                        raise OSError("Short disk write")
                    position += len(chunk)
                    left -= len(chunk)
                if response.read(1) or h.hexdigest() != asset["sha256"]:
                    raise OSError("Incorrect size or SHA-256")
                print("Verified", name, flush=True)
                return
        except (OSError, http.client.HTTPException) as error:
            if attempt == 3:
                raise OSError(f"{name} failed after four attempts: {error}") from error
            time.sleep(2**attempt)


def install(directory, shard, jobs, transfer=fetch):
    """Make a shard visible only after verifying the full file."""
    dest = directory / shard["file"]
    if dest.is_symlink():
        raise ValueError("Refusing a symbolic link")
    if dest.exists():
        with dest.open("rb") as existing:
            if dest.stat().st_size != shard["bytes"] or not matches(
                existing.fileno(), 0, shard
            ):
                raise ValueError(f"Unexpected file at {dest}. Choose a fresh folder.")
        print("Already verified", dest)
        return
    temp = dest.with_suffix(dest.suffix + ".partial")
    fd = os.open(temp, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        info = os.fstat(fd)
        if info.st_nlink != 1 or info.st_size > shard["bytes"]:
            raise ValueError("Unexpected partial file")
        start = 0
        pending = []
        for part in shard.get("parts", [shard]):
            if start + part["bytes"] > info.st_size or not matches(fd, start, part):
                pending.append((start, part))
            start += part["bytes"]
        if start != shard["bytes"]:
            raise ValueError("Unexpected part lengths")
        with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
            futures = [pool.submit(transfer, fd, offset, p) for offset, p in pending]
            try:
                for future in concurrent.futures.as_completed(futures):
                    future.result()
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
        os.fsync(fd)
        if os.fstat(fd).st_size != shard["bytes"] or not matches(fd, 0, shard):
            raise ValueError(f"Full file verification failed for {dest.name}")
        os.link(temp, dest)
        temp.unlink()
        print("Ready", dest, flush=True)
    finally:
        os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path("weights"))
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=4)
    parser.add_argument(
        "--delta", action="store_true", help="Only fetch the optional 1.61 GB delta"
    )
    args = parser.parse_args()
    raw = Path(__file__).with_name("manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("The manifest does not match this downloader")
    manifest = json.loads(raw)
    args.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    for file in [manifest["delta"]] if args.delta else manifest["outputs"]:
        install(args.directory, file, args.jobs)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(str(error))
