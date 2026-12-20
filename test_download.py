"""Exercise verified assembly, interrupted writes and safe resume without a network."""

import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import download
from tools import frozen_pack


class Reply(io.BytesIO):
    status = 200
    url = "https://example.org/asset"


def asset(name, data):
    return {
        "file": name,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


class TestDownload(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.parts = {"first": b"ab", "second": b"cd", "last": b"efg"}
        self.shard = asset("small.gguf", b"abcdefg")
        self.shard["parts"] = [asset(k, v) for k, v in self.parts.items()]
        self.dest = self.folder / "small.gguf"

    def fetch(self, fd, offset, part):
        download.fetch(
            fd, offset, part, lambda url, timeout: Reply(self.parts[part["file"]])
        )

    def test_resume_verified_ranges(self):
        temp = self.folder / "small.gguf.partial"
        temp.write_bytes(b"abxxefg")
        calls = []

        def resume(fd, start, part):
            calls.append((start, part["file"]))
            self.fetch(fd, start, part)

        download.install(self.folder, self.shard, 3, resume)
        download.install(self.folder, self.shard, 3, resume)
        self.assertEqual(calls, [(2, "second")])
        self.assertEqual(self.dest.read_bytes(), b"abcdefg")
        self.assertFalse(temp.exists())

    def test_incomplete_or_wrong_parts_never_published(self):
        for bad in [b"", b"a", b"xx", b"abc"]:
            self.parts["first"] = bad
            with patch.object(download.time, "sleep"), self.assertRaises(OSError):
                download.install(self.folder, self.shard, 3, self.fetch)
            self.assertFalse(self.dest.exists())

    def test_full_file_recheck(self):
        self.shard["sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            download.install(self.folder, self.shard, 3, self.fetch)
        self.assertFalse(self.dest.exists())

    def test_no_overwrite(self):
        self.dest.write_bytes(b"unrelated")
        with self.assertRaises(ValueError):
            download.install(self.folder, self.shard, 3, self.fetch)
        self.assertEqual(self.dest.read_bytes(), b"unrelated")

    def test_delta_without_parts(self):
        delta = asset("iq1.evondelta", b"delta")
        self.parts[delta["file"]] = b"delta"
        download.install(self.folder, delta, 1, self.fetch)
        self.assertEqual((self.folder / delta["file"]).read_bytes(), b"delta")

    def test_reject_linked_partial(self):
        source = self.folder / "keep"
        source.write_bytes(b"keep")
        temp = self.folder / "small.gguf.partial"
        temp.symlink_to(source)
        with self.assertRaises(OSError):
            download.install(self.folder, self.shard, 1, self.fetch)
        self.assertEqual(source.read_bytes(), b"keep")

    def test_manifest_matches_codec(self):
        raw = Path(__file__).with_name("manifest.json").read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), download.MANIFEST_SHA256)
        m = json.loads(raw)
        for row, expected in zip(
            [*m["outputs"], m["delta"]],
            [frozen_pack.EXPERT, frozen_pack.NGRAM, frozen_pack.DELTA],
        ):
            self.assertEqual((row["bytes"], row["sha256"]), expected)
            if "parts" in row:
                self.assertEqual(sum(p["bytes"] for p in row["parts"]), row["bytes"])
                for n, part in enumerate(row["parts"], 1):
                    self.assertEqual(part["file"], row["file"] + f".part{n:03d}")
                    self.assertLess(part["bytes"], 2 << 30)


if __name__ == "__main__":
    unittest.main()
