"""Mirror only verified data to a draft. Never publish a release or replace assets."""

import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import frozen_pack

REPO = "memorylake-ai/evoninfer-weights"
TAG = "iq1-research-v1"
RELEASE = f"repos/{REPO}/releases/490095944"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def status():
    data = json.loads(subprocess.check_output(["gh", "api", RELEASE]))
    require(data["draft"] and data["tag_name"] == TAG, "Require the original draft")
    return {a["name"]: a for a in data["assets"]}


def present(row, assets):
    asset = assets.get(row["file"])
    if asset is None:
        return False
    require(
        asset["state"] == "uploaded"
        and asset["size"] == row["bytes"]
        and asset["digest"] == "sha256:" + row["sha256"],
        "Conflicting asset",
    )
    return True


def fetch(source, i, target):
    entry = source["files"][i]
    url = "https://huggingface.co/{}/resolve/{}/{}".format(
        source["repository"], source["revision"], entry["path"]
    )
    subprocess.run(
        [
            "curl",
            "--fail",
            "--silent",
            "--show-error",
            "--location",
            "--retry",
            "3",
            "--retry-all-errors",
            "--proto",
            "=https",
            "--max-time",
            "1200",
            "--output",
            str(target),
            url,
        ],
        check=True,
    )
    frozen_pack.verify(target, (entry["size"], entry["digest"].removeprefix("sha256:")))


class PartWriter:
    """Emit a bounded number of verified parts without staging a second model."""

    def __init__(self, directory, shard, assets, pool):
        self.directory = directory
        self.shard = shard
        self.parts = iter(shard["parts"])
        self.assets = assets
        self.pool = pool
        self.pending = []
        self.out = None
        self.full = hashlib.sha256()

    def upload(self, path):
        subprocess.run(
            ["gh", "release", "upload", TAG, "-R", REPO, str(path)], check=True
        )
        path.unlink()
        print("Uploaded", path.name)

    def write(self, data):
        self.full.update(data)
        buf = memoryview(data)
        while buf:
            if self.out is None:
                self.part = next(self.parts)
                self.left = self.part["bytes"]
                self.h = hashlib.sha256()
                self.path = self.directory / self.part["file"]
                self.out = self.path.open("xb")
            n = min(len(buf), self.left)
            self.h.update(buf[:n])
            self.out.write(buf[:n])
            self.left -= n
            buf = buf[n:]
            if self.left == 0:
                self.out.close()
                self.out = None
                require(self.h.hexdigest() == self.part["sha256"], "Wrong part digest")
                if present(self.part, self.assets):
                    self.path.unlink()
                else:
                    if len(self.pending) >= 2:
                        self.pending.pop(0).result()
                    self.pending.append(self.pool.submit(self.upload, self.path))
        return len(data)

    def finish(self):
        require(
            self.out is None
            and next(self.parts, None) is None
            and self.full.hexdigest() == self.shard["sha256"],
            "Wrong shard digest",
        )
        for job in self.pending:
            job.result()
        assets = status()
        require(
            all(present(p, assets) for p in self.shard["parts"]), "Missing release part"
        )


def mirror(name):
    index = {"expert": 0, "ngram": 1}[name]
    assets = status()
    manifest = json.loads(Path("manifest.json").read_text())
    with (
        tempfile.TemporaryDirectory() as tmp,
        concurrent.futures.ThreadPoolExecutor(2) as pool,
    ):
        d = Path(tmp)
        if index == 0:
            require(present(manifest["delta"], assets), "Missing delta")
            subprocess.run(
                [
                    "gh",
                    "release",
                    "download",
                    TAG,
                    "-R",
                    REPO,
                    "-p",
                    "iq1.evondelta",
                    "-D",
                    tmp,
                ],
                check=True,
            )
            frozen_pack.verify(d / "iq1.evondelta", frozen_pack.DELTA)
        fetch(manifest["sources"]["GGUF UD-IQ1_S"], index, d / "stock")
        writer = PartWriter(d, manifest["outputs"][index], assets, pool)
        with (d / "stock").open("rb") as stock:
            if index == 0:
                with (d / "iq1.evondelta").open("rb") as delta:
                    frozen_pack.reconstruct(stock, delta, writer, frozen_pack.EXPERT)
            else:
                while piece := stock.read(4 << 20):
                    writer.write(piece)
        writer.finish()


if __name__ == "__main__":
    mirror(sys.argv[1])
