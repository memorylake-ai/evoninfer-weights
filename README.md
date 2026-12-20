# MemoryLake-Agent-IQ1

**Qwen4-35B-A3B · Experimental mixed-precision GGUF for Apple silicon**

In EvonWork 0.9.0, open **Server → Model setup**, select **GGUF UD-IQ1_S**, then select **MemoryLake-Agent-IQ1** under **IQ1 weights**. Original remains the default. The release ID is `iq1-research-v1`. This name does not change the file layout, hashes or model revision.

The two GGUF files form **one model**. The delta is optional and intended for people who already have the pinned Unsloth files.

| File | Bytes | Purpose |
| --- | ---: | --- |
| `evon-00001-of-00002.gguf` | 10,131,267,680 | Modified expert shard |
| `evon-00002-of-00002.gguf` | 11,520,258,240 | Unmodified n-gram table |
| `iq1.evondelta` | 1,610,067,542 | Alternative to downloading the full model |

## Download from GitHub

On macOS or Linux, use Git and Python 3.9 or later. The downloader uses only
the standard library. Allow 21.66 GB of free disk space for the two files,
plus space for your runtime. File size does not predict peak memory use.

```sh
git clone --branch iq1-research-v1 --depth 1 https://github.com/memorylake-ai/evoninfer-weights.git
cd evoninfer-weights
python3 download.py ./weights
(cd weights && shasum -a 256 -c ../GGUF.SHA256SUMS)
```

The [GitHub release](https://github.com/memorylake-ai/evoninfer-weights/releases/tag/iq1-research-v1)
contains 41 transport parts. The source archives contain no weights.
The downloader fetches four parts at a time, validates each part, and verifies
each assembled shard before giving it its final name. Run the same command
again to reuse verified parts. Use `--jobs 1` on a slow connection.
If you prefer complete files, use [Hugging Face](https://huggingface.co/flyinweb/evoninfer-weights/tree/main)
and download the two GGUF files plus `GGUF.SHA256SUMS`.

Both filenames must report OK. Keep both files together. Choose the first shard in a compatible Qwen4 GGUF reader. EvonWork 0.8.0 Model setup uses the stock Unsloth catalog. It does not automatically select these research files. Keep the original weights for rollback.

## How this model differs

Selected tensors use higher precision. Selected expert blocks were refitted using the pinned quantizations in [recipe.json](recipe.json). The n-gram table is unchanged. See [manifest.json](manifest.json) for sizes, SHA-256 digests and upstream revisions. See [NOTICE](NOTICE) and the [Apache 2.0 license](LICENSE) for attribution and redistribution terms.

## Reconstruct locally

If you already have the exact stock files, download only the delta and its checksum.

```sh
python3 download.py ./iq1-research-v1 --delta
cp SHA256SUMS ./iq1-research-v1/
```

1. Download the two [pinned IQ1_S files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/UD-IQ1_S).
   The IQ2 and Q4 entries in the manifest describe how the delta was made.
   You do not need them to apply it.
2. Stage the [EvonInfer v0.8.0 source](https://github.com/flyinweb/evoninfer/tree/v0.8.0)
   and run `uv sync --locked` in that checkout while connected.
3. Place the downloaded files in a trusted directory. Use a fresh output
   directory on the same APFS volume as the original files. Allow at least
   10,131,267,680 bytes plus 256 MiB for the new expert shard and reserve.
   Keep the stock files for rollback.
4. From the source checkout, set the first two paths and run the offline importer.

```sh
stock="/path/to/UD-IQ1_S"
bundle="/path/to/iq1-research-v1"
(cd "$bundle" && shasum -a 256 -c SHA256SUMS) &&
uv run --offline --locked python -m evoninfer.frozen_import \
  "$stock/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf" \
  "$stock/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf" \
  "$bundle/iq1.evondelta" "$stock/../evon-iq1-research-v1"
```

The importer checks the pinned output hashes before it makes the directory
available. An interrupted import can resume with the same command. It never
changes the active model. Preserve the output filenames and keep the
research copy separate from the managed catalog.

## Limits

Use isolated, read-only evaluation tools. The research configuration has not
met the independent no-unwanted-call gate. Its measurements on a 96 GiB
M2 Max with a 12 GiB engine cap do not qualify physical 16 GB machines,
all M-series chips or the signed app. See the
[qualification record](https://github.com/flyinweb/evoninfer/blob/v0.8.0/docs/performance/frozen-mma.md).
