# Digitizer model archive, 25 December 2026

[models.csv](models.csv) maps 62 model paths from 18 training and evaluation runs to 50 distinct weight files (4,989,811,297 bytes). The inventory covers PyTorch and ONNX files available in the run directories at the time of the snapshot. It includes intermediate and interrupted runs. Presence here makes no claim about model quality or successful completion of a run.

The archive is private. This index contains the run number, whether the file was an input or an output, its original name, size, SHA-256 and the ordered names of its backup parts. Identical files share a backup. The private archive also contains the associated run logs and reports in two ZIP files named `ECG-execucoes-data2.zip` and `ECG-execucoes-data3.zip`.

## Find the files

For maintainers with access to the private Google Drive backup dated 25 December 2026, open the `Digitalizacao-ECG` folder. Use [models.csv](models.csv) to find a run and copy the exact filenames in `archive_parts_in_order`. The two ZIP files above hold run reports and logs. The model weights are separate. The index covers this snapshot only.

For source ECGs, use [PM-ECG-ID on Zenodo](https://doi.org/10.5281/zenodo.13617673) and the [benchmark download instructions](../../../benchmarks/pmcardio/README.md). The 1,604 source files in the historical `data/pm/` subset matched paths and sizes in the published ZIP. The subset is smaller than the full dataset. Use the original selection list when recreating a specific evaluation. Regenerate training caches from their inputs.

## Final check of the EU-RO-1 training volume

Two fresh listings on 25 December matched all 3,065 paths, sizes, modification times and available ETags in the original inventory. The 622 archived paths reference 27 private backup files, including `ECG-execucoes-data2.zip` for logs and `pmdiag_sel.csv`. The 33 model paths on this volume account for 26 distinct weights in the project index. Verify restored files with the checksums below. The archive excludes reproducible caches and source images.

The two 34-byte entries `realstrips` and `realstrips_x2_smoke` returned 404 on individual S3 reads. The [historical builder](https://github.com/fmenegui/ecg-classic/blob/ed5b29487ccdab8d27eb58d8c14a8e4f7d676959/hybrid/realstrips_build.py) creates symbolic links when given a cache directory. Recomputing the cache keys from that revision and the run logs reproduces the two existing 34-character targets below. This is indirect evidence. S3 did not expose the link contents.

| Output name | Expected cache directory | Pages | Chunk size | Seed | Horizontal scale |
|---|---|---:|---:|---:|---:|
| `realstrips` | `/workspace/cache/real-2c1233c68a07` | 7,000 | 400 | 0 | 2 |
| `realstrips_x2_smoke` | `/workspace/cache/real-cc78da202a86` | 40 | 400 | 0 | 2 |

To regenerate either set, use the historical builder and its matching `realstrips.py` with authorized Kaggle inputs. Set `--out` to a fresh path and supply `--cache`, `--max-pages`, `--chunk 400`, `--seed 0` and `--xup 2`. A different revision may produce different cache keys. See [infrastructure](../../infrastructure.md) for the training workflow.

## Verify a restored model

Download the listed parts into a local directory. A plus sign in the last column separates consecutive pieces of a single file. Concatenate the parts in order as binary data. Check the resulting size and SHA-256 against the row before use.

The following example verifies every distinct weight in a local copy of the archive. Run it from a directory containing the backup files and a copy of this CSV.

```python
import csv
import hashlib
from pathlib import Path

seen = set()
with open("models.csv", newline="") as table:
    for row in csv.DictReader(table):
        expected = row["sha256"]
        if expected in seen:
            continue
        digest = hashlib.sha256()
        size = 0
        for name in row["archive_parts_in_order"].split("+"):
            with Path(name).open("rb") as source:
                while chunk := source.read(1024 * 1024):
                    size += len(chunk)
                    digest.update(chunk)
        if size != int(row["bytes"]) or digest.hexdigest() != expected:
            raise ValueError(row["model"])
        seen.add(expected)
print(len(seen), "distinct weights verified")
```

See the [experiment log](../../experiments-log.md) for training conditions. The public index omits source images, training data, private storage locations and access credentials.
