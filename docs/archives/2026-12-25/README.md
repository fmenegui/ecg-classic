# Digitizer model archive, 25 December 2026

[models.csv](models.csv) maps 62 model paths from 18 training and evaluation runs to 50 distinct weight files (4,989,811,297 bytes). The inventory covers PyTorch and ONNX files available in the run directories at the time of the snapshot. It includes intermediate and interrupted runs. Presence here makes no claim about model quality or successful completion of a run.

The archive is private. This index contains the run number, whether the file was an input or an output, its original name, size, SHA-256 and the ordered names of its backup parts. Identical files share a backup. The private archive also contains the associated run logs and reports in two ZIP files named `ECG-execucoes-data2.zip` and `ECG-execucoes-data3.zip`.

## Find the files

For maintainers with access to the private Google Drive backup dated 25 December 2026, open the `Digitalizacao-ECG` folder. Use [models.csv](models.csv) to find a run and copy the exact filenames in `archive_parts_in_order`. The two ZIP files above hold run reports and logs. The model weights are separate. The index covers this snapshot only.

For source ECGs, use [PM-ECG-ID on Zenodo](https://doi.org/10.5281/zenodo.13617673) and the [benchmark download instructions](../../../benchmarks/pmcardio/README.md). The 1,604 source files in the historical `data/pm/` subset matched paths and sizes in the published ZIP. The subset is smaller than the full dataset. Use the original selection list when recreating a specific evaluation. Regenerate training caches from their inputs.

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
