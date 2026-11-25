# FNSPID price files: credit and licence

The three price files in `data/raw/fnspid/prices/` are not this project's work. They are
copied, unchanged, from the FNSPID dataset. This note sits beside them (in `data/raw/`,
so that only the three data files are tracked inside `data/raw/fnspid/`).

## Credit

- **Dataset:** FNSPID, "Financial News and Stock Price Integration Dataset".
- **Authors:** Zihan Dong, Xinyu Fan and Zhiyuan Peng (2024). arXiv:2402.06698.
- **Source:** the official Hugging Face dataset `Zihan1004/FNSPID`, at commit
  `bf9189c41527198897d1af3e17b1a0095279fc45`, retrieved 11 Nov 2026 (AEDT).
- **File in the dataset:** `Stock_price/full_history.zip`
  (589,525,596 bytes, SHA-256
  `03da4fce7ebea90d5715ba3501773d410ae663b617027b338ef000a9955dab91`, equal to the
  value Hugging Face publishes for it).

## Licence

**CC BY-NC 4.0** (Creative Commons Attribution-NonCommercial 4.0 International), as
stated on the dataset card: <https://creativecommons.org/licenses/by-nc/4.0/>.

- These files may be shared and adapted for non-commercial purposes, with credit.
- This project is non-commercial.
- This licence covers these three data files only. It says nothing about the licence of
  this repository's code.

## Changes made

**None.** Each file is the archive member `full_history/<ticker>.csv`, copied byte for
byte by `tools/fnspid_slice.py prices`. Git is told never to convert their line endings
(`.gitattributes`), so a clone holds the same bytes.

## The files and their hashes

| File | Archive member | Bytes | Rows | Dates | SHA-256 |
|---|---|---|---|---|---|
| `data/raw/fnspid/prices/IBM.csv` | `full_history/IBM.csv` | 1,413,853 | 15,605 | 1962-01-02 to 2023-12-28 | `b279e071488ee226ec767b3fa2fbbfc3db6c28fce259a7e72a260f1e650c4e1a` |
| `data/raw/fnspid/prices/KO.csv` | `full_history/KO.csv` | 1,549,720 | 15,606 | 1962-01-02 to 2023-12-28 | `7592c8323c0333963d5b78a0f7b799f32ac852625f971bef9f225afd602d6e82` |
| `data/raw/fnspid/prices/NVDA.csv` | `full_history/nvda.csv` | 684,800 | 6,275 | 1999-01-22 to 2023-12-28 | `4a19bbb6e3017da7cd39e33329fa82f93513783a069ca2c606a350758083c6a1` |

The same hashes are in `data/raw/fnspid_prices.sha256`, in the format `sha256sum` reads.
To check a clone, from the repo root:

```bash
sha256sum -c data/raw/fnspid_prices.sha256
```

`tests/test_p4_data.py` makes the same check, and also checks that nothing else under
`data/raw/fnspid/` is tracked.

## The seam in IBM.csv, and the one repair this project applies

**The forecaster does not read IBM.csv exactly as it is. It reads it with one repair.**
The file itself is committed unchanged.

- **The seam.** FNSPID's IBM file joins two downloads on 2020-04-02. IBM spun off Kyndryl
  in November 2021, and price providers then restated IBM's earlier history: prices
  divided by 1.046 and volume multiplied by 1.046. The rows from 2020-04-02 on were
  downloaded after that and are restated. The rows before it were downloaded earlier and
  are not.
- **What it does.** Rows before 2020-04-02 sit 4.6% too high in `open`, `high`, `low` and
  `close`, and 4.4% too low in `volume`, relative to the rest of the file. The join hides
  a real move: the file's close goes 105.14 to 105.16 on 2020-04-02 (+0.02%), where the
  true move that day was +4.6%.
- **The repair.** When the forecaster reads the file, rows dated before 2020-04-02 have
  their four price columns divided by 1.046 and their volume multiplied by 1.046. That
  puts the whole file on one scale. 63 of the forecaster's 1,005 rows are repaired
  (2020-01-02 to 2020-04-01), all of them training data.
- **Where it lives.** The date, the factor and the columns are in `configs/config.yaml`
  (`regression.price_repair`); the code is `repair_price_seam` in `src/data/prices.py`.
- **Only this exact file.** The repair is applied only to the file whose SHA-256 is
  `b279e071...4e1a` (above). Any other file is refused with an error, so a file that has
  already been corrected can never be repaired twice.
- **How it was checked** (25 Nov 2026, against a yfinance download of IBM from 2025 kept
  on the original laptop): before the repair the ratio of this file's prices to that
  file's steps from 1.3327 to 1.2741 on 2020-04-02 in all four price columns, a step of
  1/1.046. After the repair there is no step, and the 2020-04-02 return is +4.62% in
  both.
- **KO and NVDA** have no seam on that date in `open` or `close` (checked 25 Nov 2026) and
  are read as they are. The classification pipeline uses no repair.

## What is not here

No news text, no other ticker's prices and no source archive is committed. The other
files of the slice stay on the original laptop and are rebuilt with
`tools/fnspid_slice.py` (see `data/README.md`).

## Known problems in these files

See "Known problems in the source" in `data/README.md`. In short: rows are newest
first, the column order varies by file, `adj close` has a seam in 2020 in some files,
and IBM's file has the seam described above in every column. This project reads `open`,
`high`, `low`, `close` and `volume` by name and never uses `adj close`.
