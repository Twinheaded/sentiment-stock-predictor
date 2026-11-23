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

## What is not here

No news text, no other ticker's prices and no source archive is committed. The other
files of the slice stay on the original laptop and are rebuilt with
`tools/fnspid_slice.py` (see `data/README.md`).

## Known problems in these files

See "Known problems in the source" in `data/README.md`. In short: rows are newest
first, the column order varies by file, and `adj close` has a seam in 2020 in some
files. This project reads `open`, `high`, `low`, `close` and `volume` by name and never
uses `adj close`.
