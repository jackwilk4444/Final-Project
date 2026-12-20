# BUAN / ECON 381 Final Project

Live page: https://jackwilk4444.github.io/Final-Project/  (GitHub Pages, served from `index.html`)

Two prediction tasks, each compared across four candidate models and estimated live in the browser:

1. **Regression:** nightly price of San Diego Airbnb listings (Inside Airbnb).
2. **Classification:** whether a mortgage application at one California lender was denied (FFIEC / CFPB HMDA 2025).

## Files

| Path | What it is |
|---|---|
| `index.html` | The whole project: one self-contained page, no libraries, no network. Data are embedded. |
| `airbnb_sd_clean.csv`, `hmda_ca_clean.csv` | Cleaned data (no host names, bios, or protected-class fields). |
| `partition_*_seed10.csv` | Training / holdout / fold assignment exported by the page at the default setting. |
| `codebook.md` | Variables, units, source, and every cleaning step with row counts. |
| `clean_data.py` | Turns the raw downloads into the cleaned CSVs. |
| `replicate.py`, `replicate.R` | Re-estimate every model from the cleaned data and partition files and compare with the page. Also shown at the end of the page. |
| `prompt-log.md` | Log of the AI prompts used. |

The raw Inside Airbnb `listings.csv` is not in this repository (it contains host names and biographies). Download it
from https://insideairbnb.com/get-the-data/ to rerun `clean_data.py`.

## Running the replication scripts

```
# run from the folder that holds the scripts and CSV files
python3 replicate.py            # needs numpy, pandas, scipy
Rscript replicate.R             # base R only
```

Each script prints every quantity next to the value on the page, the difference, and OK / DIFFERENT at 3 significant digits.

## Data sources and credit

- Inside Airbnb (insideairbnb.com), San Diego listings, September 2026 scrape.
- FFIEC / CFPB Home Mortgage Disclosure Act Data Browser, 2025, California, one lender. Race, ethnicity, sex and age fields are deliberately not used.
