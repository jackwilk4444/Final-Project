"""
BUAN/ECON 381 project: data cleaning.

Reads the two RAW files and writes:
  data/airbnb_sd_clean.csv      (regression task)
  data/hmda_ca_clean.csv        (classification task)
  codebook.md                   (every cleaning step with row counts)

Usage (from the folder that holds the raw files):
  python clean_data.py
Raw file names expected:
  listings.csv
  state_CA_lei_AD6GFRVSDT01YPT1CS68.csv
"""
import os
import pandas as pd

RAW_AIRBNB = "listings.csv"
RAW_HMDA = "state_CA_lei_AD6GFRVSDT01YPT1CS68.csv"
OUT_DIR = "data"
os.makedirs(OUT_DIR, exist_ok=True)

log_air, log_hmda = [], []


def step(log, text, n):
    """Record a cleaning step and the number of rows left afterwards."""
    log.append((text, n))
    print(f"{text}: {n:,} rows")


# ---------------------------------------------------------------
# TASK 1 (regression): Inside Airbnb, San Diego listings
# ---------------------------------------------------------------
a = pd.read_csv(RAW_AIRBNB, low_memory=False)
step(log_air, "Raw file", len(a))

# price is stored as text such as "$145.00"
a["price_usd"] = pd.to_numeric(
    a["price"].astype(str).str.replace(r"[\$,]", "", regex=True), errors="coerce"
)

keep = ["id", "price_usd", "bedrooms", "accommodates", "minimum_nights",
        "number_of_reviews", "review_scores_rating", "room_type"]
a = a[keep].copy()

a = a.dropna()
step(log_air, "Dropped rows with a missing output or input", len(a))

a = a[a["price_usd"] <= 1500]
step(log_air, "Dropped nightly prices above $1,500 (extreme outliers)", len(a))

a = a[a["minimum_nights"] <= 365]
step(log_air, "Dropped minimum stays above 365 nights", len(a))

a = a[a["bedrooms"] <= 10]
step(log_air, "Dropped listings with more than 10 bedrooms", len(a))

a = a.rename(columns={"id": "listing_id"})
a["bedrooms"] = a["bedrooms"].astype(int)
a["minimum_nights"] = a["minimum_nights"].astype(int)
a = a.sample(frac=1, random_state=381).reset_index(drop=True)  # fixed shuffle
a.insert(0, "row_id", range(1, len(a) + 1))
a.to_csv(f"{OUT_DIR}/airbnb_sd_clean.csv", index=False)
air_final = a

# ---------------------------------------------------------------
# TASK 2 (classification): HMDA 2025, California, one lender
# ---------------------------------------------------------------
h = pd.read_csv(RAW_HMDA, low_memory=False)
step(log_hmda, "Raw file", len(h))

h = h[h["action_taken"].isin([1, 3])].copy()
step(log_hmda, "Kept originated (1) and denied (3) applications only", len(h))

h["denied"] = (h["action_taken"] == 3).astype(int)
h["open_end_loc"] = (h["open-end_line_of_credit"] == 1).astype(int)

purpose_names = {1: "Home purchase", 2: "Home improvement", 31: "Refinancing",
                 32: "Cash-out refinancing", 4: "Other purpose", 5: "Not applicable"}
h["loan_purpose"] = h["loan_purpose"].map(purpose_names)

keep = ["denied", "income", "loan_amount", "property_value",
        "loan_to_value_ratio", "loan_term", "open_end_loc", "loan_purpose"]
h = h[keep].copy()

h = h.dropna()
step(log_hmda, "Dropped rows with a missing input", len(h))

h = h[h["income"] > 0]
step(log_hmda, "Dropped rows with income of zero or less", len(h))

h = h[h["loan_to_value_ratio"] <= 150]
step(log_hmda, "Dropped loan-to-value ratios above 150%", len(h))

caps = {c: h[c].quantile(0.99) for c in ["income", "loan_amount", "property_value"]}
for c, cap in caps.items():
    h = h[h[c] <= cap]
    step(log_hmda, f"Dropped {c} above its 99th percentile ({cap:,.0f})", len(h))

h = h.sample(frac=1, random_state=381).reset_index(drop=True)  # fixed shuffle
h.insert(0, "row_id", range(1, len(h) + 1))
h.to_csv(f"{OUT_DIR}/hmda_ca_clean.csv", index=False)
hmda_final = h

share = h["denied"].mean()
print(f"\nFinal Airbnb rows: {len(air_final):,}")
print(f"Final HMDA rows: {len(hmda_final):,}  denied share: {share:.3f}  "
      f"majority-class accuracy: {1 - share:.3f}")


# ---------------------------------------------------------------
# Codebook
# ---------------------------------------------------------------
def table(log):
    rows = ["| Step | Rows remaining |", "|---|---|"]
    rows += [f"| {t} | {n:,} |" for t, n in log]
    return "\n".join(rows)


codebook = f"""# Codebook

## Task 1 (regression): Airbnb nightly price, San Diego

**Source:** Inside Airbnb, San Diego detailed listings (listings.csv), scraped September 2026.
https://insideairbnb.com/get-the-data/  (cite Inside Airbnb as the data source.)
**One row:** one active listing. **Cleaned file:** `data/airbnb_sd_clean.csv`

| Variable | Type | Units | Definition |
|---|---|---|---|
| row_id | integer | | Row number after a seeded shuffle (seed 381) |
| listing_id | integer | | Airbnb listing identifier |
| price_usd | numeric | USD per night | **Output.** Nightly price |
| bedrooms | numeric | count | Number of bedrooms |
| accommodates | numeric | guests | Maximum number of guests |
| minimum_nights | numeric | nights | Minimum stay required |
| number_of_reviews | numeric | count | Total reviews received |
| review_scores_rating | numeric | 1 to 5 | Overall guest rating |
| room_type | categorical | | Entire home/apt, Private room, Hotel room, Shared room |

**Cleaning steps**

{table(log_air)}

**Columns removed:** all host, text, URL, image, and availability columns (host names and
biographies are personal information); revenue and occupancy estimates (derived from price,
which would leak the output); `bathrooms` and `instant_bookable` (empty in this file).

## Task 2 (classification): mortgage application denied

**Source:** FFIEC/CFPB Home Mortgage Disclosure Act (HMDA) Data Browser, 2025, California,
one lender (LEI AD6GFRVSDT01YPT1CS68). https://ffiec.cfpb.gov/
Field definitions: https://ffiec.cfpb.gov/documentation/publications/loan-level-datasets/lar-data-fields/
**One row:** one loan application. **Cleaned file:** `data/hmda_ca_clean.csv`

| Variable | Type | Units | Definition |
|---|---|---|---|
| row_id | integer | | Row number after a seeded shuffle (seed 381) |
| denied | binary | 0/1 | **Output.** 1 if action_taken = 3 (application denied), 0 if 1 (loan originated) |
| income | numeric | $ thousands | Gross annual income relied on in the decision |
| loan_amount | numeric | USD | Amount of the loan applied for |
| property_value | numeric | USD | Value of the property securing the loan |
| loan_to_value_ratio | numeric | percent | Loan amount divided by property value |
| loan_term | numeric | months | Length of the loan |
| open_end_loc | binary | 0/1 | 1 if the product is an open-end line of credit (such as a HELOC) |
| loan_purpose | categorical | | Home purchase, Home improvement, Refinancing, Cash-out refinancing, Other purpose |

**Cleaning steps**

{table(log_hmda)}

**Final denied share:** {share:.1%}. A model that predicts "not denied" for every row would be
{1 - share:.1%} accurate; every model must beat that.

**Leakage removed:** denial_reason fields, interest_rate, rate_spread, and all loan-cost and
fee fields exist only after a decision is made, so they are not used.
**Protected characteristics:** race, ethnicity, sex, and age fields are not used in the models.
**Limitation:** all rows come from a single lender, so results describe that lender's decisions.
"""
with open("codebook.md", "w") as f:
    f.write(codebook)
print("Wrote data/airbnb_sd_clean.csv, data/hmda_ca_clean.csv, codebook.md")
