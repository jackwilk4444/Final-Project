# Codebook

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

| Step | Rows remaining |
|---|---|
| Raw file | 13,253 |
| Dropped rows with a missing output or input | 9,815 |
| Dropped nightly prices above $1,500 (extreme outliers) | 9,654 |
| Dropped minimum stays above 365 nights | 9,654 |
| Dropped listings with more than 10 bedrooms | 9,652 |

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

| Step | Rows remaining |
|---|---|
| Raw file | 6,768 |
| Kept originated (1) and denied (3) applications only | 4,199 |
| Dropped rows with a missing input | 3,889 |
| Dropped rows with income of zero or less | 3,834 |
| Dropped loan-to-value ratios above 150% | 3,828 |
| Dropped income above its 99th percentile (2,753) | 3,789 |
| Dropped loan_amount above its 99th percentile (3,834,200) | 3,757 |
| Dropped property_value above its 99th percentile (6,696,900) | 3,735 |

**Final denied share:** 31.9%. A model that predicts "not denied" for every row would be
68.1% accurate; every model must beat that.

**Leakage removed:** denial_reason fields, interest_rate, rate_spread, and all loan-cost and
fee fields exist only after a decision is made, so they are not used.
**Protected characteristics:** race, ethnicity, sex, and age fields are not used in the models.
**Limitation:** all rows come from a single lender, so results describe that lender's decisions.

## Partition files

`data/partition_airbnb_seed10.csv` and `data/partition_hmda_seed10.csv` list, for every `row_id`, whether the
row is in the training or holdout partition and (for training rows) its cross-validation fold 1 to 5. They are
exported by the page at the default setting (seed 10, 70% training, 5 folds) and are read by the R and Python
replication scripts so that all three produce the same partition. Use the "Download partition as CSV" buttons
on the page to export a partition for any other seed.
