# Prompt log

AI tool: Claude (Anthropic). This log lists the requests I made and what came back. The last column is for me to
fill in: what I checked, changed or rejected. (Edit this file so it reflects what you actually did.)

| # | What I asked Claude | What Claude produced | What I checked or changed |
|---|---|---|---|
| 1 | Help create an HTML project for a dataset from the project guidelines. | A plan for the two tasks and the page structure. | |
| 2 | Help finding two datasets (topic: housing and real estate). | Suggested Inside Airbnb and FFIEC HMDA, and how to download each. | |
| 3 | Checked whether my two downloaded files work. | Confirmed fit for regression (Airbnb price) and classification (HMDA denial), and flagged the host-name personal information. | |
| 4 | Draft the dataset proposal. | Proposal text. It was approved by Dr. Levkoff. | |
| 5 | Make the cleaned CSVs. | `clean_data.py`, the two cleaned CSVs and `codebook.md`. | |
| 6 | Walk me through GitHub upload steps. | Step-by-step repository instructions. | |
| 7 | Build the page skeleton, shared tools (seeded partition, standardizer, charts) and Parts 1 and 5. | Page skeleton and descriptive panels. | I opened it in Safari and confirmed it looked right. |
| 8 | Build Parts 2 and 3 (candidates, partition, cross-validation, benchmark). | Regression candidates and benchmark table and plots. | |
| 9 | Build Part 4 and Parts 5 to 8. | Tuning and regularization panels; classification models, benchmark, ROC, decision regions, tuning. | |
| 10 | Write the R and Python replication scripts and the page text. | `replicate.py` (203 of 203 numbers match the page), `replicate.R` (not run by Claude: R was not available), drafted intros, Part 0 and Part 9. | |
