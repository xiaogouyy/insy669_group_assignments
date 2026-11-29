# Project data

| Folder | In git? | Contents | Made by |
|---|---|---|---|
| `raw/` | no (too large) | Yelp Open Dataset: `yelp_academic_dataset_business.json`, `yelp_academic_dataset_review.json`, `yelp_academic_dataset_tip.json` (plus the original `Yelp JSON/` download) | download, see below |
| `processed/` | no (about 660 MB) | `restaurants.csv`, `reviews.csv`, `tips.csv`, TF-IDF matrices and vectorizers, `label_summary.csv` for the cities in `CITIES` (Philadelphia) | `notebooks/Text_analytics_project.ipynb` |
| `model/` | yes (about 47 MB) | `train.csv`, `test.csv` (stratified 80/20), `unlabeled.csv`, `split_summary.csv` | `notebooks/Data_reduction_and_split.ipynb` |

To train models you only need `model/`: it is in the repository, so no download is needed.

## Rebuilding everything from the raw data
1. Download the JSON version of the Yelp Open Dataset from https://business.yelp.com/data/resources/open-dataset/ and unzip it (and the `yelp_dataset.tar` inside).
2. Move `yelp_academic_dataset_business.json`, `yelp_academic_dataset_review.json` and `yelp_academic_dataset_tip.json` into `project/data/raw/`.
3. From `project/notebooks/`, run `Text_analytics_project.ipynb` (about 3 minutes), then `Data_reduction_and_split.ipynb`.

## Current split (Philadelphia, restaurants with at least 10 reviews)

`processed/restaurants.csv` keeps up to 100 reviews per restaurant. To keep `model/` under 50 MB as plain CSV, the `text` column in `model/` uses only the **35 most recent reviews** per restaurant (29 on average; `MAX_REVIEWS` in the split notebook).

| Label | Train | Test | Positives train / test | Positive rate | Missing (to predict) |
|---|---|---|---|---|---|
| romantic | 3094 | 775 | 89 / 23 | 0.029 | 1108 |
| GoodForKids | 3249 | 812 | 2422 / 606 | 0.746 | 916 |
| GoodForGroups | 3322 | 834 | 2635 / 663 | 0.794 | 821 |
| LoudNoise | 2889 | 725 | 330 / 83 | 0.114 | 1363 |

3615 restaurants in train, 904 in test, 458 with no label in `unlabeled.csv`. Labels are NaN where Yelp has no value: when training a label, drop rows where it is NaN.
