# Airbnb Nightly Price Prediction (5 cities)

Machine Learning mini-project. Predicts the nightly price of an Airbnb listing from its
attributes, using ~117k listings across London, Athens, Hong Kong, Singapore and Albany.

## Results (held-out 20% test set, 16,775 listings)

| Model | R² (log price) | MAE ($) | MAPE |
|---|---|---|---|
| Linear / Ridge / Lasso | 0.66 | ~96 | ~39% |
| KNN | 0.698 | 92.0 | 37.9% |
| SVR (RBF, 15k sample) | 0.698 | 91.6 | 35.2% |
| Random Forest | 0.820 | 66.5 | 26.9% |
| XGBoost | 0.828 | 65.6 | 26.5% |
| Voting ensemble | 0.824 | 67.0 | 26.8% |
| **Stacking ensemble (best)** | **0.831** | **64.8** | **26.1%** |

## Repository layout

```
.
├── airbnb_price_prediction.ipynb   # full pipeline: load -> clean -> EDA -> models -> ensembles -> analysis
├── requirements.txt
├── data/                           # put the 5 city CSVs here (not committed) - see data/README.md
├── figures/                        # charts exported from the notebook (used in report + slides)
├── report/                         # 2-page write-up (PDF)
└── slides/                         # presentation deck
```

## Setup and run

```bash
git clone <this-repo-url> && cd <repo-folder>
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# copy the five CSVs into data/ (names in data/README.md)
jupyter notebook airbnb_price_prediction.ipynb
```

Run **Kernel -> Restart & Run All**. Expected runtime: several minutes (Random Forest, XGBoost and the
3-fold out-of-fold predictions for stacking dominate). Everything is seeded (`RANDOM_STATE = 42`), so
the numbers above reproduce.

## Method in brief

1. **Load & convert:** concatenate the five city files; convert prices to USD with fixed rates (`data/README.md`).
2. **Clean:** parse `$` prices, drop non-positive prices, trim each city's price to its 1st-99th percentile.
3. **Features (14):** 12 numeric (accommodates, bedrooms, beds, reviews, rating, lat/long, min nights,
   availability, superhost, instant-bookable, `n_amenities` engineered from the amenities list) + `city`, `room_type`.
   Price-derived columns (`estimated_revenue_l365d`, `price_quote_*`) are excluded as target leakage.
4. **Target:** `log1p(price_usd)` to tame the right skew; metrics are reported back in dollars.
5. **Preprocessing (inside a Pipeline, fit on train only):** median imputation + standard scaling; one-hot for categoricals.                  
6. **Models:** Linear, Ridge, Lasso, KNN, SVR, Random Forest, XGBoost; then a weighted Voting ensemble and a
   Stacking ensemble (Ridge meta-model over out-of-fold RF + XGB predictions).
7. **Split:** 80/20, stratified by city.

## Known limitations

- Fixed exchange rates, not date-matched to each listing snapshot.
- London is ~73% of the data, so it dominates the pooled model (`city_London` is the top XGBoost feature).
- No hyperparameter search; values were set by hand.
- Text (descriptions, reviews) and photos are not used.
