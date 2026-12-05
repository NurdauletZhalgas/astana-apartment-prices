# What should an apartment in Astana cost?

[![tests](https://github.com/NurdauletZhalgas/astana-apartment-prices/actions/workflows/tests.yml/badge.svg)](https://github.com/NurdauletZhalgas/astana-apartment-prices/actions/workflows/tests.yml)

**[Live demo](https://astana-apartment-prices-cm8dj2qejsfmx6dp85uiu4.streamlit.app)** · **[Русская версия](README.ru.md)**

A model that estimates the "fair" asking price of an apartment in Astana, Kazakhstan, from its parameters and location, gives an honest price range, explains each estimate, and flags listings priced far above or below it.

![Demo](reports/demo.jpg)

Paste the text of any listing (Ctrl+A, Ctrl+C on its page) and the form fills itself in: on 261 real listings rooms, year, floor, district and complex were extracted correctly every time, price in 213 of 214 cases (`src/listing_text.py`). The demo does not download pages by link because the listings site blocks automated access.

## Results

Tested once on 113 apartments the model never saw during training or tuning:

| Model | MAE, M ₸ | Median error | R² |
|---|---|---|---|
| Baseline: district median per m² × area | 8.03 | 12.6% | 0.73 |
| Ridge | 6.76 | 9.5% | 0.75 |
| Random Forest | 6.52 | 11.1% | 0.84 |
| **XGBoost** | **6.01** | **10.5%** | **0.85** |

- **How sure are these numbers?** 113 apartments is a small test, so I bootstrapped it (2,000 resamples). XGBoost: MAE 4.65–7.73 M ₸, R² 0.73–0.90 (95% CI). Its gain over the baseline is real: MAE lower by 0.84–3.30 M ₸ on the same resamples. The gap between XGBoost and Random Forest is within the noise (`reports/metrics_test_ci.csv`).
- **Price range you can trust.** The 80% interval (−18% … +22% around the estimate) covered 81% of test prices, the 90% interval covered 95%.
- **Location is a top-3 driver.** Geocoding addresses cut the error by 6% (R² 0.82 → 0.86 in cross-validation).
- **New complexes.** When whole residential complexes are held out (`GroupKFold`), XGBoost still reaches R² 0.83, so the model doesn't just memorise complexes.

## What drives the price

![Price per m² map](reports/map.png)

- **The river splits the city.** Left-bank districts (Yesil, Nura, Saraishyk) have a median of 686k ₸/m², right-bank ones 531k, about 30% less. Within 3 km of Bayterek the median is 694k ₸/m², more than 10 km away it's 515k.
- **Newer is pricier.** Buildings from 2021–24 have a median of about 700k ₸/m², pre-2006 ones about 480k.
- **Ceiling height** is the second strongest feature, most likely a proxy for building class.
- **"View of the embankment"** in the description goes with a median of 700k vs 601k ₸/m².

![SHAP importance](reports/importance.png)

These are associations in the data, not proven causes.

## Listings far from the estimate

8% of listings are 20%+ below the estimate and 12% are 20%+ above it. I read the descriptions of the largest gaps. Most of them have a reason the model can't see:

| Gap | What the description says |
|---|---|
| −45% | Small one-room flat in a building due in 2027, bare-shell finish, in an outlying microdistrict |
| −41% | Area in the listing is 144 m², the description says 163 m²: a data entry error |
| −36% | "Corridor-type" apartment (shared hallway), needs renovation |
| −34% | Two-level penthouse **under bank pledge** |
| +55% | "Exclusive offer, view of the embankment" in a premium complex |
| +70% | Freshly renovated, fully furnished flat in a new complex in a central district |

So a big gap means "check this listing", not "good deal". Four listings with clearly non-standard deals (assignment of rights, corridor-type flats) are excluded from training.

## Data

- Listing pages for apartment sales on Krisha.kz, December 2026. The site blocks automated scraping, so the pages were saved by hand from a browser and parsed by `src/parse.py`.
- 699 unique listings, 567 with an exact price and district. 2 duplicates (the same flat listed by different sellers) and 4 non-standard deals removed → **561 apartments**.
- Addresses are geocoded with OpenStreetMap (`src/geocode.py`). For 68% of apartments the exact building was found; for the rest, the centre of the complex or district is used. Points more than 7 km from their district are treated as geocoder errors.
- Sampling was balanced across the six districts, so city-wide averages from this data are biased.
- The full data is not published. `sample/listings_sample.csv` has 100 rows without IDs, addresses or sellers.

## Method

- **Target:** log of price per m². Metrics are computed on the full apartment price.
- **Features:** area, rooms, floor, building height, year built, ceiling height, first/last floor, district, building type, complex, condition, furniture, bathroom, coordinates, distance to Bayterek, and two flags from the description text ("view", "urgent").
- **Protocol:** 20% of apartments are held out as a test set until the end. On the other 80%: hyperparameter search and model comparison with 5-fold cross-validation, plus grouped CV by complex. The test set is used once.
- **Interval:** quantiles of out-of-fold log errors (split-conformal approach), checked for coverage on the test set.
- **Explanations:** SHAP values, with one-hot columns summed back to the original features (`src/explain.py`).
- **Tried and dropped:** mean price per m² of the 10 nearest neighbours (computed without leakage) and filling in missing complex names from the text. Neither improved cross-validation.

**Where the model is weaker:** median error is 8% for the cheapest quarter of apartments and 15% for the third quarter. Mid-to-upper prices depend more on things the model can't see: renovation quality, view, the specific building.

## Limitations

- These are asking prices, not transaction prices.
- One snapshot in time: prices change and the model needs retraining.
- The model doesn't see photos, renovation quality, legal status or construction deadlines.
- 561 apartments is a small dataset. The test set has 113, so test metrics carry noticeable uncertainty.

## Next steps

- Repeat the collection in a few months to measure how quickly the model goes stale.
- Add distances to schools, parks and shopping centres from OpenStreetMap.
- Extract more from description text (renovation, view, legal flags) with a small language model.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py         # demo, works with the model in models/
pytest -q                    # tests (pip install -r requirements-dev.txt)
```

Full rebuild needs the saved HTML pages in `data/`:

```bash
python src/parse.py          # data/*.html -> data/listings.csv
python src/geocode.py        # addresses -> data/geocode.csv (OpenStreetMap, ~1 request/s)
python src/eda.py            # charts in reports/
python src/train.py          # tuning, metrics, SHAP, map, model
python src/make_notebook.py  # analysis.ipynb from reports/
```

Walkthrough with code: [analysis.ipynb](analysis.ipynb).
