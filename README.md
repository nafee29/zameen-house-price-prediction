# Islamabad House Price Prediction

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nafee29/zameen-house-price-prediction/blob/main/house_price_model.ipynb)
![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end machine learning project that estimates what a house in Islamabad would be listed for.
It scrapes property listings from Zameen.com, cleans them, compares six regression algorithms, and serves
the best one in a small web app.

<p align="center">
  <img src="docs/images/app-prediction.png" width="640" alt="Streamlit app estimating PKR 6.61 crore for a 10 marla, 4 bedroom house in DHA Defence">
</p>

**Highlights**

- **Real data:** 750 houses for sale, collected on 19 December 2026 (677 after cleaning).
- **Six algorithms compared:** Linear Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost and CatBoost.
- **Best model:** Gradient Boosting on log price, with a cross-validated R² of **0.91** and a test R² of **0.81**.
  Half of its test predictions are within **11.4%** of the asking price.
- **Ready to run:** the trained model is included, so the app works without scraping or training first.

## Contents

- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [Results](#results)
- [Dataset](#dataset)
- [Scraper](#scraper)
- [Project structure](#project-structure)
- [Limitations](#limitations)

## Quick start

You need Python 3.12 or newer.

```bash
git clone https://github.com/nafee29/zameen-house-price-prediction.git
cd zameen-house-price-prediction
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`. Enter the area, bedrooms, bathrooms and location, then press
**Estimate price**.

To retrain the model, run every cell in the notebook. This replaces the files in `models/` and `results/`.

```bash
pip install notebook
jupyter notebook house_price_model.ipynb
```

You can also run it without installing anything by using the **Open in Colab** badge above.

## How it works

```mermaid
flowchart LR
    A[Zameen.com listings] -->|scraper.py| B[Raw CSV<br/>750 rows]
    B -->|clean| C[Clean CSV<br/>677 rows]
    C -->|train and compare| D[6 algorithms]
    D -->|best CV R²| E[Saved model]
    E -->|app.py| F[Price estimate]
```

1. **Collect.** Listings are read from the JSON that Zameen embeds in each page.
2. **Clean.** Repeated postings are removed, impossible values are treated as missing, swapped coordinates are
   fixed, and price-per-marla outliers are dropped (1.5 × IQR on the log scale).
3. **Prepare.** Missing numbers are filled with the median and locations are one-hot encoded. These steps sit inside
   a scikit-learn `Pipeline`, so they learn only from the training split.
4. **Train.** Each algorithm is trained on the raw price and on the log price. The Random Forest, XGBoost and CatBoost
   models are also tuned with a randomized search.
5. **Select.** The model with the highest 5-fold cross-validated R² on the training set is chosen.

## Results

Scores come from a held-out test set of 136 houses. The table shows the best version of each algorithm by cross-validated
R². Errors are in crore PKR (1 crore = 10 million).

| Algorithm | Version | CV R² | Test R² | MAE | RMSE |
|---|---|---:|---:|---:|---:|
| **Gradient Boosting** | log price | **0.909** | 0.810 | 1.78 | 3.97 |
| CatBoost | log price, tuned | 0.891 | 0.879 | 1.61 | 3.16 |
| Linear Regression | raw price | 0.884 | 0.670 | 2.74 | 5.23 |
| Random Forest | log price | 0.884 | 0.855 | 1.73 | 3.47 |
| XGBoost | log price, tuned | 0.871 | 0.891 | 1.62 | 3.01 |
| Decision Tree | log price | 0.806 | 0.798 | 2.02 | 4.09 |

Gradient Boosting has the best cross-validated score, but tuned XGBoost scores higher on this test split. The model is still
picked by cross-validation, because choosing by test score would make the reported accuracy look better than it is. With
only 136 test houses, one expensive house can move the test score a lot.

The app uses the same algorithm, retrained on only the inputs a user can type in. That version has a test R² of 0.84 and an
MAE of 1.65 crore. All 15 model versions are in [`results/model_results.csv`](results/model_results.csv).

![Actual against predicted prices, and the spread of percentage errors](results/figures/best_model_predictions.png)

<details>
<summary><b>More charts</b></summary>

**All models compared**

![R², MAE and RMSE for every model](results/figures/model_comparison.png)

**What the model relies on.** Area accounts for most of the prediction.

<img src="results/figures/feature_importance.png" width="640" alt="Feature importance, led by area">

**Price distribution.** Prices are heavily skewed, which is why training on the log price helps most models.

![Price distribution on the raw and log scales](results/figures/price_distribution.png)

</details>

## Dataset

| File | Rows | Description |
|---|---:|---|
| `data/zameen_islamabad_raw.csv` | 750 | Houses as collected on 19 December 2026. All results above use this file. |
| `data/zameen_islamabad_clean.csv` | 677 | The same data after cleaning. |
| `data/zameen_islamabad_raw_2026-12-23.csv` | 700 | A later scrape that adds flats and details such as built year, parking and kitchens. Not used for the results. |

The main columns are price, area (in marla), bedrooms, bathrooms, location, property type, coordinates and date added. The
19 December data came from search pages only, so its detail columns are empty.

The scraper does not collect seller names, phone numbers or email addresses.

## Scraper

```bash
python scraper.py --max 700 --out data/my_scrape.csv
```

This opens a Google Chrome window and takes about 45 minutes for 700 listings. Give it a new `--out` file, because it resumes
from an existing one and stops if that file already has enough rows.

- Moves through the search pages and opens each listing for its details.
- Saves after every listing, resumes after a stop, retries failed pages and skips duplicates.
- Waits a random 2 to 4 seconds between pages to keep the load on the site low.
- Pauses if Zameen shows a security check, so you can complete it yourself in the window.

| Option | Purpose |
|---|---|
| `--max` | Number of listings to collect (default 700) |
| `--out` | Output CSV file |
| `--category` | `Homes` (default), `Houses_Property` or `Flats_Apartments` |
| `--no-details` | Read search pages only, which is faster but collects fewer columns |
| `--engine requests` | Use Requests and BeautifulSoup instead of Chrome. Zameen was blocking this with a security check in December 2026. |

Run `python scraper.py --help` for the full list.

## Project structure

```text
├── app.py                    Streamlit prediction app
├── house_price_model.ipynb   Cleaning, training, evaluation and charts, with outputs
├── scraper.py                Zameen.com scraper
├── requirements.txt
├── data/                     Raw and cleaned datasets
├── models/                   Trained model and its settings
├── results/                  Model comparison table and charts
└── docs/images/              Screenshots
```

## Limitations

- The model learns **asking prices**, not final sale prices, so treat an estimate as a guide and not a valuation.
- The data is a snapshot from December 2026 and covers Islamabad only.
- Estimates are weaker for very expensive houses and for locations with few listings.
- Condition, age and finishing are not included, because the training data does not have them.

## License and data use

The code is released under the [MIT License](LICENSE). The license does not cover the listing data, which belongs to Zameen.com
and its advertisers and is included for education and research only. This project is not affiliated with Zameen.com. Check the
site's terms before you run the scraper.

## Author

**M. Nafay Anjum** · [@nafee29](https://github.com/nafee29)

Built as the terminal project for a Machine Learning Fundamentals lab.
