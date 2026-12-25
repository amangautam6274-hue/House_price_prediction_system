# California House Price Prediction

An end-to-end regression project that predicts the **median house value of a California district** from its location, housing stock, population and income. It covers exploratory analysis, a leakage-aware scikit-learn pipeline, cross-validated model comparison, hyperparameter search and a held-out test evaluation.

**Result:** a `HistGradientBoostingRegressor` reaches **RMSE $47,886**, **MAE $31,822** and **R² 0.825** on the test set, a 32% lower RMSE than the linear regression baseline.

## Dataset

The California Housing dataset, in the version that includes `ocean_proximity`. Each row is one district, not one house.

| Property | Value |
|---|---|
| Rows | 20,640 |
| Columns | 10 (8 numerical features, 1 categorical feature, 1 target) |
| Target | `median_house_value` (USD) |
| Missing values | 207, all in `total_bedrooms` (1.0% of rows) |

| Feature | Description |
|---|---|
| `longitude`, `latitude` | District location |
| `housing_median_age` | Median age of houses in the district |
| `total_rooms`, `total_bedrooms` | Totals for the whole district |
| `population`, `households` | People and households in the district |
| `median_income` | Median household income, on a scaled unit (0.5 to 15) |
| `ocean_proximity` | `<1H OCEAN`, `INLAND`, `NEAR OCEAN`, `NEAR BAY` or `ISLAND` |

## Pipeline

```mermaid
flowchart TD
    A[housing.csv] --> B[Exploratory analysis]
    B --> C[80/20 train-test split]
    C --> D[Preprocessing: ColumnTransformer]
    D --> E[Linear regression baseline]
    E --> F[5-fold CV on 5 models]
    F --> G[Randomized search on HistGradientBoosting]
    G --> H[Refit on full training set]
    H --> I[Test set evaluation]
```

Preprocessing lives inside a `ColumnTransformer`:

- **Numerical:** median imputation, then `StandardScaler`
- **Categorical:** most-frequent imputation, then `OneHotEncoder(handle_unknown='ignore')`

## Key EDA findings

- **The target is capped.** 965 districts (4.7%) sit at exactly $500,001, so the model cannot learn prices above that level.
- **Income is the strongest linear signal.** `median_income` correlates 0.69 with the target. The next strongest is `latitude`, at -0.14.
- **Size features are redundant.** `total_rooms`, `total_bedrooms`, `population` and `households` correlate 0.86 to 0.97 with each other.
- **`ISLAND` has only 5 rows**, so predictions for that category are unreliable.

## Results

### Model comparison (5-fold CV on the training set)

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| **HistGradientBoosting** | **48,131** | **32,232** | **0.827** |
| Random Forest | 49,442 | 32,268 | 0.817 |
| Ridge | 68,596 | 49,664 | 0.648 |
| Lasso | 68,603 | 49,667 | 0.648 |
| Linear Regression | 68,604 | 49,667 | 0.648 |

### Hyperparameter search

`RandomizedSearchCV` tried 25 of 243 combinations. Its best CV RMSE was **48,317**, which did not beat the default settings (48,131). The search never sampled the default combination, so it could not have picked it. The 0.4% gap is small next to the variation between folds, so the two are effectively tied.

Selected parameters: `learning_rate=0.05`, `max_leaf_nodes=63`, `min_samples_leaf=20`, `max_depth=None`, `l2_regularization=0.0`

### Final evaluation

| Model | Split | RMSE | MAE | R² |
|---|---|---:|---:|---:|
| Linear Regression (baseline) | Train | 68,434 | 49,595 | 0.650 |
| Linear Regression (baseline) | Test | 70,061 | 50,671 | 0.625 |
| **HistGradientBoosting (final)** | Train | 41,056 | 28,043 | 0.874 |
| **HistGradientBoosting (final)** | **Test** | **47,886** | **31,822** | **0.825** |

The final model overfits moderately (test RMSE is 17% above train RMSE), but its test RMSE is close to the CV estimate, so the CV score was a reliable guide.

## Repository structure

```
.
├── Housing_before_preprocessing.ipynb     # Exploratory data analysis
├── Preprocessing_modelBuilding.ipynb      # Preprocessing, training, tuning, evaluation
├── House_Price_Pipeline_Explained.pdf     # Full walkthrough of the pipeline
├── housing.csv                            # Dataset (add this yourself)
└── README.md
```

## How to run

1. Install the dependencies (`root_mean_squared_error` needs scikit-learn 1.4 or later):

   ```bash
   pip install numpy pandas matplotlib seaborn "scikit-learn>=1.4" jupyter
   ```

2. Get `housing.csv`. The notebooks read it from `/content/housing.csv`, the Google Colab path. To run locally, change that line to `pd.read_csv('housing.csv')`.

3. Run `Housing_before_preprocessing.ipynb` for the analysis, then `Preprocessing_modelBuilding.ipynb` for the models. Each notebook loads the data itself, so they can also be run separately.

Tree-model scores can shift slightly between runs because no `random_state` is set on the models.

## Known limitations

- `total_bedrooms` is filled with the full-dataset median **before** the split, so a trace of test data reaches training. The pipeline's own imputer makes this step unnecessary.
- The baseline was also scored on the test set before model selection. Selection itself used only CV scores.
- Predictions near $500,000 are unreliable because of the capped target.

## Possible improvements

- Remove the pre-split imputation and set `random_state` on every model
- Add ratio features: rooms per household, bedrooms per room, people per household
- Compare results with and without the capped districts
- Search more combinations, and include the default settings among them
- Save the fitted pipeline with `joblib` and serve it through a small app

## Tech stack

Python, NumPy, pandas, Matplotlib, seaborn, scikit-learn

## Author

Aman Gautam
IIT Patna
