# House Price Prediction using Voting Regressor

Estimates the sale price of a house in King County (USA) from its layout, quality, age and location. It is a supervised regression task with `price` as the target.

## Files
| File | Purpose |
|---|---|
| `House_Price_Prediction.ipynb` | Full workflow with code, outputs and diagrams |
| `kc_house_data.csv` | Dataset: 21,613 sales, 21 columns |

Running the notebook also creates `house_price_model.pkl` (about 90 MB).

## How to run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost shap joblib jupyter
jupyter notebook House_Price_Prediction.ipynb
```
Choose **Run All**. In Google Colab, upload both the notebook and the CSV.

## Workflow
EDA → feature engineering → 80/20 split → zipcode target encoding and scaling (fitted on training data) → model comparison → Voting Regressor (Random Forest, Gradient Boosting, XGBoost) → explainability → inference.

## Test set results (saved outputs)
XGBoost was not available when these outputs were produced, so scikit-learn's `HistGradientBoostingRegressor` stood in for it. **Re-run with `xgboost` installed and update this table before submitting.**

| Model (tuned) | MAE ($) | RMSE ($) | R² |
|---|---|---|---|
| Gradient Boosting | 63,859 | 117,808 | 0.908 |
| Voting Regressor | 64,384 | 118,876 | 0.907 |
| HistGB (XGBoost stand-in) | 65,301 | 120,848 | 0.903 |
| Random Forest | 71,887 | 140,824 | 0.869 |

**Finding:** the Voting Regressor is very close to the best single model, Gradient Boosting, but does not beat it on this split. Random Forest is the weakest member.

The most important features by permutation importance are zipcode (encoded), living area, latitude and grade.

## Choices that differ from the reference notebook
- Zipcode averages are computed from training data only, to avoid data leakage.
- Models are trained on `log(price)` because price is right-skewed.
- Sale year and month are used, and age is measured at the date of sale.
- The 33-bedroom entry is treated as a typing error and changed to 3.
- Features are scaled, and exact latitude and longitude are kept.

## Limitations
- Sales are from 2014-2015 and do not reflect current prices.
- Tuned settings come from the reference notebook. `RUN_SEARCH = True` runs a new, smaller search for Random Forest and Gradient Boosting.
- A random split with some repeat sales may make scores slightly optimistic.
