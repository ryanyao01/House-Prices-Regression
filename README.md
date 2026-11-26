# House Prices Regression

Predicting home sale prices in Ames, Iowa for Kaggle's **House Prices: Advanced Regression Techniques** competition (79 features describing each house).

## Approach

1. **Exploratory analysis:** the distribution of `SalePrice`, missing values per feature, correlations with price, and plots of living area, year built and overall quality against price.
2. **Preprocessing** with a scikit-learn `ColumnTransformer`:
   - numeric features: median imputation, then standardization
   - categorical features: most-frequent imputation, then one-hot encoding
3. **Model comparison** on an 80/20 train/validation split (`random_state=42`), with every model in the same pipeline.
4. **Final model:** gradient boosting, refit on all training data to produce `submission.csv`.

## Validation results

| Model | Validation RMSE ($) | Validation R² |
|---|---|---|
| **Gradient Boosting** | **26,708** | **0.907** |
| CatBoost | 26,975 | 0.905 |
| XGBoost | 27,592 | 0.901 |
| Lasso (α = 0.1) | 28,365 | 0.895 |
| Ridge (α = 0.1) | 29,228 | 0.889 |
| LightGBM | 29,347 | 0.888 |
| AdaBoost | 34,707 | 0.843 |
| Linear Regression | diverged | — |

Plain linear regression blew up: with hundreds of one-hot columns, several are perfectly collinear, and without regularization the coefficients become unstable. Ridge and Lasso fix this, which is a small, concrete example of why regularization matters.

## Notes and next steps

- Kaggle scores this competition by RMSE on the **log** of sale price, while the validation numbers above are RMSE in dollars. Modelling `log(SalePrice)` directly would match the competition metric and reduce the influence of very expensive houses.
- Next steps: a log-transformed target, cross-validation instead of a single split, and tuning the top boosting models.

**Kaggle public score:** 0.13827(RMSE on log price; predictions typically within about 15% of the true price)

## Tools

Python, pandas, NumPy, scikit-learn, XGBoost, LightGBM, CatBoost, seaborn, matplotlib.
