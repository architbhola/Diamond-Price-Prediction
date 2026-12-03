# Diamond price prediction (instructional example)

Public diamonds dataset from ggplot2 (https://ggplot2.tidyverse.org/reference/diamonds.html). `diamonds.csv` is included.

Run: `python -m pip install -r requirements.txt && python project.py`.

## What it does
- Cleans the data: drops duplicates, non-positive dimensions and implausible sizes (>20 mm).
- Compares a median baseline, linear regression, random forest and gradient boosting, each on raw price and (where useful) log price.
- Reports absolute error (MAE, RMSE), R², and relative error (MAPE, median % error), overall and per price band.
- Evaluates on a random 80/20 split and on a stricter grouped split that keeps stones with the same carat/cut/color/clarity together.
- Reports a bootstrap 95% interval for the best model's test MAE.

## Results (test set, random split)
| Model | MAE ($) | Median error |
|---|---|---|
| Median baseline | 2,772 | 70% |
| Linear, raw price | 727 | 20% (746 negative predictions) |
| Linear, log price | 411 | 9% |
| Random forest, log price | 269 | 4.4% |
| Gradient boosting, log price | 269 | 4.7% |

Log-transforming the target helps linear regression a lot; it makes no real difference for tree models. The grouped split changes the tree-model errors only slightly.

## Limitations
- The data is an old snapshot of retail prices, so models describe that snapshot, not current values.
- Prices are capped near $18.8k in the data; the models cannot extrapolate beyond it, and relative error is slightly higher for the most expensive stones.
- Educational example only. It is not a valuation tool.