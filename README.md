# Customer Churn Prediction

Predicts which telecom customers are about to cancel their subscription, and decides **who should get a retention offer**. The threshold is chosen to maximise the campaign's expected profit instead of using the default 0.5. The project also has a Streamlit "churn risk calculator" that explains each prediction.

**Result:** logistic regression, test ROC-AUC **0.842**. With a profit-based threshold of 0.17, the simulated retention campaign earns **$80.6k vs $63.1k** with the default threshold (+28%) and catches 90% of churners instead of 56%.

## Data

[IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d): 7,043 customers and 19 features (contract, services, billing, tenure...). **26.5% churned.**

A quick look at the data already shows the main story:

| | Churn rate |
|---|---|
| Month-to-month contract | 42.7% |
| One-year contract | 11.3% |
| Two-year contract | 2.8% |
| Tenure ≤ 6 months | 52.9% |
| Tenure > 4 years | 9.5% |

A small cleaning gotcha: `TotalCharges` loads as text because 11 rows contain a blank. All 11 have `tenure = 0` (brand new customers who haven't been billed yet), so the right fill value is 0, not the column mean.

## Models

Compared using 5-fold stratified CV on the 80% training split:

| Model | CV ROC-AUC | CV PR-AUC |
|---|---|---|
| **Logistic regression** | **0.8455** | **0.6583** |
| Gradient boosting (HistGB) | 0.8445 | 0.6537 |
| Random forest | 0.8439 | 0.6539 |

All three are basically tied. This dataset is mostly about a few strong, roughly linear effects, so I went with logistic regression: it is just as accurate and much easier to explain to a business team.

Test set (1,409 customers): ROC-AUC 0.842, PR-AUC 0.635.

![curves](images/roc_pr_curves.png)

## Choosing the threshold with money, not accuracy

A churn model is only useful if someone acts on it. I simulated a retention campaign with these assumptions (they're made up but plausible, and live at the top of `train.py`):

- contacting a customer (discount + call) costs **$50**
- **40%** of the would-be churners we contact decide to stay
- a customer who stays is worth **12 months** of their monthly bill

The threshold is picked to maximise profit on **out-of-fold CV predictions**, so the test set is never used for this choice. The result is 0.17. That's much lower than 0.5, because missing a churner costs far more than a $50 offer to someone who would have stayed anyway.

![profit](images/profit_vs_threshold.png)

Results on the test set:

| Strategy | Customers contacted | Churners caught | Profit |
|---|---|---|---|
| Do nothing | 0 | 0% | $0 |
| Contact everybody | 1,409 | 100% | $60,182 |
| Model @ 0.50 | 319 | 55.9% | $63,118 |
| **Model @ 0.17** | **749** | **89.8%** | **$80,555** |

Accuracy drops to 68% at this threshold, and **that's fine**: accuracy is not what the business cares about here. The best threshold depends heavily on the assumptions, though. The profit curve is quite flat below 0.3, so with a cheaper offer, contacting almost everyone gets close to the best.

## What drives churn

![drivers](images/churn_drivers.png)

- **Short tenure** is the strongest signal by far. New customers leave; loyal ones stay.
- **Month-to-month contracts**, **fiber optic** internet and **electronic check** payments increase risk. A two-year contract and DSL decrease it.
- Customers *without* online security / tech support churn more. These could be good add-ons to include in the retention offer.
- `TotalCharges` showing up as "more likely to churn" while `MonthlyCharges` shows as "less likely" looks wrong, but it's collinearity: TotalCharges ≈ tenure × MonthlyCharges (correlation 0.9996). Those three coefficients shouldn't be read separately.

The app shows the same breakdown for a single customer (coefficient × feature value):

```
$ python predict.py
new fiber customer, month-to-month: churn probability 73.0% -> SEND OFFER
    tenure                              +1.50
    Contract_Month-to-month             +0.55
    InternetService_Fiber optic         +0.49
5-year customer, 2-year contract: churn probability 1.3% -> no action
```

## Running it

```bash
pip install -r requirements.txt
python train.py        # downloads the data on first run, ~10 s
python predict.py
streamlit run app.py
pytest tests
```

## Files

```
customer-churn-prediction/
|-- data.py         # download + cleaning
|-- train.py        # model comparison, profit-based threshold, evaluation, plots
|-- predict.py      # scoring + per-customer explanation
|-- app.py          # Streamlit risk calculator
|-- metrics.json
|-- images/
`-- tests/
```

## Limitations

- The campaign numbers are assumptions. With real data you'd measure the offer's actual effect with an A/B test, and ideally model *uplift* (who changes their mind because of the offer) rather than churn risk.
- It's a single snapshot with no time dimension. A real system would predict "churn in the next 30 days" from usage history.
