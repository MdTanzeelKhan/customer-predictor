# Churn Gaurd – Customer Churn Prediction

I built Churn Gaurd to explore which customers are most likely to cancel a subscription. Say you have time to call a few customers this afternoon. One joined last month and has already called support four times. Another has been with you for a year but rarely logs in. I wanted to see how a model would weigh those clues and who it might miss.

[Setup](#setup) · [How to use the notebook](#how-to-use-the-notebook) · [Reading the results](#reading-the-results) · [Troubleshooting](#troubleshooting)

## Before you start

I used Python 3.11 and VS Code with the Python and Jupyter extensions. You’ll need an internet connection to install the packages. After setup, you can run the analysis locally.

[**churn gaurd.ipynb**](./churn%20gaurd.ipynb) generates 1,000 fictional customers, trains a logistic regression model and shows sample predictions. You don’t need to download a dataset or supply an API key.

## Setup

On GitHub, choose **Code → Download ZIP** and extract the archive. Open a terminal in the folder containing **churn gaurd.ipynb**. If you already have the project on your computer, open that folder directly.

Create a virtual environment, run the activation command for your terminal and install the dependencies. If you already have a **.venv** folder, skip the first row.

| Task | Command |
| --- | --- |
| Create the environment | `python -m venv .venv` |
| Activate in Windows PowerShell | `.\.venv\Scripts\Activate.ps1` |
| Activate in Windows Command Prompt | `.venv\Scripts\activate.bat` |
| Activate in Bash or Zsh on macOS or Linux | `source .venv/bin/activate` |
| Install the dependencies | `python -m pip install ipykernel numpy pandas matplotlib seaborn scikit-learn` |

<details>
<summary><strong>Running Churn Gaurd in JupyterLab</strong></summary>

1. With the virtual environment active, run `python -m pip install jupyterlab`.
2. Run `python -m jupyterlab "churn gaurd.ipynb"` and keep the terminal open.
3. In the browser, choose **Run → Run All Cells**. Skip ahead to [Reading the results](#reading-the-results) when the notebook finishes.

</details>

## How to use the notebook

1. **Open the notebook.** In VS Code, open **churn gaurd.ipynb** and choose **Select Kernel**. Pick the Python interpreter in **.venv**.
2. **Run the analysis.** Choose **Run All**. The notebook generates the customers, draws the charts and trains the model.
3. **Compare customer groups.** Under **Exploratory Data Analysis**, check how churn varies by contract type and how long customers stayed before leaving.
4. **Check individual predictions.** Under **Sample Churn Risk Predictions**, compare each customer’s probability and risk level with **Actual Churn**. The notebook shows three examples.

To score a different customer, add a code cell after the analysis and run the example below. Change `0` to another row number from `0` to `999`. The double brackets keep the row in the format the prediction function expects.

```python
customer = df_processed.iloc[[0]]
probability, risk = predict_churn_risk(customer, model, scaler, feature_columns)
print(f"Churn probability: {probability:.1%} | Risk: {risk}")
```

## Reading the results

The **risk level** groups customers by their estimated probability of leaving. In the example run, **14 of 200** test customers fell into the high-risk group. They had been with the service for an average of **1.5 months**.

| Risk level | Predicted churn probability |
| --- | --- |
| Low | 40% or less |
| Medium | Above 40% and up to 70% |
| High | Above 70% |

A customer with a score of 68% falls into the medium-risk group. The model still predicts that customer will leave because it uses a 50% cutoff for its yes-or-no prediction. That distinction matters when you compare the high-risk list with the **Model Performance Evaluation**.

| Metric | Test result |
| --- | ---: |
| Precision | 64.0% |
| Recall | 43.2% |
| F1 score | 0.516 |
| ROC AUC | 0.723 |

Of the customers the model predicted would leave, 64% actually left. Of everyone who left, the model identified only 43.2%. If you called only the customers on the high-risk list, you’d miss even more people who went on to cancel.

## Troubleshooting

| Issue | What to check |
| --- | --- |
| The notebook opens blank | Check that **churn gaurd.ipynb** contains saved cells. If the analysis is open in another editor, save it there before reopening the file. |
| VS Code doesn’t list the environment | Check that the Python and Jupyter extensions are installed. Choose **Select Kernel → Select Another Kernel → Python Environments** and look for **.venv**. |
| A package raises `ModuleNotFoundError` | Activate **.venv**, repeat the install command and check that the notebook uses the same environment. |
| Python says `df_processed` or `model` is undefined | Choose **Run All** and wait for training to finish before running the example cell. |
| The same three customers appear every time | The sample uses `random_state=42`. Change that value in `df_processed.sample(...)` to see a different group. |

## How the model works

| Stage | What happens |
| --- | --- |
| Data generation | NumPy and pandas create 1,000 customer records. Tenure, contract type, support calls, login frequency and feature usage influence the simulated chance of leaving. |
| Exploration | Matplotlib and Seaborn show how churn varies across customer groups. In the example run, customers who left averaged 7.7 months of service, compared with 13.2 months for those who stayed. |
| Feature preparation | The notebook encodes contract types and payment methods, calculates average monthly spend and adds indicators for new customers, frequent support calls, low engagement, high charges and infrequent logins. |
| Training | A stratified split keeps the churn rate similar across 800 training records and 200 test records. The notebook fits `StandardScaler` on the training data and trains `LogisticRegression` on 14 features. |
| Evaluation | The notebook checks predictions against the test labels, plots a confusion matrix and ROC curve, and ranks features by the size of their model coefficients. |
| Prediction | `predict_churn_risk` takes one preprocessed customer record and returns a probability and risk level. |

The three sample predictions come from the full dataset, so they can include customers the model saw during training. Use the 200 held-out test records to judge performance.

## Current limitations and future plans

I wrote the rules that make some fictional customers more likely to leave. The results show how well the model picks up those patterns. I’d like to test it on real subscription data and see how well it predicts cancellations in a later month.

The model missed more than half of the customers who left. I’d like to compare different cutoffs and show how many extra calls it would take to reach each additional customer who might cancel.
