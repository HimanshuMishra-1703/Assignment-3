# Salary Prediction using Polynomial Regression

## Objective
The goal of this project is to estimate an employee's **salary** based
on their **position level**, using **Polynomial Regression** — since
the relationship between position level and salary is non-linear.

## Dataset Link
**Position Salaries Dataset (Kaggle)**
https://www.kaggle.com/datasets/akram24/position-salaries

> **No download needed.** This is the standard 10-row Position Salaries
> dataset, so it is embedded directly in the notebook's code (identical
> to the Kaggle source) instead of relying on a download link.

## Libraries Used
- `pandas` – data loading and manipulation
- `numpy` – numerical operations
- `matplotlib` – data visualization (scatter plot + regression curve)
- `scikit-learn` – preprocessing (`PolynomialFeatures`), model building
  (`LinearRegression`), train/test split, and evaluation metrics (MAE,
  MSE, R² Score)

## Methodology
1. **Data Understanding**
   - Loaded the Position Salaries dataset (Position, Level, Salary).
   - Displayed the first five records, dataset info, and summary statistics.
   - Identified `Level` as the input feature and `Salary` as the target variable.

2. **Data Preprocessing**
   - Checked for missing values (none found).
   - Selected `Level` as the feature and `Salary` as the target.
   - Split the dataset into **80% training** and **20% testing**.

3. **Model Development**
   - Transformed the input feature into polynomial terms using
     `PolynomialFeatures(degree=3)`.
   - Trained a `LinearRegression` model on the transformed (polynomial) features.
   - Predicted salaries on the test set.

4. **Model Evaluation**
   - Evaluated the model using **MAE, MSE, and R² Score**.
   - Plotted the original data as a scatter plot along with the fitted
     polynomial regression curve (`polynomial_regression_curve.png`).
   - Recorded observations on model performance.

5. **Conclusion**
   - Summarized key findings, the difference between Linear and
     Polynomial Regression, and an advantage of Polynomial Regression
     for this dataset.

## Results
| Metric | Score |
|--------|-------|
| MAE    | 70,635.25 |
| MSE    | 6,263,853,282.86 |
| R² Score | 0.8763 |

**Key observations:**
- The degree-3 polynomial regression curve fits the non-linear salary
  growth pattern far better than a straight line would, especially the
  sharp jump in salary at senior position levels.
- With only 10 data points, the 80/20 split leaves a very small test set
  (2 points), so MAE/MSE/R² can vary noticeably depending on which
  points land in the test split — cross-validation would give a more
  stable estimate for such a small dataset.
- Salary increases non-linearly with position level, with the steepest
  increases at the top levels (e.g., C-level, CEO), which a linear
  model would fail to capture.

## Conclusion
This project applied Polynomial Regression (degree 3) to predict
employee salary from position level using the Position Salaries
dataset. Since salary grows non-linearly with level — relatively flat
at lower levels and steeply increasing at senior levels — a simple
Linear Regression model would underfit the data, producing large
errors especially at the extremes. Polynomial Regression addresses
this by transforming the single input feature into higher-degree terms
(Level, Level², Level³) and fitting a linear model on these expanded
features, letting it capture curvature in the data. The key difference
between Linear and Polynomial Regression is that Linear Regression
models a constant rate of change, while Polynomial Regression can model
varying rates of change in the target variable. The main advantage of
Polynomial Regression here is its ability to closely follow the sharp
non-linear salary jumps at higher position levels, resulting in a much
better fit to the underlying salary-level relationship.

## How to Run
```bash
pip install pandas numpy matplotlib scikit-learn jupyter
jupyter notebook Assignment-3.ipynb
```
Just run all cells — the dataset is embedded in the code, so no
download or internet access is required.

## Files in this Repository
- `Assignment-3.ipynb` — full implementation (Tasks 1–5), already
  executed with real outputs (metrics, regression curve plot, etc.)
- `README.md` — this file
