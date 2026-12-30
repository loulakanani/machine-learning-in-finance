# Machine Learning in Finance: Course Exercises & Portfolio

## Repository Overview
This repository contains my weekly coding exercises and data science projects for the **Machine Learning in Finance** course, part of the MPhil in Economics program at the National and Kapodistrian University of Athens (NKUA). 

It serves as a portfolio documenting my progress in applying Python, data analysis techniques, and machine learning algorithms to real-world financial datasets.

## Technologies & Tools
* **Programming Language:** Python
* **Data Manipulation:** Pandas, NumPy
* **Data Visualization:** Matplotlib, Seaborn
* **Environment:** Google Colab / Jupyter Notebooks

## Exercises Directory

Below is the structured list of my weekly projects:

### Week 1: Apple Stock Behavior Analysis
* **File:** [`01_Apple-Stock-Behavior-Python.ipynb`](./01_Apple-Stock-Behavior-Python.ipynb)
* **Data Source:** Financial charting dataset containing Apple stock prices (`AAPL`, 2015–2017).
* **Description:** An exploratory data analysis focusing on Apple's daily lowest price behavior relative to its technical lower Bollinger band. The notebook investigates price movements over time to identify trends, skewness, and volatility clustering during periods of extreme downward pressure.

### Week 2: Demographic Vulnerabilities and Payment Delay Patterns
* **File:** [`02_Demographic_Vulnerabilities_and_Payment_Delay_Patterns.ipynb`](./02_Demographic_Vulnerabilities_and_Payment_Delay_Patterns.ipynb)
* **Data Source:** Anonymized customer dataset containing demographic metrics (e.g., age, income, location) and transaction/billing history.
* **Description:** An exploratory data analysis focusing on identifying core correlations between specific demographic factors and recurring patterns or trends in payment delays.

### Week 3: Credit Risk Analysis and Pipeline Engineering
* **File:** [`03_Credit_Risk_Analysis_and_Pipeline_Engineering.ipynb`](./03_Credit_Risk_Analysis_and_Pipeline_Engineering.ipynb)
* **Data Source:** UCI Credit Card Default Dataset.
* **Description:** An advanced data engineering and analysis project focused on building structured preprocessing pipelines (`ColumnTransformer`, `Pipeline`, `StandardScaler`, `OneHotEncoder`) to prevent data leakage. Additionally, it investigates default behavior in high credit limit outliers, evaluating whether their risk stems from excessive borrowing or liquidity management constraints.

### Week 4: Evaluating Consumer Credit Risk
* **File:** [`04_Evaluating Consumer Credit Risk.ipynb`](./04_Evaluating%20Consumer%20Credit%20Risk.ipynb)
* **Data Source:** Consumer credit risk dataset (50k loan records).
* **Description:** A machine learning and risk modeling project focused on evaluating consumer creditworthiness, feature importance, and predictive classification metrics for loan default risk.

### Week 5: Early Credit Card Default Prediction — Transparent Logistic Baseline
* **File:** [`05_Early_Default_Warning.ipynb`](./05_Early_Default_Warning.ipynb)
* **Data Source:** Credit Card Cardholder Snapshot Dataset ($N = 1,000$ accounts, $20$ engineered features).
* **Description:** An end-to-end, leakage-free credit risk modelling pipeline built to flag active credit cardholders at risk of next-month default for early preventive intervention. The notebook compares Ridge ($L_2$), LASSO ($L_1$), and Elastic Net regularised logistic regressions via 5-fold cross-validation (`Test ROC-AUC = 0.7845`, `Test Log-Loss = 0.4385`), translates coefficients into odds multipliers ($\exp(\beta_j)$), and evaluates cost-sensitive decision thresholds ($c = 0.20$ vs. $c = 0.50$) to balance false alarms against unflagged credit losses.

### Week 6: Interpretability vs. Operational Granularity in Credit Review Routing
* **File:** [`06_Interpretability_vs_Operational_Granularity.ipynb`](./06_Interpretability_vs_Operational_Granularity.ipynb)
* **Data Source:** UCI Credit Card Default Snapshot ($N = 30,000$ accounts; stratified into $18,000$ Fit, $6,000$ Validation, and $6,000$ Test accounts with $3$ ordered feature bands).
* **Description:** A cost-sensitive credit risk routing study comparing an interpretable depth-2 Decision Tree against a $220$-tree Random Forest ensemble under a strict $15\%$ manual review capacity cap and asymmetric error costs ($\text{Cost} = \text{FP} + 5\text{FN}$). The notebook covers fit-only split impurity diagnostics, custom Weight of Evidence (WoE) and Information Value (IV) feature evidence ($\text{IV} = 0.0646$), deterministic validation threshold freezing, and test-set calibration and queue-utilization evaluation ($\text{Test ROC-AUC} = 0.7519$, $\text{Test Cost} = 4,186$ vs. $4,637$), concluding with an executive Credit-Committee Memorandum.

### Week 7: Controlled Complexity in Credit-Risk Boosting — Does Tree Depth Improve PD Calibration?
* **File:** [`07_Controlled_Complexity_in_Credit_Risk_Boosting.ipynb`](07_Controlled_Complexity_in_Credit_Risk_Boosting.ipynb)
* **Data Source:** UCI Credit Card Default Snapshot ($N = 30,000$ accounts; stratified into $18,000$ Fit, $6,000$ Validation, and $6,000$ Test accounts with 4 pre-snapshot numeric features: `sep_status`, `limit_ntd`, `sep_bill_ntd`, and `bill_to_limit`).
* **Description:** A controlled hyperparameter study in `XGBoost` (`binary:logistic`, histogram search, shared early stopping at 22 rounds) isolating the effect of `max_depth` ($\{2, 3, 5\}$) on out-of-sample Probability of Default (PD) calibration measured by validation binary log loss. The notebook also includes a hand-verified Newton logistic toy-split arithmetic and Hessian support admissibility check (`min_child_weight = 1.3`), a published test-slice replication table (Log Loss and ROC-AUC), and an Out-of-Time (OOT) longitudinal validation and calibration-drift proposal for live portfolio deployment.

### Week 8: Fair Model Comparison in Credit-Risk PD Forecasting
* **File:** [`08_Fair_Model_Comparison_in_Credit_Risk_PD_Forecasting.ipynb`](./08_Fair_Model_Comparison_in_Credit_Risk_PD_Forecasting.ipynb)
* **Data Source:** UCI Credit Card Default Snapshot ($N = 30,000$ accounts; stratified across $5 \times 5$ repeated cross-validation splits with $24,000$ train and $6,000$ test accounts per split using 4 pre-snapshot numeric features: `sep_status`, `limit_ntd`, `sep_bill_ntd`, and `bill_to_limit`).
* **Description:** A dependence-aware exploratory model-comparison study benchmarking a `HistGradientBoostingClassifier` challenger against three linear/discriminant baselines (`L2 Logistic Regression`, `Calibrated Linear SVM`, and `Shrinkage LDA`) with nested 3-fold `GridSearchCV` hyperparameter tuning fitted strictly inside each outer training fold. Performance is evaluated via binary Log Loss (mean `0.43812` vs. `0.47117`–`0.47196`), ROC-AUC (`0.76293`), Average Precision (`0.53439`), and Brier score (`0.13758`). Using Nadeau & Bengio variance-corrected standard errors, step-down Holm adjustments across all $m = 6$ pairwise contrasts ($p_{\text{holm}} < 0.0001$), and simultaneous $95\%$ Bonferroni confidence intervals ($+0.0276$ to $+0.0392$), the study confirms that the challenger exceeds the pre-specified practical margin ($\Delta_{\text{prac}} = +0.002$) across all baselines, concluding with a forest plot (`model_comparison.png`) and MRM deployment recommendations.

### Week 9: Diagnosing Credit Risk Drift & Evaluating Value-Based Lending Policies

* **File:** [`09_Diagnosing_Credit_Risk_Drift_...ipynb`](./09_Diagnosing_Credit_Risk_Drift.ipynb)
* **Data Source:** Synthetic Monthly Retail Credit Portfolio (`synthetic_monthly_credit.csv`, $N = 36,000$ applications from Jan 2022–Dec 2024, 1,000/month, 3-month default horizon; 3,000 pending Oct–Dec 2024 labels strictly excluded from outcome metrics).
* **Description:** An end-to-end credit model monitoring and financial policy evaluation study diagnosing a November 2023 default spike. Using Dec 2022–Mar 2023 as the frozen reference ($n = 4,000$), fixed-bin utilization PSI remains stable across Jul–Oct 2023 ($0.1093$) and Nov 2023–Mar 2024 ($0.1217$), while Kitagawa decomposition attributes 100% ($+10.08$ pp, from $11.40\%$ to $21.48\%$) of the bad-rate surge to within-segment risk deterioration ($0.00$ pp mix effect). Fitting a June log-odds intercept recalibration ($a = +0.7497$) on mature Nov 2023–Mar 2024 labels improves Jul–Sep 2024 holdout ($N = 3,000$) O/E from $1.6661$ to $0.9896$ and Brier score from $0.1483$ to $0.1395$ while preserving ROC AUC ($0.7567$). At a strict 50% monthly approval quota (500/month; 1,500 total), Highest Expected Value (Recalibrated) outperforms Lowest Frozen PD by $+€83,007.43$ ($€225,154.37$ vs. $€142,146.94$, or $€75.05$ vs. $€47.38$ per eligible applicant) with $€953,555.79$ lower EAD. Under a $+15\%$ loss severity stress test, the value rule remains resilient at $€127,364.53$ ($m^* = 1.3454$) versus $€24,878.99$ ($m^* = 1.1818$), concluding with a pilot recommendation and reject-inference validation plan.

### Week 10: Explainable AI for Credit Decisions — Local SHAP, Policy Routing & Counterfactual Analysis

* **File:** [`10_Explainable_AI_for_Credit_Decisions.ipynb`](./10_Explainable_AI_for_Credit_Decisions.ipynb)
* **Data Source:** Fictional personal loan applications (`N01` and `N02`) evaluated against a single-profile reference (`D01`) and a four-donor reference set (`D01`–`D04`) using a fixed 12-month Probability of Default (PD) rule ($r(u,l) = 2 + 2u + l + 3ul$ in %) and a $7\%$ manual-review routing threshold.
* **Description:** An explainable credit-decision notebook computing exact two-feature Shapley attributions in both percentage points and euros, evaluating operational policy routing versus contract-level expected net value ($V(p) = (1-p)G - pL$) and break-even PD ($p^* = \frac{G}{G+L}$), and testing feasible counterfactual balance payments (€0–€200 in €50 increments) for `N01`. The analysis demonstrates that while `N01` ($8.0\%$ PD) triggers Manual Review, it yields a positive expected net value ($+€108.00$ vs. $20.0\%$ break-even PD), whereas `N02` ($4.0\%$ PD) proceeds to Ordinary Checks but generates a negative expected net value ($-€6.00$ vs. $3.75\%$ break-even PD) due to steep default loss exposure (€2,310). Finally, the counterfactual audit identifies a €200 balance paydown as the minimum step shifting `N01` below the $60\%$ high-utilization band ($3.0\%$ PD, Ordinary Checks), concluding with a short review note distinguishing mechanical score sensitivity from causal default-risk reduction.

### Week 11: Credit Model Validation & Monitoring — Independent Audit, Calibration & Policy Replay

* **File:** [`11_Credit_Model_Validation_&_Monitoring.ipynb`](./11_Credit_Model_Validation_%26_Monitoring.ipynb)
* **Data Source:** Synthetic retail credit monitoring dataset (`credit_monitoring.csv`, $N = 16,000$ scored applications, $6,468$ booked loans, and $3,152$ mature 12-month booked loans as of July 2026, with unmatured and declined outcomes strictly excluded).
* **Description:** An independent model validation and governance study auditing production decision `APP-41044` (verifying an identical $11.80\%$ PD across live and replay pipelines while demonstrating via a constructed rank-$620$ queue test that a stale $650$-slot quota vs. the repaired $600$-slot rule flips approval). Using an April–May 2025 intercept-only log-odds recalibration ($a = +0.222237$, $N = 875$) selected via June 2025 log loss improvement ($0.314183$ to $0.308856$, $N = 425$), out-of-sample evaluation on mature July 2025 booked loans ($N = 483$, $49$ observed defaults) across three fixed original-PD bands shows improved alignment in lower tiers ($<4\%$: $3.20 \rightarrow 3.96$ vs. $4$ observed, $3.36\%$, $95\%$ Wilson CI $[1.31\%, 8.32\%]$; $4\%\text{ to }<8\%$: $12.31 \rightarrow 15.14$ vs. $18$ observed, $8.74\%$, CI $[5.60\%, 13.39\%]$) but persistent underprediction in the $8\%\text{–}12\%$ band ($15.60 \rightarrow 19.02$ vs. $27$ observed, $17.09\%$, CI $[12.02\%, 23.72\%]$). Replaying a stricter $11.5\%$ PD cap ($\max 600$ slots ranked by `ev_eur`) across all $1,000$ July applications cuts selected volume from $467$ to $385$ loans ($385$ overlap, $82$ removed), while stressing the fixed $483$-loan July book at $1.40\times$ PD and $62\%$ LGD reduces expected net value by $€170,232.55$ (from $€347,162.25$ to $€176,929.70$: $-€81,383.10$ frequency shock and $-€88,849.44$ severity shock), concluding with an executive validation memo recommending immediate engineering fixes and parallel shadow-mode monitoring.

