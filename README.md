# Vehicle Insurance Claim Fraud Detection

Built as a group project for our Business Analytics program. The dataset is from Kaggle and covers vehicle insurance claims from 1994–1996.

## What we were trying to solve
Insurance fraud is expensive — staged accidents, fake injuries, exaggerated claims. Insurers lose money, and honest customers end up paying higher premiums. We wanted to see if we could build something that flags suspicious claims before they get paid out, without incorrectly flagging too many legitimate ones.

## Data
15,420 claims, 33 features. Fraud rate is about 6% which made this a classic imbalanced classification problem. Features cover everything from accident area and vehicle type to how recently the policyholder changed their address.

## What we did
- Cleaned and preprocessed the data — encoding, outlier handling, dropped statistically insignificant features using chi-squared test
- Created a new feature tracking how many months passed between the incident and the claim
- Tried four models: Logistic Regression (baseline), SMOTE + Logistic Regression, tuned Random Forest, and CatBoost

## Results

| Model | Precision | Recall | F1 | Accuracy | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.16 | 0.41 | 0.23 | 84.1% | 0.81 |
| SMOTE + Logistic Regression | 0.13 | 0.84 | 0.22 | 65% | — |
| Random Forest (tuned) | 0.26 | 0.26 | 0.25 | 90.4% | 0.88 |
| CatBoost | 0.26 | 0.42 | 0.32 | 89.3% | 0.88 |

CatBoost gave the best balance between catching fraud and not flagging legitimate claims. F1 scores across the board are low (0.23–0.32) — which is expected given the class imbalance — so we recommended using the model as a triage tool rather than an automated decision maker.

## Interesting findings from EDA
- Policyholders who changed address within 6 months of filing had a ~75% fraud rate
- Young drivers (16–25) with luxury vehicles were disproportionately represented in fraud cases
- Claims filed very shortly after policy inception were a strong red flag
- Third party fault attribution correlated strongly with fraudulent claims

## Files
- `Vehicle_Insurance_Fraud_Detection.ipynb` — notebook with full analysis
- `FraudDetection_Presentation.pdf` — slides from our final presentation

## Stack
Python, Pandas, Scikit-learn, CatBoost, imbalanced-learn, Matplotlib, Seaborn
