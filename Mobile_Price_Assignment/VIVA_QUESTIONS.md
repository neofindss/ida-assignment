# Viva Questions — Mobile Price Prediction Assignment

**Course:** Introduction to Data Science (S2-25 / CCZG532 / CSIZG532)

---

## Table of Contents

1. [Dataset & Problem Understanding](#1-dataset--problem-understanding)
2. [Data Pipeline & Engineering](#2-data-pipeline--engineering)
3. [Exploratory Data Analysis (EDA)](#3-exploratory-data-analysis-eda)
4. [Data Preprocessing & Cleaning](#4-data-preprocessing--cleaning)
5. [Feature Engineering & Selection](#5-feature-engineering--selection)
6. [Model Building](#6-model-building)
7. [Model Evaluation](#7-model-evaluation)
8. [Overfitting, Underfitting & Generalization](#8-overfitting-underfitting--generalization)
9. [Model Deployment (Streamlit)](#9-model-deployment-streamlit)
10. [Theoretical & Conceptual](#10-theoretical--conceptual)

---

## 1. Dataset & Problem Understanding

### Q1. What type of machine learning problem is this?

**Answer:** This is a **supervised multi-class classification** problem. The target variable `price_range` has four discrete classes (0, 1, 2, 3) representing Low, Medium, High, and Premium cost categories.

**Justification:** The target is categorical with more than two classes, making it multi-class. It is supervised because we have labeled training data with known `price_range` values.

---

### Q2. How many features and samples are in the training dataset?

**Answer:** The training dataset has **2000 samples** and **22 columns** (21 features + 1 target). After dropping the `id` column, we use **20 features** for modeling.

---

### Q3. What does the `price_range` column represent? Why is it the target?

**Answer:** `price_range` is an integer (0–3) representing the cost segment of the phone. It is the variable we want to predict — given a phone's specifications, classify which price bracket it belongs to.

---

### Q4. Why did you drop the `id` column?

**Answer:** The `id` column is a unique row identifier with no predictive power. Including it would introduce noise and potentially cause the model to memorize row indices instead of learning meaningful patterns.

---

### Q5. Is this dataset balanced or imbalanced?

**Answer:** The dataset is **perfectly balanced** — each of the four classes has approximately 500 samples (500 × 4 = 2000). This means we do not need techniques like SMOTE, oversampling, or class weighting.

**Justification:** Balanced classes mean accuracy is a reliable metric and the model won't be biased toward any particular class.

---

## 2. Data Pipeline & Engineering

### Q6. Describe the data pipeline used in this project.

**Answer:**
1. **Data Extraction** — Read `train.csv` using `pd.read_csv()`
2. **Data Ingestion** — Load into a Pandas DataFrame
3. **Data Cleaning** — Check for missing values and duplicates
4. **EDA** — Visualize distributions, class balance, and correlations
5. **Data Wrangling** — Separate features (X) and target (y)
6. **Encoding** — Convert categorical columns to numeric (binary: Yes/No → 1/0; ordinal: Low/Med/High → 0/1/2)
7. **Transformation** — Apply StandardScaler to normalize feature scales
8. **Train-Test Split** — 80/20 split with `random_state=42`
9. **Model Training** — Fit Random Forest and SVM
10. **Serialization** — Save model and scaler as `.pkl` files using joblib

---

### Q7. What is data versioning and why is it mentioned in the pipeline?

**Answer:** Data versioning tracks different states of the dataset through the pipeline — e.g., the original raw `df` vs. the cleaned `df_clean` vs. the scaled `X_scaled_df`. This ensures reproducibility and lets you trace back to any intermediate stage if something goes wrong.

---

### Q8. Why do you serialize the model and scaler separately?

**Answer:** The scaler learned the mean and standard deviation from the training data. At inference time (in the Streamlit app), we must apply the **exact same transformation** to new inputs. Saving the scaler ensures consistency. Saving the model avoids retraining on every prediction.

---

## 3. Exploratory Data Analysis (EDA)

### Q9. What visualizations did you create and what did they reveal?

**Answer:** Four visualizations were created:
1. **Count plot of `price_range`** — Showed perfectly balanced classes (~500 each)
2. **Histogram of `battery_power`** — Roughly uniform distribution across 500–2000 mAh
3. **Box plot of `ram` vs `price_range`** — Clear separation: higher RAM → higher price range. This is the strongest predictor.
4. **Correlation heatmap** — Revealed `ram` has the highest correlation with `price_range`; most other features have weak-to-moderate correlations.

---

### Q10. Which feature has the strongest correlation with the target?

**Answer:** **`ram`** (Random Access Memory) has the strongest positive correlation with `price_range`. This makes intuitive sense — premium phones typically have significantly more RAM.

**Justification:** The box plot shows nearly non-overlapping interquartile ranges for RAM across the four price classes, and the heatmap confirms a high correlation coefficient.

---

### Q11. Why did you use `df.select_dtypes(include='number').corr()` instead of `df.corr()`?

**Answer:** The dataset contains non-numeric columns (`blue`, `dual_sim`, `mobile_wt`, `touch_screen`, `wifi` with string values like "Yes"/"No"/"Low"/"Med"/"High"). Calling `df.corr()` on these raises a `ValueError: could not convert string to float`. Using `select_dtypes(include='number')` filters to only numeric columns before computing the correlation matrix.

---

### Q12. What does a correlation heatmap tell you? What are its limitations?

**Answer:** A heatmap visualizes pairwise **linear** (Pearson) correlations between features. Values range from -1 to +1.

**Limitations:**
- Only captures **linear** relationships — non-linear patterns are invisible
- Doesn't imply causation
- Can be misleading with binary/ordinal features
- Doesn't account for multicollinearity (a group of weakly-correlated features may jointly be strong predictors)

---

## 4. Data Preprocessing & Cleaning

### Q13. Were there any missing values? How would you handle them if there were?

**Answer:** No, the dataset has **0 missing values**. If there were missing values:
- **Numerical columns:** Impute with mean or median (median is robust to outliers)
- **Categorical columns:** Impute with mode or create a "Missing" category
- Could also use `sklearn.impute.SimpleImputer` or `KNNImputer`

---

### Q14. How did you encode the categorical columns?

**Answer:**
- **Binary columns** (`blue`, `dual_sim`, `touch_screen`, `wifi`): Mapped Yes → 1, No → 0 (label encoding). Since these are binary, label encoding is equivalent to one-hot encoding.
- **Ordinal column** (`mobile_wt`): Mapped Low → 0, Med → 1, High → 2. This preserves the natural ordering.

**Justification:** Label encoding for binary features is lossless. Ordinal encoding for `mobile_wt` preserves the inherent order (Low < Med < High), which one-hot encoding would destroy.

---

### Q15. What is StandardScaler and why did you use it?

**Answer:** `StandardScaler` transforms each feature to have **mean = 0** and **standard deviation = 1** using the formula:

$$z = \frac{x - \mu}{\sigma}$$

**Why:** SVM with a linear kernel is **distance-based** — it relies on the magnitude of feature values. Without scaling, a feature like `ram` (range: 256–4000) would dominate over `m_dep` (range: 0.1–1.0). Standardization puts all features on equal footing.

---

### Q16. What is the difference between `fit_transform()` and `transform()`?

**Answer:**
- **`fit_transform(X_train)`** — Computes mean and std from the data, **then** transforms it. Used only on training data.
- **`transform(X_test)`** — Applies the **already-learned** mean and std to new data. Used on test/production data.

**Critical Rule:** Never use `fit_transform()` on test data. This would cause **data leakage** — the test set's statistics would influence the transformation, giving an overly optimistic evaluation.

---

### Q17. What is data leakage and how did you avoid it?

**Answer:** Data leakage occurs when information from the test set "leaks" into the training process, leading to artificially inflated performance.

**How we avoided it:**
1. Split data **before** any transformation
2. `fit_transform()` only on training data
3. `transform()` (not `fit_transform()`) on test data and Streamlit inputs

---

## 5. Feature Engineering & Selection

### Q18. Did you perform any feature selection? Why or why not?

**Answer:** Explicit feature selection was not performed because:
1. With only 20 features, dimensionality is manageable
2. SVM with a linear kernel inherently performs soft feature selection via its weight vector
3. The model achieved ~96% accuracy without removal, suggesting no features are harmful

If needed, we could use `rf_model.feature_importances_` to rank and remove low-importance features.

---

### Q19. How would you identify the most important features?

**Answer:**
- **Random Forest:** Use `rf_model.feature_importances_` — it measures how much each feature reduces impurity across all trees.
- **SVM:** Examine the magnitude of `svm_model.coef_` — larger absolute weights indicate more influential features.
- **General:** Permutation importance, recursive feature elimination (RFE), or correlation analysis.

---

## 6. Model Building

### Q20. Why did you choose Random Forest and SVM?

**Answer:**
1. **Random Forest** — An ensemble of decision trees. Handles non-linear relationships, feature interactions, and is robust to noise. Good baseline for tabular data.
2. **SVM (Linear Kernel)** — Finds the optimal hyperplane that maximizes the margin between classes. Effective when features have clear linear boundaries after scaling, which is common for spec-based classification.

---

### Q21. What is a Random Forest? How does it work?

**Answer:** Random Forest is an **ensemble** method that:
1. Creates `n_estimators` (100 in our case) decision trees
2. Each tree is trained on a **random bootstrap sample** of the data
3. At each split, a **random subset of features** is considered
4. Final prediction is by **majority vote** across all trees

**Advantages:** Reduces overfitting (vs. single tree), handles non-linearity, provides feature importance.

---

### Q22. What is SVM? Explain the concept of a hyperplane and margin.

**Answer:** SVM finds a **hyperplane** (decision boundary) that separates classes with the **maximum margin** (distance between the hyperplane and the nearest data points from each class).

- **Hyperplane:** In 2D it's a line, in 3D a plane, in higher dimensions a hyperplane.
- **Support Vectors:** The data points closest to the hyperplane — they "support" and define its position.
- **Margin:** The gap between the hyperplane and support vectors. Maximizing this improves generalization.

For multi-class (4 classes here), sklearn uses **one-vs-one** strategy by default, training $\binom{4}{2} = 6$ binary classifiers.

---

### Q23. What does `kernel='linear'` mean? When would you use other kernels?

**Answer:** A **linear kernel** computes the dot product $K(x_i, x_j) = x_i \cdot x_j$. It assumes classes are linearly separable after scaling.

Other kernels:
- **RBF (Radial Basis Function):** For non-linear boundaries. Most commonly used.
- **Polynomial:** For polynomial decision boundaries.

We chose linear because the scaled mobile specs provide enough linear separability (~96% accuracy confirms this).

---

### Q24. What does `C=1.0` control in SVM?

**Answer:** `C` is the **regularization parameter** controlling the trade-off between:
- **Large C** → Smaller margin, fewer misclassifications (risk of overfitting)
- **Small C** → Larger margin, more misclassifications allowed (risk of underfitting)

`C=1.0` is the default and provides a balanced trade-off. We could tune it using Grid Search or Cross-Validation.

---

### Q25. What does `random_state=42` do?

**Answer:** It sets a **seed for the random number generator**, ensuring reproducibility. Every time the code runs, the train-test split, tree randomization, etc., produce identical results. The value 42 is arbitrary — any integer works.

---

### Q26. What is the train-test split ratio and why?

**Answer:** **80% training / 20% testing** (`test_size=0.2`). This is a standard split that provides enough data for training (1600 samples) while retaining a meaningful evaluation set (400 samples). With 2000 total samples, this is a reasonable balance.

---

## 7. Model Evaluation

### Q27. What metrics did you use to evaluate the models?

**Answer:**
1. **Accuracy** — Overall fraction of correct predictions
2. **Precision** — Of all predicted class X, how many were actually class X?
3. **Recall** — Of all actual class X, how many were predicted as class X?
4. **F1-Score** — Harmonic mean of precision and recall
5. **Confusion Matrix** — Visual breakdown of predictions vs. actual classes

---

### Q28. What is the difference between precision and recall?

**Answer:**
- **Precision** = $\frac{TP}{TP + FP}$ — "Of all I predicted positive, how many are correct?" (penalizes false positives)
- **Recall** = $\frac{TP}{TP + FN}$ — "Of all actual positives, how many did I catch?" (penalizes false negatives)

**Example:** If precision for class 3 (Premium) is 1.00, it means every phone predicted as Premium actually was Premium. If recall is 0.97, it means 97% of actual Premium phones were correctly identified.

---

### Q29. Why is accuracy a reliable metric here?

**Answer:** Because the dataset is **perfectly balanced** (~500 samples per class). In imbalanced datasets, accuracy can be misleading (e.g., predicting the majority class always gives high accuracy). With balanced classes, accuracy is a fair aggregate measure.

---

### Q30. How do you read a confusion matrix?

**Answer:** It's an N×N grid (4×4 here) where:
- **Rows** = Actual classes
- **Columns** = Predicted classes
- **Diagonal** = Correct predictions
- **Off-diagonal** = Errors

Ideally, all values should be concentrated on the diagonal. The SVM confusion matrix shows this pattern with very few off-diagonal entries.

---

### Q31. What were the final accuracy scores?

**Answer:**
| Model | Accuracy |
|-------|----------|
| Random Forest | ~87.5% |
| SVM (Linear) | **~96.25%** |

SVM was chosen as the best model for deployment.

---

## 8. Overfitting, Underfitting & Generalization

### Q32. How do you determine if a model is overfitting or underfitting?

**Answer:**
- **Overfitting:** High training accuracy but significantly lower test accuracy. The model memorized the training data.
- **Underfitting:** Low accuracy on both training and test sets. The model is too simple.
- **Good fit:** High accuracy on both, with a small gap between them.

---

### Q33. Is the SVM model overfitting?

**Answer:** No. The SVM achieves ~96% on the unseen test split, which is consistent with its training performance. This indicates it generalizes well and is **"just right."**

**If it were overfitting,** we would:
- Reduce `C` (increase regularization)
- Use fewer features
- Add cross-validation

---

### Q34. What is cross-validation and why didn't you use it?

**Answer:** Cross-validation (e.g., k-fold) splits the data into k subsets, trains on k-1 and validates on 1, rotating k times. It gives a more robust estimate of performance.

We used a simple hold-out split (80/20) for simplicity. For a more rigorous evaluation, 5-fold or 10-fold cross-validation would be preferred. The high accuracy (96%) with a simple split suggests stability, but cross-validation would confirm this.

---

## 9. Model Deployment (Streamlit)

### Q35. What is Streamlit and why was it chosen?

**Answer:** Streamlit is an open-source Python framework for building interactive web applications with minimal code. It was chosen because:
- Pure Python — no HTML/CSS/JS required
- Rapid prototyping for ML demos
- Built-in widgets (sliders, inputs, checkboxes) that map naturally to feature inputs
- Auto-reloads on file save

---

### Q36. How does the Streamlit app make predictions?

**Answer:**
1. Loads the saved `best_mobile_price_model.pkl` and `feature_scaler.pkl` using joblib
2. Collects 20 feature values from the user via form widgets
3. Wraps them in a `pd.DataFrame` with **correct feature names** (matching training)
4. Applies `scaler.transform()` (NOT `fit_transform()`)
5. Calls `model.predict()` on the scaled data
6. Maps the numeric prediction (0–3) to a human-readable label

---

### Q37. Why must the feature order in the app match the training order?

**Answer:** Scikit-learn models are **positional** — they associate each column index with a specific feature's learned weight. If you swap the order (e.g., put `ram` where `battery_power` should be), the model applies the wrong weights and produces incorrect predictions.

---

### Q38. Why did you use `@st.cache_resource` when loading the model?

**Answer:** Without caching, the model and scaler would be loaded from disk **every time the user interacts** with any widget (Streamlit reruns the script on every interaction). `@st.cache_resource` loads them once and reuses the cached objects, improving performance.

---

### Q39. Why did the app initially always predict "Low Cost"?

**Answer:** The `mobile_wt` feature was encoded as ordinal (0/1/2) during training, but the app was sending raw gram values (e.g., 140). The scaler would scale 140 to an extreme z-score (since it expected 0–2), overwhelming other features and pushing every prediction toward class 0.

**Fix:** Changed the app to use a dropdown (Low/Med/High → 0/1/2) matching the training encoding.

---

## 10. Theoretical & Conceptual

### Q40. What is the bias-variance trade-off?

**Answer:**
- **Bias:** Error from oversimplifying the model. High bias = underfitting.
- **Variance:** Error from being too sensitive to training data. High variance = overfitting.
- **Trade-off:** Reducing bias typically increases variance and vice versa. The goal is to find the sweet spot.

**In this project:** SVM with C=1.0 balances bias and variance well (96% accuracy without overfitting).

---

### Q41. Why is scaling important for SVM but less so for Random Forest?

**Answer:**
- **SVM** computes distances/dot products between feature vectors. Unscaled features with large ranges (e.g., `ram`: 256–4000) would dominate over small-range features (e.g., `m_dep`: 0.1–1.0), regardless of their actual predictive importance.
- **Random Forest** makes splits based on feature **thresholds**, not distances. Scaling doesn't change the ordering of values within a feature, so splits remain the same. RF is **scale-invariant**.

---

### Q42. What is the curse of dimensionality?

**Answer:** As the number of features increases, the feature space becomes exponentially larger. Data points become sparse, distances between them become similar, and models need exponentially more data to learn meaningful patterns.

**In this project:** With only 20 features and 2000 samples, we're not affected. But if we had hundreds of features, dimensionality reduction (PCA, feature selection) would be necessary.

---

### Q43. What is one-hot encoding vs. label encoding? When do you use each?

**Answer:**
- **Label encoding:** Assigns integers (0, 1, 2...) to categories. Implies ordering. Use for **ordinal** data (Low < Med < High).
- **One-hot encoding:** Creates a binary column for each category. No implied ordering. Use for **nominal** data (Red, Blue, Green — no order).

**In this project:** We used label encoding for binary (Yes/No → 0/1, which is mathematically equivalent to one-hot for 2 categories) and ordinal encoding for `mobile_wt`.

---

### Q44. Could you use a neural network for this problem? Would it be better?

**Answer:** Yes, a neural network (e.g., a simple feedforward MLP) could be used. However, for this dataset (2000 samples, 20 features, tabular data):
- SVM already achieves 96%, leaving little room for improvement
- Neural networks require more data and hyperparameter tuning
- They are harder to interpret
- Risk of overfitting on small datasets

**Verdict:** A neural network would likely not outperform SVM here and would add unnecessary complexity.

---

### Q45. What would you do differently if the dataset were imbalanced?

**Answer:**
1. **Resampling:** SMOTE (Synthetic Minority Oversampling) or random undersampling
2. **Class weights:** Set `class_weight='balanced'` in SVM/RF to penalize misclassification of minority classes more
3. **Metrics:** Use F1-score, precision-recall curves, or AUC-ROC instead of accuracy
4. **Stratified split:** Ensure train/test sets maintain the same class proportions (use `stratify=y` in `train_test_split`)

---

### Q46. What is joblib and why use it over pickle?

**Answer:** Joblib is a serialization library optimized for Python objects containing large NumPy arrays (like scikit-learn models). Compared to pickle:
- Faster for large array objects
- More efficient compression
- Standard practice in the scikit-learn ecosystem

---

### Q47. How would you improve the model's accuracy further?

**Answer:**
1. **Hyperparameter tuning** — Grid Search or Randomized Search over SVM's `C` and `kernel` parameters
2. **Cross-validation** — k-fold CV for robust evaluation
3. **Feature engineering** — Create interaction features (e.g., `px_height × px_width` = total pixels)
4. **Ensemble methods** — Voting classifier combining RF + SVM + Gradient Boosting
5. **More data** — If available, more training samples always help

---

### Q48. What is the difference between `predict()` and `predict_proba()`?

**Answer:**
- **`predict()`** — Returns the final class label (e.g., 0, 1, 2, or 3)
- **`predict_proba()`** — Returns probability estimates for each class (e.g., [0.05, 0.10, 0.80, 0.05])

Note: Default `SVC` does not support `predict_proba()`. To enable it, set `probability=True` in the constructor (this uses Platt scaling internally and adds training time).

---

### Q49. Explain the end-to-end flow from raw data to a user seeing a prediction.

**Answer:**
1. Raw `train.csv` is loaded and explored
2. Categorical columns are encoded to numbers
3. Features are standardized with `StandardScaler`
4. Data is split 80/20 for training/testing
5. Two models are trained (Random Forest + SVM)
6. Models are evaluated; SVM is selected (96% accuracy)
7. SVM model and scaler are saved as `.pkl` files
8. User opens the Streamlit app at `localhost:8501`
9. User fills in phone specs via the UI
10. App creates a DataFrame, scales it with the saved scaler, and predicts with the saved model
11. Predicted price range (Low/Medium/High/Premium) is displayed

---

### Q50. If you had to present this project to a non-technical stakeholder, how would you explain it?

**Answer:** "We built a system that can predict how expensive a mobile phone is based on its specifications — things like RAM, battery, camera quality, and screen size. We analyzed 2000 phones, found that RAM is the single most important factor in price, and trained a mathematical model that correctly predicts the price category 96% of the time. We also built a simple web interface where anyone can enter phone specs and instantly get a price prediction."

---

*Prepared for viva/oral examination. All answers reference the actual implementation in this repository.*
