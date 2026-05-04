# Customer Segmentation Machine Learning Project

This project converts the customer segmentation data into a syllabus-aligned Machine Learning project. It uses the cleaned customer, transaction, RFM, and address data to build easy-to-understand examples of regression, classification, clustering, feature selection, cross validation, hyperparameter tuning, and dimensionality reduction.

## Main File

- `ml_customer_segmentation_syllabus.py` - complete runnable ML project.
- `ml_plots/` - generated charts after running the script.

Run:

```bash
python ml_customer_segmentation_syllabus.py
```

## Dataset Used

- `Customer_Trans_RFM_Analysis.csv`
- `CustomerDemographic_Cleaned.csv`
- `CustomerAddress_Cleaned.csv`
- `NewCustomerList_Cleaned.csv`

The model file mainly uses `Customer_Trans_RFM_Analysis.csv` and `CustomerAddress_Cleaned.csv`, then aggregates transaction rows into one customer-level table.

## Syllabus Topic Mapping

| Lecture Topic | Project Section |
| --- | --- |
| Basic ML terminology and types of learning | Supervised regression/classification and unsupervised clustering are shown with the same customer data. |
| Python, NumPy, Pandas, Matplotlib | Data loading, cleaning, aggregation, plotting, and summaries. |
| Linear Regression | Predicts customer monetary value from customer behavior and profile features. |
| Best line, MSE, RMSE, assumptions | Actual vs predicted plot and RMSE/R2 model table. |
| Multiple Linear Regression | Uses multiple numeric and categorical features together. |
| Polynomial Regression | Shows frequency vs monetary value with a degree-2 regression curve. |
| Gradient Descent concept | Logistic Regression and regularized models use optimization internally. |
| Classification metrics | Confusion matrix, precision, recall, F1-score, and accuracy. |
| Logistic Regression | Predicts whether a customer is high value. |
| Feature Selection | SelectKBest ANOVA feature score plot. |
| Bias-Variance Tradeoff | KNN neighbors plot comparing training and cross-validation accuracy. |
| Regularization | Ridge vs Lasso coefficient comparison plot. |
| K-Fold Cross Validation | `cross_val_score` is used for regression and classification. |
| Grid Search and Random Search | Logistic Regression GridSearchCV and RandomForest RandomizedSearchCV. |
| KNN Classification and Regression | KNN classifier and KNN regressor are included. |
| Overfitting vs Underfitting | KNN bias-variance plot. |
| Imbalanced Dataset | Class balance plot plus oversampling, downsampling, and class weighting summary. |
| Categorical and Missing Values | `SimpleImputer`, `OneHotEncoder`, and `ColumnTransformer`. |
| Feature Importance | Random Forest feature importance plot. |
| Collinearity | Correlation heatmap. |
| PCA, SVD, t-SNE | PCA cluster plot, SVD variance summary, and t-SNE cluster plot. |
| K-Means and Elbow Method | Elbow curve and customer cluster visualization. |
| SVM, Decision Tree, Random Forest | Included in classification model comparison. |

## Generated Graphs

After running the script, these beginner-friendly plots are created:

- Customer segment distribution
- Recency vs monetary value scatter plot
- Correlation heatmap
- Linear Regression actual vs predicted plot
- Polynomial Regression curve
- Logistic Regression confusion matrix
- Classification metric comparison
- KNN bias-variance tradeoff
- Feature selection scores
- Random Forest feature importance
- Class balance plot
- Ridge vs Lasso coefficient plot
- K-Means elbow curve
- PCA customer segment plot
- t-SNE customer segment plot

## Topics Removed From Main Story

The project no longer centers the README around Tableau dashboarding or generic business-only RFM reporting. RFM is still used as useful customer behavior input, but the main focus is now Machine Learning concepts from the provided syllabus.
