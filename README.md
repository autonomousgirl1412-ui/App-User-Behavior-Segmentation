# 📊 App User Behavior Segmentation Using Unsupervised Machine Learning

## 📌 Project Overview
Applications generate massive volumes of user activity logs, making it difficult to understand user behavior without predefined labels. This project applies **K-Means Clustering** and **Principal Component Analysis (PCA)** on a dataset of **50,000 app users** to segment them into four actionable behavioral groups—enabling targeted marketing, proactive churn prevention, and personalized user experiences.

##  Project Structure
* `data_cleaning.ipynb` — Loads raw user data, validates data types, removes duplicates, imputes missing values (`rating_given` via median), and exports `01_cleaned_users.csv`.
* `eda_and_feature_engineering.ipynb` — Explores behavioral distributions and correlations, engineers `total_weekly_minutes` and `interaction_intensity`, scales selected features using `StandardScaler`, and saves `02_featured_users.csv` and `02_scaled_features.csv`.
* `clustering_and_profiling.ipynb` — Determines optimal cluster count using the Elbow Method, trains K-Means (`k=4`), evaluates cluster separation via Silhouette Score and 2D PCA visualization, profiles segments, maps business actions, and exports `final_segmented_users.csv`.

##  Identified User Segments & Business Actions

| Cluster | Segment Name | User Count (%) | Key Behavioral Profile | Recommended Business Action |
| :--- | :--- | :--- | :--- | :--- |
| **Cluster 2** | **High Engagement Users** | 8,895 (17.79%) | Highest weekly sessions (9.69), longest duration (26.67 min), ~247 weekly active mins | Loyalty rewards, VIP perks, early feature access & referral bonuses |
| **Cluster 0** | **Moderate Engagement Users** | 15,588 (31.18%) | Most recent logins (8.53 days ago), steady weekly sessions (7.55) | Personalized feature recommendations & habit-building streaks |
| **Cluster 1** | **Occasional Users** | 12,824 (25.65%) | High interaction intensity (32.61) per visit, but infrequent logins (29.34 days) | Targeted re-engagement push notifications & curated content digests |
| **Cluster 3** | **Low Engagement / At-Risk Users** | 12,693 (25.39%) | Longest absence (31.60 days since login), lowest interaction intensity (19.22) | Win-back campaigns, special discount offers & onboarding check-ins |

##  Tech Stack
* **Python 3.12** (`Pandas`, `NumPy`)
* **Machine Learning:** `Scikit-Learn` (`StandardScaler`, `KMeans`, `PCA`, `silhouette_score`)
* **Visualization:** `Matplotlib`, `Seaborn`
