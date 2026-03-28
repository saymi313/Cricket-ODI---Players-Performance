# Cricket ODI - Players Performance Clustering Analysis

This project performs clustering analysis on One Day International (ODI) cricket player statistics. Using K-Means and Hierarchical Clustering, it identifies distinct player archetypes based on performance tiers.

## Project Structure
- `analysis.py`: Main Python script for data cleaning, preprocessing, and clustering.
- `ODI_data.csv`: Source dataset containing historical ODI stats.
- `visualization/`: Directory containing diagnostic and result plots (Elbow method, Silhouette scores, Scatter plots, Dendrograms).
- `ODI_data_kmeans.csv`: Clustered dataset output.

## Key Features
- **Data Preprocessing:** Robust handling of missing values and non-numeric characters (`*`, `-`).
- **Standardization:** Feature scaling using `StandardScaler` for unbiased clustering.
- **K-Means Clustering:** Optimal $k$ detection using Elbow and Silhouette methods.
- **Hierarchical Clustering:** Agglomerative (Ward linkage) and Divisive (Bisecting K-Means) analysis.

## Prerequisites
Ensure you have the following Python libraries installed:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy
```

## How to Run
1. Clone the repository.
2. Run the analysis script:
   ```bash
   python analysis.py
   ```
3. View results in the `visualization/` folder and `ODI_data_kmeans.csv`.

## Results Summary
The analysis identified 4 primary player clusters:
1. **Legendary Batsmen:** High runs, high average, prolific century scorers.
2. **Consistent Performers:** Solid middle-order or all-rounders.
3. **Specialized/Developing Players:** Moderate contributors or those with fewer matches.
4. **Tail-enders:** Specialist bowlers with low batting statistics.
