import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, BisectingKMeans
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
import os

# Load dataset
df = pd.read_csv('ODI_data.csv')

# --- Data Preprocessing ---
# Remove Unnamed columns
df = df.drop(columns=[col for col in df.columns if 'Unnamed' in col])
# First column seems to be index, but let's check
if df.columns[0] == '':
    df = df.iloc[:, 1:]

# Clean 'HS' (Highest Score) - remove '*' and handle '-'
df['HS'] = df['HS'].astype(str).str.replace('*', '', regex=False)
df['HS'] = pd.to_numeric(df['HS'], errors='coerce').fillna(0).astype(int)

# Clean 'Ave' (Average) - handle '-'
df['Ave'] = pd.to_numeric(df['Ave'], errors='coerce').fillna(0)

# Clean 'SR' (Strike Rate) - handle '-'
df['SR'] = pd.to_numeric(df['SR'], errors='coerce').fillna(0)

# Clean other columns just in case
for col in ['Mat', 'Inns', 'NO', 'Runs', 'BF', '100', '50', '0']:
    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)

# Select numeric features for clustering
numeric_features = ['Mat', 'Inns', 'NO', 'Runs', 'HS', 'Ave', 'BF', 'SR', '100', '50', '0']
X = df[numeric_features]

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --- 2.1 Distance Matrix (Heatmap for 100 sample) ---
sample_indices = np.random.choice(X_scaled.shape[0], 100, replace=False)
X_sample = X_scaled[sample_indices]
# Use Euclidean distance
from sklearn.metrics.pairwise import euclidean_distances
dist_matrix = euclidean_distances(X_sample)

plt.figure(figsize=(10, 8))
sns.heatmap(dist_matrix, cmap='viridis')
plt.title('Euclidean Distance Matrix (Sample of 100 players)')
plt.savefig('visualization/distance_heatmap.png')
plt.close()

# --- 2.2 Centroid Initialization ---
# We use k-means++ for better initialization.

# --- 2.3 Determining Optimal k ---
wcss = []
silhouette_scores = []
k_range = range(2, 11)

for k in k_range:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)
    silhouette_scores.append(silhouette_score(X_scaled, kmeans.labels_))

# Plot Elbow
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(k_range, wcss, marker='o')
plt.title('Elbow Method')
plt.xlabel('Number of clusters (k)')
plt.ylabel('WCSS')

# Plot Silhouette
plt.subplot(1, 2, 2)
plt.plot(k_range, silhouette_scores, marker='o', color='red')
plt.title('Silhouette Scores')
plt.xlabel('Number of clusters (k)')
plt.ylabel('Silhouette Score')
plt.savefig('visualization/optimal_k.png')
plt.close()

# Chosen k (based on elbow/silhouette)
# Looking at the plots later, but let's pick k=4 for now as a default and refine if needed.
chosen_k = 4
kmeans_final = KMeans(n_clusters=chosen_k, init='k-means++', random_state=42, n_init=10)
df['Cluster'] = kmeans_final.fit_predict(X_scaled)

# --- 2.4 Cluster Visualization ---
plt.figure(figsize=(10, 6))
sns.scatterplot(data=df, x='Runs', y='Ave', hue='Cluster', palette='viridis')
plt.title(f'K-Means Clustering (k={chosen_k})')
plt.savefig('visualization/kmeans_scatter.png')
plt.close()

# --- 2.5 CSV Output ---
df.to_csv('ODI_data_kmeans.csv', index=False)

# --- 2.6 Interpretation ---
plt.figure(figsize=(12, 6))
sns.boxplot(x='Cluster', y='Runs', data=df)
plt.title('Runs distribution per Cluster')
plt.savefig('visualization/cluster_interpretation.png')
plt.close()

# --- 3.1 Agglomerative Clustering ---
linked = linkage(X_scaled, method='ward')
plt.figure(figsize=(12, 8))
dendrogram(linked)
plt.title('Dendrogram (Agglomerative)')
plt.axhline(y=50, color='r', linestyle='--') # Example cut level
plt.savefig('visualization/dendrogram.png')
plt.close()

# --- 3.2 Divisive Clustering (Bisecting KMeans) ---
bkmeans = BisectingKMeans(n_clusters=chosen_k, random_state=42)
df['Divisive_Cluster'] = bkmeans.fit_predict(X_scaled)

plt.figure(figsize=(10, 6))
sns.scatterplot(data=df, x='Runs', y='Ave', hue='Divisive_Cluster', palette='magma')
plt.title(f'Divisive Clustering (k={chosen_k})')
plt.savefig('visualization/divisive_scatter.png')
plt.close()

print("Analysis Complete.")
