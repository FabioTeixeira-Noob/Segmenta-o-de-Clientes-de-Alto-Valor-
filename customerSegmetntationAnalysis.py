# Customer Segmentation Analysis 
# Machine Learning-based customer segmentation using real e-commerce transaction data

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

# ==============================
# 1. Load Real E-commerce Dataset
# ==============================

df = pd.read_csv('Data\Online_Retail.csv', parse_dates=['InvoiceDate'])

print("Dataset preview:")
print(df.head())

# ==============================
# 2. Data Cleaning
# ==============================
# Remove cancelled orders (negative quantities)
df = df[df['Quantity'] > 0]

# Remove rows with missing CustomerID
df = df.dropna(subset=['CustomerID'])

# Create TotalPrice column
df['TotalPrice'] = df['Quantity'] * df['UnitPrice']

# ==============================
# 3. Feature Engineering (RFM Model)
# ==============================
# Reference date = one day after last transaction
reference_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)

rfm = df.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (reference_date - x.max()).days,  # Recency
    'InvoiceNo': 'nunique',                                     # Frequency
    'TotalPrice': 'sum'                                         # Monetary
})

rfm.columns = ['Recency', 'Frequency', 'Monetary']

print("\nRFM table preview:")
print(rfm.head())

# ==============================
# 4. Data Scaling
# ==============================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(rfm)

# ==============================
# 5. Find Optimal Clusters (Elbow Method)
# ==============================
inertia = []
K = range(2, 10)

for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

plt.figure()
plt.plot(K, inertia, marker='o')
plt.title('Elbow Method for Optimal k')
plt.xlabel('Number of Clusters')
plt.ylabel('Inertia')
plt.show()

# ==============================
# 6. Train KMeans Model
# ==============================
optimal_k = 4  # adjust after elbow/silhouette analysis
kmeans = KMeans(n_clusters=optimal_k, random_state=42)
rfm['Cluster'] = kmeans.fit_predict(X_scaled)

# ==============================
# 7. Model Evaluation
# ==============================
sil_score = silhouette_score(X_scaled, rfm['Cluster'])
print(f"Silhouette Score: {sil_score:.2f}")

# ==============================
# 8. Cluster Profiling
# ==============================
cluster_summary = rfm.groupby('Cluster').mean()
print("\nCluster Summary (RFM):")
print(cluster_summary)

# ==============================
# 9. Visualization
# ==============================
plt.figure()
plt.scatter(rfm['Monetary'], rfm['Frequency'], c=rfm['Cluster'])
plt.xlabel('Total Spending (Monetary)')
plt.ylabel('Purchase Frequency')
plt.title('Customer Segmentation (E-commerce)')
plt.show()

# ==============================
# 10. Save Results
# ==============================
rfm.to_csv('customer_segments_rfm.csv')
print('Customer segmentation saved to customer_segments_rfm.csv')
