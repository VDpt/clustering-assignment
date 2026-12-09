import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans

shoppers = {
    'yearly_orders': [4, 6, 5, 7, 42, 48, 45, 52],
    'avg_order_value': [25, 30, 22, 28, 190, 210, 205, 230]
}
shoppers_df = pd.DataFrame(shoppers)

X_input = shoppers_df[['yearly_orders', 'avg_order_value']]
km_model = KMeans(n_clusters=2, n_init='auto', random_state=7)
shoppers_df['segment'] = km_model.fit_predict(X_input)

plt.figure(figsize=(8, 5))
plt.scatter(
    shoppers_df['yearly_orders'],
    shoppers_df['avg_order_value'],
    c=shoppers_df['segment'],
    cmap='viridis',
    s=110,
    alpha=0.85,
    label='Shoppers'
)
plt.scatter(
    km_model.cluster_centers_[:, 0],
    km_model.cluster_centers_[:, 1],
    c='black',
    marker='P',
    s=220,
    label='Cluster Centers'
)

plt.xlabel('Yearly Orders')
plt.ylabel('Average Order Value ($)')
plt.title('K-Means Clustering on Shopper Activity')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()