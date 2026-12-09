import matplotlib.pyplot as plt
import pandas as pd
from sklearn_extra.cluster import KMedoids

hub_sites = {
    'east_km': [8, 11, 13, 10, 55, 58, 61, 115],
    'north_km': [12, 14, 15, 13, 64, 67, 69, 125]
}
sites_df = pd.DataFrame(hub_sites)

coords = sites_df[['east_km', 'north_km']]
pam = KMedoids(n_clusters=2, random_state=15)
sites_df['zone'] = pam.fit_predict(coords)

plt.figure(figsize=(8, 5))
plt.scatter(
    sites_df['east_km'],
    sites_df['north_km'],
    c=sites_df['zone'],
    cmap='cividis',
    s=115,
    alpha=0.9,
    label='Candidate Sites'
)
plt.scatter(
    pam.cluster_centers_[:, 0],
    pam.cluster_centers_[:, 1],
    color='crimson',
    marker='s',
    s=200,
    label='Selected Hubs (Medoids)'
)

plt.xlabel('East Distance (km)')
plt.ylabel('North Distance (km)')
plt.title('K-Medoids Clustering for Hub Placement')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()