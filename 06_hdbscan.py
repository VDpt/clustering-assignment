import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import HDBSCAN

coverage_points = {
    'north_deg': [11.12, 11.13, 11.125, 11.128, 11.58, 11.60, 11.63, 11.35],
    'east_deg':  [39.62, 39.63, 39.625, 39.627, 40.05, 40.08, 40.10, 39.85]
}
coverage_df = pd.DataFrame(coverage_points)

geo_coords = coverage_df[['north_deg', 'east_deg']]
hdb_model = HDBSCAN(min_cluster_size=3)
coverage_df['zone_id'] = hdb_model.fit_predict(geo_coords)

plt.figure(figsize=(8, 5))
plt.scatter(
    coverage_df['north_deg'],
    coverage_df['east_deg'],
    c=coverage_df['zone_id'],
    cmap='Paired',
    s=125,
    alpha=0.9,
    label='Signal Nodes'
)

plt.xlabel('North Coordinate (deg)')
plt.ylabel('East Coordinate (deg)')
plt.title('HDBSCAN Clustering on Variable-Density Signal Nodes')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()
