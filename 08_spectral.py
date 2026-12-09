import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import SpectralClustering

network_activity = {
    'shared_channels': [1, 2, 2, 18, 22, 25],
    'weekly_replies':  [6, 9, 8, 120, 145, 170]
}
activity_df = pd.DataFrame(network_activity)

graph_features = activity_df[['shared_channels', 'weekly_replies']]
spec_model = SpectralClustering(
    n_clusters=2,
    affinity='nearest_neighbors',
    n_neighbors=3,
    random_state=33
)
activity_df['circle'] = spec_model.fit_predict(graph_features)

plt.figure(figsize=(8, 5))
plt.scatter(
    activity_df['shared_channels'],
    activity_df['weekly_replies'],
    c=activity_df['circle'],
    cmap='plasma',
    s=130,
    alpha=0.9,
    label='Members'
)

plt.xlabel('Shared Channels')
plt.ylabel('Weekly Replies')
plt.title('Spectral Clustering on Community Interaction')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()