import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import AgglomerativeClustering

specimens = {
    'trait_score_a': [1.2, 1.8, 2.1, 14.5, 16.0, 17.8],
    'trait_score_b': [2.0, 2.5, 2.8, 12.0, 13.5, 15.0]
}
specimens_df = pd.DataFrame(specimens)

trait_matrix = specimens_df[['trait_score_a', 'trait_score_b']]
hc_model = AgglomerativeClustering(n_clusters=2, linkage='ward')
specimens_df['branch'] = hc_model.fit_predict(trait_matrix)

plt.figure(figsize=(8, 5))
plt.scatter(
    specimens_df['trait_score_a'],
    specimens_df['trait_score_b'],
    c=specimens_df['branch'],
    cmap='tab10',
    s=120,
    alpha=0.9,
    label='Specimens'
)

plt.xlabel('Trait Score A')
plt.ylabel('Trait Score B')
plt.title('Agglomerative Clustering on Specimen Traits')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()