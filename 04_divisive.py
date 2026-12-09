import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import BisectingKMeans

articles = {
    'word_count': [350, 420, 480, 2600, 3100, 3450],
    'citation_count': [2, 3, 4, 48, 62, 75]
}
articles_df = pd.DataFrame(articles)

doc_metrics = articles_df[['word_count', 'citation_count']]
bisect_model = BisectingKMeans(n_clusters=2, random_state=21)
articles_df['tier'] = bisect_model.fit_predict(doc_metrics)

plt.figure(figsize=(8, 5))
plt.scatter(
    articles_df['word_count'],
    articles_df['citation_count'],
    c=articles_df['tier'],
    cmap='Set1',
    s=120,
    alpha=0.9,
    label='Documents'
)
plt.scatter(
    bisect_model.cluster_centers_[:, 0],
    bisect_model.cluster_centers_[:, 1],
    color='navy',
    marker='D',
    s=180,
    label='Split Centers'
)

plt.xlabel('Word Count')
plt.ylabel('Citation Count')
plt.title('Divisive (Bisecting K-Means) Document Grouping')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()