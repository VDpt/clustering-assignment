import matplotlib.pyplot as plt
import pandas as pd
from sklearn.mixture import GaussianMixture

account_metrics = {
    'support_tickets': [1, 2, 1, 9, 11, 12],
    'days_since_login': [2, 4, 3, 28, 34, 40]
}
accounts_df = pd.DataFrame(account_metrics)

risk_features = accounts_df[['support_tickets', 'days_since_login']]
gmm_model = GaussianMixture(n_components=2, random_state=19)
gmm_model.fit(risk_features)

accounts_df['risk_group'] = gmm_model.predict(risk_features)
churn_probs = gmm_model.predict_proba(risk_features)[:, 1]

plt.figure(figsize=(8, 5))
plt.scatter(
    accounts_df['support_tickets'],
    accounts_df['days_since_login'],
    c=churn_probs,
    cmap='coolwarm',
    s=130,
    alpha=0.9,
    label='Accounts (colored by Group 1 probability)'
)
plt.colorbar(label='Cluster 1 Membership Probability')

plt.xlabel('Support Tickets')
plt.ylabel('Days Since Last Login')
plt.title('Gaussian Mixture Model on Account Churn Risk')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()