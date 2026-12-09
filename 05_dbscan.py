import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import DBSCAN

readings = {
    'temp_celsius': [22, 23, 21, 22.5, 23.2, 68, 75],
    'humidity_pct': [45, 47, 46, 44, 48, 92, 96]
}
sensor_df = pd.DataFrame(readings)

sensor_features = sensor_df[['temp_celsius', 'humidity_pct']]
db_model = DBSCAN(eps=8, min_samples=3)
sensor_df['group'] = db_model.fit_predict(sensor_features)

plt.figure(figsize=(8, 5))
plt.scatter(
    sensor_df['temp_celsius'],
    sensor_df['humidity_pct'],
    c=sensor_df['group'],
    cmap='Set2',
    s=130,
    alpha=0.9,
    label='Sensor Readings'
)

plt.xlabel('Temperature (°C)')
plt.ylabel('Humidity (%)')
plt.title('DBSCAN Anomaly Detection on Sensor Readings (Noise = -1)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()