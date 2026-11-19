import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram

plt.figure(figsize=(12, 6))

dendrogram(
    Z,
    color_threshold=0.5
)

plt.axhline(
    y=0.5,
    color='red',
    linestyle='--',
    label='Distanzschwellenwert (0.5)'
)

plt.xlabel("Datenpunkte")
plt.ylabel("Distanz")
plt.title("Hierarchisches Clustering mit Average Linkage")
plt.legend()

plt.tight_layout()
plt.show()