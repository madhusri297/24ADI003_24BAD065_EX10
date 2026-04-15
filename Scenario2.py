print("Madhusri S-24BAD065")

# 1. Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import NMF
from sklearn.metrics import mean_squared_error

# 2. Load dataset (sample data)
data = pd.DataFrame({
    'user': [1,1,1,2,2,3,3,4],
    'movie': [1,2,3,1,3,2,3,1],
    'rating': [5,4,3,4,2,5,4,3]
})

print("\nDataset:")
print(data)

# 3. Create User-Item Matrix
user_item = data.pivot(index='user', columns='movie', values='rating')

# 4. Handle missing values (fill with 0)
user_item = user_item.fillna(0)

print("\nUser-Item Matrix:")
print(user_item)

# 5. Apply NMF
k = 2  # latent features
model = NMF(n_components=k, init='random', random_state=42)

W = model.fit_transform(user_item)   # User-feature matrix
H = model.components_               # Item-feature matrix

print("\nUser Feature Matrix (W):")
print(W)

print("\nItem Feature Matrix (H):")
print(H)

# 6. Reconstruct Matrix
reconstructed = np.dot(W, H)

reconstructed_df = pd.DataFrame(reconstructed,
                               index=user_item.index,
                               columns=user_item.columns)

print("\nReconstructed Matrix:")
print(reconstructed_df)

# 7. Evaluation (RMSE)
rmse = np.sqrt(mean_squared_error(user_item.values.flatten(),
                                  reconstructed_df.values.flatten()))

print("\nRMSE:", rmse)

# 8. Top-N Recommendations
user_id = 1
original = user_item.loc[user_id]
predicted = reconstructed_df.loc[user_id]

recommendations = predicted[original == 0].sort_values(ascending=False)

print("\nTop Recommendations for User", user_id)
print(recommendations.head(3))
# 9. Visualization

# Heatmap-like visualization
plt.figure()
plt.imshow(user_item, aspect='auto')
plt.title("Original Matrix")
plt.colorbar()
plt.show()

plt.figure()
plt.imshow(reconstructed_df, aspect='auto')
plt.title("Reconstructed Matrix (NMF)")
plt.colorbar()
plt.show()
# Latent Feature Visualization
plt.figure()
plt.plot(W)
plt.title("User Latent Features")
plt.xlabel("Users")
plt.ylabel("Feature Values")
plt.show()