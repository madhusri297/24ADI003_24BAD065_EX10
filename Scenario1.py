print("Madhusri S-24BAD065")
# 1. Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.decomposition import TruncatedSVD
data = pd.DataFrame({
    'user': [1,1,1,2,2,3,3,4],
    'movie': [1,2,3,1,3,2,3,1],
    'rating': [5,4,3,4,2,5,4,3]
})
print("\nDataset:")
print(data)

# 3. Create User-Item Matrix
user_item_matrix = data.pivot(index='user', columns='movie', values='rating').fillna(0)

print("\nUser-Item Matrix:")
print(user_item_matrix)

# 4. Normalize (Mean Centering)
user_means = user_item_matrix.mean(axis=1)
normalized_matrix = user_item_matrix.sub(user_means, axis=0)

# 5. Apply SVD
k = 2  # latent factors
svd = TruncatedSVD(n_components=k)
U = svd.fit_transform(normalized_matrix)
Sigma = svd.singular_values_
VT = svd.components_

# Convert Sigma to diagonal matrix
Sigma_diag = np.diag(Sigma)

# 6. Reconstruct Matrix
reconstructed = np.dot(np.dot(U, Sigma_diag), VT)

# Add mean back
reconstructed = reconstructed + user_means.values.reshape(-1,1)

reconstructed_df = pd.DataFrame(reconstructed, 
                                index=user_item_matrix.index, 
                                columns=user_item_matrix.columns)

print("\nReconstructed Matrix:")
print(reconstructed_df)

# 7. Evaluation Metrics
original = user_item_matrix.values.flatten()
predicted = reconstructed_df.values.flatten()

rmse = np.sqrt(mean_squared_error(original, predicted))
mae = mean_absolute_error(original, predicted)

print("\nRMSE:", rmse)
print("MAE:", mae)

# 8. Top-N Recommendations for a user
user_id = 1
user_ratings = user_item_matrix.loc[user_id]
predicted_ratings = reconstructed_df.loc[user_id]

recommendations = predicted_ratings[user_ratings == 0].sort_values(ascending=False)

print("\nTop Recommendations for User", user_id)
print(recommendations.head(3))

# 9. Visualization

# Heatmap (simple)
plt.figure()
plt.imshow(user_item_matrix, aspect='auto')
plt.title("Original Matrix")
plt.colorbar()
plt.show()

plt.figure()
plt.imshow(reconstructed_df, aspect='auto')
plt.title("Reconstructed Matrix")
plt.colorbar()
plt.show()

# Error vs k
errors = []
k_values = range(1, 5)

for k in k_values:
    svd = TruncatedSVD(n_components=k)
    U = svd.fit_transform(normalized_matrix)
    Sigma = np.diag(svd.singular_values_)
    VT = svd.components_
    
    recon = np.dot(np.dot(U, Sigma), VT)
    recon = recon + user_means.values.reshape(-1,1)
    
    error = np.sqrt(mean_squared_error(user_item_matrix.values.flatten(), recon.flatten()))
    errors.append(error)

plt.figure()
plt.plot(k_values, errors, marker='o')
plt.title("Error vs Latent Factors (k)")
plt.xlabel("k")
plt.ylabel("RMSE")
plt.show()