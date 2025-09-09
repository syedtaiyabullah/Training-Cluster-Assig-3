
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
import pickle


# loading the data from csv file to a Pandas DataFrame
customer_data = pd.read_csv('Mall_Customers.csv')

# first 5 rows in the dataframe
customer_data.head()

# finding the number of rows and columns
customer_data.shape

# getting some informations about the dataset
customer_data.info()

# checking for missing values
customer_data.isnull().sum() 

# Choosing the Annual Income Column & Spending Score column
X = customer_data.iloc[:,[3,4]].values
print(X)

# finding wcss value for different number of clusters

wcss = []

for i in range(1,11):
  kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
  kmeans.fit(X)

  wcss.append(kmeans.inertia_)

# plot an elbow graph

plt.plot(range(1,11), wcss, marker = 'o')
plt.title('The Elbow Point Graph')
plt.xlabel('Number of Clusters')
plt.ylabel('WCSS')
plt.show()

# At point 5, it forms an elbow(bend), so its the optimum no. of clusters
kmeans = KMeans(n_clusters=10, init='k-means++', random_state=0)

# return a label for each data point based on their cluster
Y = kmeans.fit_predict(X)

print(Y)


# plotting all the clusters and their Centroids

plt.figure(figsize=(8,8))
plt.scatter(X[Y==0,0], X[Y==0,1], c='green', label='Cluster 1')
plt.scatter(X[Y==1,0], X[Y==1,1], c='red', label='Cluster 2')
plt.scatter(X[Y==2,0], X[Y==2,1], c='yellow', label='Cluster 3')
plt.scatter(X[Y==3,0], X[Y==3,1], c='violet', label='Cluster 4')
plt.scatter(X[Y==4,0], X[Y==4,1], c='blue', label='Cluster 5')


# plot the centroids
plt.scatter(kmeans.cluster_centers_[:,0], kmeans.cluster_centers_[:,1], s=80, c='black', label='Centroids')

plt.title('Customer Groups')
plt.xlabel('Annual Income')
plt.ylabel('Spending Score')
plt.show()


# Save analysis, results, and fitted model to a pickle file
save_dict = {
  'X': X,                             # Input features: Annual Income & Spending Score
  'kmeans': kmeans,                   # Fitted KMeans model
  'labels': Y,                        # Cluster labels
  'wcss': wcss                        # Elbow graph data (WCSS values)
}

with open('mall_customer_clustering.pkl', 'wb') as f:
  pickle.dump(save_dict, f)

print("Model trained and saved as model.pkl")