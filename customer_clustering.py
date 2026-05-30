import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import joblib
import os

class CustomerClusteringPipeline:
    def __init__(self, n_clusters=5):
        self.n_clusters = n_clusters
        self.scaler = StandardScaler()
        self.model = KMeans(n_clusters=self.n_clusters, init='k-means++', random_state=42)
        
    def load_data(self, filepath):
        if not os.path.exists(filepath):
            raise FileNotFoundError(f" Dataset file not found at: {filepath}")
        df = pd.read_csv(filepath)
        return df

    def preprocess_and_train(self, filepath):
        df = self.load_data(filepath)
        
        # Select core features for clustering (Annual Income & Spending Score)
        X = df.iloc[:, [3, 4]].values 
        
        # Scale features for optimal K-Means performance
        X_scaled = self.scaler.fit_transform(X)
        
        # Train model and predict cluster segments
        df['Cluster'] = self.model.fit_predict(X_scaled)
        
        return df, X_scaled

    def generate_analytics_and_plots(self, df, X_scaled):
        os.makedirs('plots', exist_ok=True)
        sns.set_theme(style="whitegrid")
        
        # 1. Elbow Method to evaluate performance and confirm optimal K=5
        wcss = []
        for i in range(1, 11):
            kmeans_check = KMeans(n_clusters=i, init='k-means++', random_state=42)
            kmeans_check.fit(X_scaled)
            wcss.append(kmeans_check.inertia_)
            
        plt.figure(figsize=(8, 4))
        plt.plot(range(1, 11), wcss, marker='o', linestyle='--', color='b')
        plt.title('The Elbow Point Graph (Model Evaluation)')
        plt.xlabel('Number of Clusters')
        plt.ylabel('WCSS')
        plt.savefig('plots/elbow_graph.png', bbox_inches='tight')
        plt.close()

        # 2. Plot actual customer segments distribution
        plt.figure(figsize=(10, 6))
        sns.scatterplot(
            x=df['Annual Income (k$)'], 
            y=df['Spending Score (1-100)'], 
            hue=df['Cluster'], 
            palette='tab10', 
            s=100, 
            style=df['Cluster']
        )
        plt.title('Customer Segments Distribution')
        plt.savefig('plots/clusters_distribution.png', bbox_inches='tight')
        plt.close()
        
        # 3. Compute statistical summary for each cluster to understand financial behavior
        cluster_summary = df.groupby('Cluster').agg({
            'Age': 'mean',
            'Annual Income (k$)': 'mean',
            'Spending Score (1-100)': 'mean',
            'CustomerID': 'count'
        }).rename(columns={'CustomerID': 'Total Customers'}).reset_index()
        
        return cluster_summary

    def save_artifacts(self, model_path='models/kmeans_model.pkl', scaler_path='models/scaler.pkl'):
        os.makedirs('models', exist_ok=True)
        joblib.dump(self.model, model_path)
        joblib.dump(self.scaler, scaler_path)
        print(" Production-ready Model and Scaler saved successfully inside 'models/' folder!")

if __name__ == "__main__":
    pipeline = CustomerClusteringPipeline(n_clusters=5)
    
    # Execute the full pipeline
    df_analyzed, X_scaled_data = pipeline.preprocess_and_train('data/Mall_Customers.csv')
    summary = pipeline.generate_analytics_and_plots(df_analyzed, X_scaled_data)
    pipeline.save_artifacts()
    
    print("\n Statistical Summary For Trained Clusters:")
    print(summary.to_string(index=False))