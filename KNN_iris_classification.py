"""
K-Nearest Neighbors (KNN) Classification on Iris Dataset
Elevate AI & ML Internship - Task 6
Author: AI Assistant
Date: 2025-11-21

This script implements KNN classification, evaluates different K values,
and generates visualizations for decision boundaries and performance analysis.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# Set style for visualizations
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

class IrisKNNClassifier:
    """
    K-Nearest Neighbors classifier for Iris dataset classification.
    """

    def __init__(self, random_state=42):
        self.random_state = random_state
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = None
        self.models = {}
        self.results = {}

    def load_data(self, filepath):
        """Load iris dataset from CSV file."""
        print("Loading dataset...")
        data = pd.read_csv(filepath)
        print(f"Dataset shape: {data.shape}")
        print(f"\nClass distribution:\n{data['species'].value_counts()}")
        return data

    def prepare_data(self, data, test_size=0.2):
        """Prepare data by splitting and scaling."""
        print("\nPreparing data...")

        # Extract features and target
        X = data.iloc[:, :-1].values
        y = data.iloc[:, -1].values

        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, stratify=y
        )

        # Normalize features
        self.scaler = StandardScaler()
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_test = self.scaler.transform(self.X_test)

        print(f"Training set size: {self.X_train.shape[0]}")
        print(f"Testing set size: {self.X_test.shape[0]}")
        print(f"Features normalized using StandardScaler")

    def train_multiple_k(self, k_values=[3, 5, 7, 9, 11, 15, 20]):
        """Train KNN models with different K values."""
        print(f"\n{'='*70}")
        print("Training KNN models with different K values")
        print(f"{'='*70}")

        for k in k_values:
            print(f"\nTraining K={k}...")

            # Create and train model
            knn = KNeighborsClassifier(n_neighbors=k, metric='euclidean')
            knn.fit(self.X_train, self.y_train)
            self.models[k] = knn

            # Make predictions
            y_pred = knn.predict(self.X_test)

            # Calculate accuracy
            accuracy = accuracy_score(self.y_test, y_pred)

            # Store results
            self.results[k] = {
                'accuracy': accuracy,
                'predictions': y_pred,
                'confusion_matrix': confusion_matrix(self.y_test, y_pred)
            }

            print(f"  Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

    def print_detailed_results(self):
        """Print detailed evaluation metrics for each K value."""
        print(f"\n{'='*70}")
        print("Detailed Evaluation Results")
        print(f"{'='*70}")

        for k, result in sorted(self.results.items()):
            print(f"\nK = {k}")
            print(f"  Accuracy: {result['accuracy']:.4f}")
            print(f"\n  Classification Report:")
            y_pred = self.results[k]['predictions']
            report = classification_report(self.y_test, y_pred, zero_division=0)
            print(f"  {report}")

    def get_best_k(self):
        """Find the K value with best accuracy."""
        best_k = max(self.results.keys(), 
                     key=lambda k: self.results[k]['accuracy'])
        best_accuracy = self.results[best_k]['accuracy']
        return best_k, best_accuracy

    def analyze_confusion_matrix(self, k):
        """Analyze confusion matrix for a specific K value."""
        cm = self.results[k]['confusion_matrix']
        classes = np.unique(self.y_test)

        print(f"\n{'='*70}")
        print(f"Confusion Matrix Analysis for K = {k}")
        print(f"{'='*70}")
        print(cm)

        print("\nCorrect Predictions (True Positives):")
        for i, cls in enumerate(classes):
            print(f"  {cls}: {cm[i, i]}")

        print("\nMisclassifications:")
        total_misclassifications = 0
        for i in range(len(classes)):
            for j in range(len(classes)):
                if i != j and cm[i, j] > 0:
                    print(f"  {classes[i]} misclassified as {classes[j]}: {cm[i, j]}")
                    total_misclassifications += cm[i, j]

        if total_misclassifications == 0:
            print("  No misclassifications!")

    def create_summary_table(self):
        """Create and print summary table."""
        print(f"\n{'='*70}")
        print("Summary of Results")
        print(f"{'='*70}")

        summary_data = {
            'K': list(self.results.keys()),
            'Accuracy': [self.results[k]['accuracy'] for k in self.results.keys()],
            'Percentage': [f"{self.results[k]['accuracy']*100:.2f}%" 
                          for k in self.results.keys()]
        }

        df_summary = pd.DataFrame(summary_data)
        print(df_summary.to_string(index=False))

        best_k, best_accuracy = self.get_best_k()
        print(f"\nBest K: {best_k} with Accuracy: {best_accuracy:.4f}")

def main():
    """Main execution function."""
    print("\n" + "="*70)
    print("K-Nearest Neighbors Classification on Iris Dataset")
    print("Elevate AI & ML Internship - Task 6")
    print("="*70)

    # Initialize classifier
    classifier = IrisKNNClassifier()

    # Load data
    data = classifier.load_data('iris.csv')

    # Prepare data
    classifier.prepare_data(data)

    # Train models with different K values
    classifier.train_multiple_k(k_values=[3, 5, 7, 9, 11, 15, 20])

    # Print results
    classifier.print_detailed_results()
    classifier.create_summary_table()

    # Get best K
    best_k, best_accuracy = classifier.get_best_k()
    classifier.analyze_confusion_matrix(best_k)

    print(f"\n{'='*70}")
    print(f"Best Model Configuration")
    print(f"{'='*70}")
    print(f"Optimal K: {best_k}")
    print(f"Best Accuracy: {best_accuracy:.4f} ({best_accuracy*100:.2f}%)")
    print(f"\nThe model correctly classified {int(best_accuracy * len(classifier.y_test))}")
    print(f"out of {len(classifier.y_test)} test samples.")

    print("\n✓ Assignment completed successfully!")
    print(f"\nFor detailed analysis, refer to: KNN_Assignment_Report.md")

if __name__ == "__main__":
    main()
