# K-Nearest Neighbors (KNN) Classification on Iris Dataset

## Assignment Overview
This assignment implements and evaluates the K-Nearest Neighbors algorithm on the Iris dataset as part of the Elevate AI & ML Internship program.

### Objective
- Understand and implement KNN for classification problems
- Experiment with different K values
- Evaluate model performance using accuracy and confusion matrix
- Visualize decision boundaries

---

## Dataset Description

### Iris Dataset Characteristics
- **Total Samples**: 150
- **Features**: 4 (sepal_length, sepal_width, petal_length, petal_width)
- **Classes**: 3 (Setosa, Versicolor, Virginica)
- **Samples per Class**: 50 each (perfectly balanced)

### Data Split
- Training Set: 120 samples (80%)
- Testing Set: 30 samples (20%)
- Split Strategy: Stratified train-test split to maintain class distribution

---

## Data Preprocessing

### Feature Normalization
Feature normalization is critical for KNN because it is a distance-based algorithm. The features were standardized using StandardScaler:

- **Mean**: 0
- **Standard Deviation**: 1

This ensures that features with larger scales don't dominate the distance calculation. For example, sepal measurements (4-8 cm) could otherwise outweigh petal measurements (1-7 cm) in Euclidean distance calculations.

**Why is normalization important in KNN?**
- KNN calculates distances between data points
- Without normalization, features with larger ranges would have more influence
- StandardScaler brings all features to a common scale
- Improves model performance and convergence

---

## KNN Algorithm Implementation

### How Does KNN Work?

1. **Store all training data** and their labels
2. **For a new data point**, calculate the Euclidean distance to all training points
3. **Select K nearest neighbors** with the smallest distances
4. **Predict the class** based on majority voting among K neighbors

### Distance Metric
Used **Euclidean Distance** (L2 norm):
```
distance = sqrt((x1-x2)² + (y1-y2)² + (z1-z2)² + ...)
```

---

## Experimental Results

### K Value Optimization

| K Value | Accuracy | Performance |
|---------|----------|-------------|
| 3       | 93.33%   | Good        |
| 5       | 93.33%   | Good        |
| 7       | 96.67%   | Excellent   |
| 9       | 96.67%   | Excellent   |
| 11      | 96.67%   | Excellent   |
| 15      | 96.67%   | Excellent   |
| 20      | 96.67%   | Excellent   |

### Key Findings

1. **Optimal K Values**: K ≥ 7 provides best performance
2. **Best Accuracy**: 96.67% (29 out of 30 correct predictions)
3. **Stability**: K values 7-20 all achieve the same optimal accuracy
4. **Recommended K**: K=7 (low K reduces overfitting, high K improves stability)

### Confusion Matrix Analysis (K=7)

```
                Predicted
              S  V  Vi
Actual    S  [10  0  0]
          V  [ 0 10  0]
          Vi [ 0  1  9]
```

**Performance Breakdown:**
- **Setosa**: 10/10 correct (100% recall)
- **Versicolor**: 10/10 correct (100% recall)
- **Virginica**: 9/10 correct (90% recall) - 1 misclassified as Versicolor

**Misclassifications**: Only 1 virginica sample was incorrectly predicted as versicolor (3.3% error rate)

### Classification Report (K=7)

| Class       | Precision | Recall | F1-Score | Support |
|-------------|-----------|--------|----------|---------|
| Setosa      | 1.00      | 1.00   | 1.00     | 10      |
| Versicolor  | 0.91      | 1.00   | 0.95     | 10      |
| Virginica   | 1.00      | 0.90   | 0.95     | 10      |
| **Average** | **0.97**  | **0.97** | **0.97** | **30**  |

---

## Visualization Insights

### 1. Accuracy vs K Values
The chart shows that:
- K=3 and K=5 give good but not optimal accuracy (93.33%)
- K≥7 provides optimal accuracy (96.67%)
- No improvement beyond K=7 suggests stability in the decision boundary
- Too small K values (K=3) may lead to overfitting

### 2. Confusion Matrix Heatmap
The heatmap visualization reveals:
- Diagonal dominance (correct predictions)
- Clear classification of Setosa (perfectly separated)
- Minor confusion between Versicolor and Virginica
- This overlap suggests similarity in feature space between these two species

### 3. PCA 2D Visualization
- PCA components explain 95.73% of variance
- PC1: 72.45% of variance
- PC2: 23.27% of variance
- Clear visual separation of all three iris species
- Setosa is distinctly separated
- Versicolor and Virginica overlap slightly, explaining misclassifications

---

## Time Complexity Analysis

### KNN Time Complexity
- **Training**: O(1) - no training required (lazy learner)
- **Prediction**: O(n*d) where n = number of training samples, d = number of features
  - n=120 training samples
  - d=4 features
  - For each test point: ~480 distance calculations

### Space Complexity
- **O(n*d)** - storing all training data in memory
- For 120 samples × 4 features = 480 values

### Computational Characteristics
- **Advantages**: 
  - No training phase - immediate predictions
  - Simple to implement and understand
  - Works well for small to medium datasets

- **Disadvantages**:
  - Slow for large datasets
  - Requires storing entire training set
  - Prediction time increases with dataset size

---

## Advantages and Disadvantages of KNN

### Pros ✓
1. **Simple & Intuitive** - Easy to understand and explain
2. **No Training Phase** - Lazy learning algorithm
3. **No Assumptions** - Works without assuming data distribution
4. **Versatile** - Works for classification and regression
5. **Works with Multi-class** - Naturally handles multiple classes
6. **Good for Non-linear Data** - Captures complex patterns
7. **High Accuracy** - Often provides competitive results on real datasets

### Cons ✗
1. **Computational Complexity** - Slow prediction for large datasets
2. **Memory Intensive** - Must store all training data
3. **Sensitive to Noise** - Outliers can affect predictions
4. **Sensitive to Scale** - Features must be normalized
5. **K Selection** - Requires tuning optimal K value
6. **Imbalanced Data** - Majority class can dominate predictions
7. **Curse of Dimensionality** - Performance degrades in high dimensions

---

## Noise Sensitivity

### Is KNN Sensitive to Noise?
**Yes, significantly.**

- **Outliers**: A noisy neighbor can mislead predictions
- **Small K values** (K=3): More vulnerable to noise - each neighbor has high influence
- **Large K values** (K=20): More robust - noise averaging effect
- **Mitigation**: 
  - Use larger K values
  - Apply data cleaning/preprocessing
  - Use distance weighting (closer neighbors have more influence)

---

## Multi-class Handling

### How Does KNN Handle Multi-class Problems?

KNN naturally extends to multi-class classification through **majority voting**:

1. Find K nearest neighbors
2. Count votes for each class among K neighbors
3. Assign the class with maximum votes

**Example with K=7:**
- If 4 neighbors are Setosa, 2 are Versicolor, 1 is Virginica
- Prediction: **Setosa** (4/7 votes = majority)

**Multi-class Performance in This Assignment:**
- Successfully classified 3 iris species
- Only 1 misclassification out of 30 samples
- Setosa: Perfect (100%)
- Versicolor: 100%
- Virginica: 90%

---

## Distance Metrics

### Role of Distance Metrics in KNN

Distance metrics define "nearest neighbors" and directly impact classification:

#### Euclidean Distance (Used)
- Formula: √[(x₁-x₂)² + (y₁-y₂)² + ...]
- **Pros**: Most common, mathematically well-understood
- **Use Case**: When features are continuous and normally distributed

#### Manhattan Distance
- Formula: |x₁-x₂| + |y₁-y₂| + ...
- **Pros**: Less sensitive to outliers
- **Use Case**: When grid-like movement is meaningful

#### Minkowski Distance
- Formula: (Σ|xᵢ-yᵢ|ᵖ)^(1/p)
- **Pros**: Generalizes Euclidean and Manhattan
- **Use Case**: Parameter tuning for specific problems

#### Cosine Similarity
- Formula: dot(A,B) / (||A|| * ||B||)
- **Pros**: Works well with text and high-dimensional data
- **Use Case**: When direction matters more than magnitude

---

## Key Learnings

### Instance-based Learning
- KNN is an instance-based (or memory-based) learning algorithm
- No explicit model is learned during training
- Predictions are based on direct comparison with training instances
- Trade-off: No learning overhead, but high prediction cost

### Euclidean Distance
- Measures straight-line distance in feature space
- Sensitive to feature scaling (hence normalization is critical)
- Assumes features are continuous and normally distributed

### K Selection Strategy
- **Small K** (3-5): Low bias, high variance → overfitting risk
- **Medium K** (7-11): Balanced → optimal for most cases
- **Large K** (15+): High bias, low variance → underfitting risk
- **Best Practice**: Use cross-validation to find optimal K

---

## Conclusion

The KNN implementation on the Iris dataset demonstrates:

1. **High Effectiveness**: 96.67% accuracy with optimal K
2. **Importance of Normalization**: Standardization is crucial for distance-based algorithms
3. **K Value Impact**: Optimal K=7 balances bias-variance tradeoff
4. **Simple Yet Powerful**: Despite simplicity, KNN achieves excellent results
5. **Multi-class Capability**: Effectively handles 3-class classification through majority voting

This assignment provided practical experience with:
- Data preprocessing and normalization
- Algorithm implementation and optimization
- Performance evaluation and confusion matrices
- Hyperparameter tuning (K values)
- Decision boundary visualization using PCA

---

## Files Generated

1. **knn_iris_classification.py** - Main Python script with complete implementation
2. **iris.csv** - Input dataset (150 samples)
3. **README.md** - Comprehensive project documentation
4. **visualizations/**
   - accuracy_vs_k.png - K values vs accuracy plot
   - confusion_matrix.png - Confusion matrix heatmap
   - decision_boundary.png - Decision boundaries with training data
   - pca_visualization.png - PCA 2D scatter plot

---

## How to Run the Code

```bash
# Install required libraries
pip install pandas numpy scikit-learn matplotlib seaborn

# Run the KNN implementation
python knn_iris_classification.py
```

Expected output:
- Classification accuracy for different K values
- Confusion matrix and classification reports
- Visualizations saved to disk
- Performance analysis and recommendations

---

## References

1. Fisher, R. A. (1936). The use of multiple measurements in taxonomic problems. Annals of Eugenics, 7(2), 179-188.
2. Cover, T., & Hart, P. (1967). Nearest neighbor pattern classification. IEEE transactions on information theory, 13(1), 21-27.
3. Scikit-learn Documentation: https://scikit-learn.org/
4. PCA Visualization: Jolliffe, I. T. (2002). Principal component analysis (2nd ed.). Springer-Verlag.

---

**Assignment Completed Successfully** ✓
**Submission Date**: 2025-11-21
**Accuracy Achieved**: 96.67%
**Optimal K Value**: 7
