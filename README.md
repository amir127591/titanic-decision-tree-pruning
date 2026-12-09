# Titanic Survival Prediction: Decision Trees and Pruning

## Project Overview

This project compares three Decision Tree classifiers for predicting passenger survival in the Titanic dataset. It explores three approaches to controlling tree complexity:

1. Maximum tree depth (`max_depth=4`)
2. Minimum samples per leaf (`min_samples_leaf=5`)
3. Cost-complexity pruning using a validation-selected `ccp_alpha`

The models are evaluated on the same held-out test set using accuracy.

## Dataset

The notebook uses `titanic.csv`, a commonly used Titanic passenger dataset.

Selected input features:

- `Pclass`
- `Sex`
- `Age`
- `SibSp`
- `Parch`
- `Fare`
- `Embarked`

Target:

- `Survived` (`0` = did not survive, `1` = survived)

## Methods

### Data Preparation

- Split the data into 70% training and 30% testing.
- Use `random_state=42` for reproducibility.
- Impute missing numerical values with the median.
- Impute missing categorical values with the most frequent value.
- One-hot encode categorical variables.

All preprocessing is fitted within scikit-learn pipelines to avoid data leakage from the test set.

### Model 1: Maximum Depth

`DecisionTreeClassifier(max_depth=4, random_state=42)`

### Model 2: Minimum Samples per Leaf

`DecisionTreeClassifier(min_samples_leaf=5, random_state=42)`

### Model 3: Cost-Complexity Pruning

Candidate values of `ccp_alpha` are generated with `cost_complexity_pruning_path`. The best value is selected using a validation split taken only from the training data. The final pruned tree is then refitted on the complete training set.

## Evaluation

The notebook reports test accuracy for all three models, identifies the highest-scoring model on this split, and displays a comparison chart.

## Technologies

- Python
- pandas
- NumPy
- Matplotlib
- scikit-learn
- Jupyter Notebook

## Repository Structure

```text
titanic-decision-tree-pruning/
├── README.md
├── titanic-decision-tree-pruning.ipynb
└── titanic.csv
```

## Installation and Usage

Install the required packages:

```bash
pip install pandas numpy matplotlib scikit-learn jupyter
```

Place `titanic.csv` in the repository directory, open the notebook, and run the cells from top to bottom.

## Notes

- Results can vary if the dataset or split settings change.
- Accuracy is the metric used in this exercise; precision, recall, F1-score, and a confusion matrix would provide a broader evaluation.
- The test set is not used to select the pruning parameter.

## Author

Add your name here.
