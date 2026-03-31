# ANN Intrusion Detection

This project applies an Artificial Neural Network (ANN) to intrusion detection in cybersecurity using the NSL-KDD dataset.

The project currently focuses on binary classification, where network traffic records are grouped into:
- normal
- attack

## Repository structure
- `data/raw`: original dataset files
- `data/processed`: processed dataset files
- `src`: source code
- `notebooks`: exploratory analysis
- `results/figures`: generated figures
- `results/metrics`: generated summaries and metrics

## Dataset files
The NSL-KDD dataset files are stored locally and should be placed in:

- `data/raw/KDDTrain+.txt`
- `data/raw/KDDTest+.txt`

## Current progress
- project setup
- dataset loading
- initial dataset inspection
- exploratory data analysis (EDA)
- binary label preprocessing
- categorical encoding and feature scaling
- baseline ANN / MLP model training
- baseline evaluation with train, validation, and test accuracy

## Week 1 update
This stage focused on setting up the project repository and loading the NSL-KDD dataset.
A data loading script was implemented to inspect the training and testing files, display dataset structure, and save a basic dataset summary.

Completed tasks:
- repository setup
- dataset loading
- initial dataset inspection
- summary file generation

## Week 2 update
This stage focused on exploratory data analysis and preprocessing.
The raw NSL-KDD dataset was inspected to understand label distributions, protocol types, service categories, and numerical feature behaviour.

Preprocessing steps completed:
- binary conversion of labels (normal vs attack)
- one-hot encoding for categorical features
- standardisation of input features
- processed datasets saved for model training

Files produced in this stage:
- EDA summary file
- label and feature distribution figures
- processed training and testing datasets

## Week 3 update
This stage introduced the first baseline ANN model for binary intrusion detection.

The processed NSL-KDD dataset was used to train a simple multilayer perceptron with:
- one hidden layer
- ReLU activation
- Adam optimiser
- early stopping
- L2 regularisation through alpha

Outputs generated:
- train, validation, and test accuracy
- classification report
- baseline training loss curve


## Week 4 update
This stage focused on evaluating the baseline ANN model in more detail.

The baseline model was assessed using:
- confusion matrix
- precision
- recall
- F1-score
- classification report

Outputs generated in this stage:
- confusion matrix figure
- evaluation summary JSON file
- prediction distribution summary
- extended classification report


## Checkpoint 5 - First Model Improvement
This stage focused on improving the first baseline ANN model.

The updated model introduced:
- a deeper architecture with two hidden layers
- stronger regularisation
- a more conservative learning rate

A direct comparison was carried out between the baseline and improved ANN models using:
- test accuracy
- precision
- recall
- F1-score

Outputs generated in this stage:
- baseline and improved metrics files
- baseline and improved classification reports
- model comparison summary
- model comparison figure

## Checkpoint 6 - Regularisation and Tuning
This stage focused on testing different ANN configurations to examine the effect of regularisation and parameter tuning.

The experiment compared several configurations with changes in:
- hidden layer size
- L2 regularisation strength (alpha)
- learning rate

The models were compared using:
- validation accuracy
- test accuracy
- precision
- recall
- F1-score

Outputs generated in this stage:
- tuning results table
- best configuration JSON file
- tuning summary text file
- accuracy comparison figure
- metric comparison figure

## Notes
This repository is being developed incrementally as part of the ANN project workflow. Later stages will include deeper evaluation, model improvement, and further comparison of performance.