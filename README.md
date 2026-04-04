# ANN Intrusion Detection

This project applies Artificial Neural Network (ANN) models to binary intrusion detection in cybersecurity using the NSL-KDD dataset.

The coursework is based on the case study of intrusion detection in cybersecurity, where the main objective is to preprocess the dataset, train ANN models, and evaluate detection performance.

## Project overview
The project focuses on binary classification, where network traffic records are grouped into:
- normal
- attack

The repository has been developed incrementally to support the coursework report, GitHub assessment requirements, and final presentation.

## Repository structure
- `data/raw` - original dataset files
- `data/processed` - processed dataset files stored locally
- `src` - source code for loading data, EDA, preprocessing, training, evaluation, and tuning
- `results/figures` - generated figures
- `results/metrics` - generated summaries, metrics, and reports
- `notebooks` - optional exploratory files

## Dataset files
The NSL-KDD dataset files should be placed locally in:

- `data/raw/KDDTrain+.txt`
- `data/raw/KDDTest+.txt`

## Coursework workflow
The project is being developed in two coursework directions:

- **Part A (Human-Guided ANN Model)**  
  Initial dataset preparation, baseline ANN design, implementation, and evaluation.

- **Part B (GenAI-Assisted ANN Development)**  
  Model improvement, tuning experiments, and structured comparison of results.

## How to run

1. Run dataset loading and inspection:
   - `python src/load_data.py`

2. Run exploratory data analysis:
   - `python src/eda.py`

3. Run preprocessing:
   - `python src/preprocess.py`

4. Run baseline ANN model:
   - `python src/train_baseline.py`

5. Run baseline ANN evaluation:
   - `python src/evaluate_baseline.py`

6. Run first model improvement:
   - `python src/compare_baseline_improved.py`

7. Run regularisation and tuning:
   - `python src/tune_regularisation.py`

## Current progress
- project setup
- dataset loading
- initial dataset inspection
- exploratory data analysis (EDA)
- binary label preprocessing
- categorical encoding and feature scaling
- baseline ANN / MLP model training
- baseline ANN evaluation
- first model improvement
- regularisation and tuning

## Week 1 update
This stage focused on setting up the project repository and loading the NSL-KDD dataset. A data loading script was implemented to inspect the training and testing files, display dataset structure, and save a basic dataset summary.

Completed tasks:
- repository setup
- dataset loading
- initial dataset inspection
- summary file generation

## Week 2 update
This stage focused on exploratory data analysis and preprocessing. The raw NSL-KDD dataset was inspected to understand label distributions, protocol types, service categories, and numerical feature behaviour.

Preprocessing steps completed:
- binary conversion of labels (normal vs attack)
- one-hot encoding for categorical features
- standardisation of input features
- processed datasets saved locally for model training

Files produced in this stage:
- EDA summary file
- label and feature distribution figures
- preprocessing summary file

## Week 3 update
This stage introduced the first baseline ANN model for binary intrusion detection.

The processed NSL-KDD dataset was used to train a simple multilayer perceptron (MLP) with:
- one hidden layer
- ReLU activation
- Adam optimiser
- early stopping
- L2 regularisation through alpha

Outputs generated in this stage:
- train, validation, and test accuracy
- classification report
- baseline metrics JSON file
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
- L2 regularisation strength (`alpha`)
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

## Key outputs
Important generated outputs include:
- dataset summary files
- EDA figures
- preprocessing summaries
- baseline ANN results
- confusion matrix and evaluation summaries
- improved model comparison files
- tuning results and best configuration files

## Checkpoint 7 - Final Result Comparison and Analysis
This stage focused on comparing the main ANN models developed in the project.

The following models were summarised and compared:
- baseline ANN
- improved ANN
- tuned ANN

The final comparison included:
- train, validation, and test accuracy
- precision
- recall
- F1-score

Outputs generated in this stage:
- final comparison CSV file
- final summary text file
- final accuracy comparison figure
- final metric comparison figure

## Checkpoint 8 - Uncertainty and Ambiguity Analysis
This stage focused on identifying uncertain or potentially ambiguous predictions made by the ANN model.

The best tuned ANN configuration was used to generate prediction probabilities on the test set. Confidence values were derived from the distance between predicted probabilities and the decision boundary.

This stage produced:
- an uncertainty summary file
- a list of the most uncertain prediction samples
- a confidence distribution histogram

## Final repository notes
The repository is organised to support the coursework workflow from dataset preparation to model comparison and uncertainty analysis.

The codebase includes:
- shared scripts for loading, EDA, and preprocessing
- Part A baseline ANN scripts
- Part B improvement, tuning, comparison, and uncertainty analysis scripts

The results folder contains:
- EDA outputs
- baseline and evaluation outputs
- tuning outputs
- final comparison files
- uncertainty analysis files


## Notes
This repository is being developed incrementally as part of the 6009CMD Artificial Neural Networks coursework. Later stages will include final comparison, reflective discussion, report alignment, and final repository cleanup.