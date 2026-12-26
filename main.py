import json
import time
import os

import openml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC


# Configuration
RANDOM_STATE = 42
BUDGETS = [25, 50, 100]
POPULATION_SIZE = 10
N_REPETITIONS = 1
MAX_SAMPLES_PER_DATASET = 8000

# Set the directory for the project results
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# Data configuration
DATASETS = {
    "Steel Plates Faults": 1504,
    "Bank Marketing": 1461,
    "Mushroom": 24
}

MODELS = ["Random Forset", "SVM"]

ALGORITHMS = [
    "Random Search",
    "Differential Evolution",
    "Particle Swarm Optimization"
]

# Loading the dataset
def load_dataset(dataset_name, dataset_id):
    print(f"Loading {dataset_name} with OpenML ID: {dataset_id}\n")

    dataset = openml.datasets.get_dataset(dataset_id)
    target_name = dataset.default_target_attribute

    if isinstance(target_name, (list, tuple)):
        target_name = target_name[0]

    if not target_name:
        raise ValueError(f"No dwefault target attribute found for {dataset_name}")

    X, y, _, _ = dataset.get_data(
        target=target_name,
        dataset_format="dataframe"
    )

    X = X.copy()
    y = y.copy()

    # Steel Plates Faults handling 
    if dataset_id == 1504:
        # fault types
        fault_columns = ["V28", "V29", "V30", "V31", "V32", "V33"]

        if not all(col in X.columns for col in fault_columns):
            raise ValueError("Unexpected Steel Plates Faults columns. Could not reconstruct target")

        fault_matrix = X[fault_columns].apply(
            pd.to_numeric,
            error="coerce"
        ).fillna

        fault_matrix["Other_Faults"] = pd.to_numeric(
            y,
            errors="coerce"
        ).fillna(0).to_numpy()

        fault_names = [
            "Pastry",
            "Z_Scratch",
            "K_Scatch",
            "Stains",
            "Dirtiness",
            "Bumps",
            "Other_Faults"
        ]

        # Convert the seven binary indicators inot one class label
        class_indices = np.argmax(
            fault_matrix.to_numpy(),
            axis=1
        )

        y = pd.Series(
            [fault_names[i] for i in class_indices],
            index=X.index,
            name="fault_type"
        )

        # Remove all class-indicator columns from the input features
        X = X.drop(columns=fault_columns)

    # Replace common missing-value markers
    X = X.replace("?", np.nan)
    y = y.replace("?", np.nan)

    # Remove rows with missing targets
    valid_rows = y.notna()

    X = X.loc[valid_rows].copy()
    y = y.loc[valid_rows].copy()

    # Remove colums that contain only missing values
    X = X.dropna(axis=1, how="all")

    # Convert target to string labels
    y = y.astype(str)

    # Optional stratified sampling for computational efficiency
    if (MAX_SAMPLES_PER_DATASET is not None and len(X) > MAX_SAMPLES_PER_DATASET):
        X, _, y, _ = train_test_split(
            X,
            y,
            train_size=MAX_SAMPLES_PER_DATASET,
            stratify=y,
            random_state=RANDOM_STATE
        )

    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)

    print(f"Dataset shape: {X.shape}\n")
    print(f"Number of classes: {y.nunique()}\n")
    print("Class distribution: ")
    print(y.value_counts())

    return X, y

# Training, validation and test split

def split_dataset(X, y, seed):
    # Initial split
    # 80% training + validation
    # 20% testing
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=seed
    )

    # Final proportions: 
    # 64% train
    # 16% validation
    # 20% testing
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.20,
        stratify=y_train_val,
        random_state=seed
    )

    return(
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    )

# Processsing the data
def create_preprocessor(X):

    numerical_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = [
        col for col in X.columns if col not in numerical_columns
    ]

    transformers = []
    if numerical_columns:
        numerical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        transformers.append(("numerical", numerical_pipeline, numerical_columns))

    if categorical_columns:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ])

    return ColumnTransformer(transformers=transformers)

# Hyperparameter search spaces
SEARCH_SPACES = {
    "Random Forest": [
        {
            "name": "n_estimators",
            "type": "integer",
            "low": 50,
            "high": 300
        },
        {
            "name": "max_depth",
            "type": "categorical",
            "values": [None, 5, 10, 20, 30]
        },
        {
            "name": "min_samples_split",
            "type": "integer",
            "low": 2,
            "high": 100
        },
        {
            "name": "max_features",
            "type": "categorical",
            "values": ["sqrt", "log2", None]
        }
    ],

    "SVM": [
         {
            "name": "C",
            "type": "continuous_log",
            "low": 0.01,
            "high": 100
        },

        {
            "name": "gamma",
            "type": "continuous_log",
            "low": 0.0001,
            "high": 1
        },

        {
            "name": "kernel",
            "type": "categorical",
            "values": ["rbf", "linear", "poly"]
        },

        {
            "name": "degree",
            "type": "integer",
            "low": 2,
            "high": 5
        }
    ]
}

# Normalized solutions decoding
def decode_solution(vector, search_space):
    parameters = {}

    for value, parameter in zip(vector, search_space):
        value = float(np.clip(value, 0, 1))

        name = parameter["name"]
        parameter_type = parameter["type"]

        if parameter_type == "'integer":
            decoded = round(
                parameter["low"] + value * (parameter["high"] - parameter["low"])
            )
        elif parameter_type == "continuous_log":
            log_low = np.log10(parameter["low"])
            log_high = np.log10(parameter["high"])

            decoded = 10 ** (log_low + value * (log_high - log_low))
        elif parameter_type == "categorical":
            values = parameter["values"]
            index = min(int(value * len(values)), len(values) - 1)
            decoded = values[index]
        else:
            raise ValueError(f"Unknown parameter type {parameter_type}")

        parameters["name"] = decoded

    return parameters

# Model creation
def create_model(model_name, parameters, seed):
    if model_name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=int(parameters["n_estimators"]),
            max_depth=parameters["max_depth"],
            min_samples_split=int(parameters["min_samples_split"]),
            max_features=parameters["max_features"],
            random_state=seed,
            n_jobs=-1
        )

    if model_name == "SVM":
        return SVC(
            C=float(parameters["C"]),
            gamma=float(parameters["gamma"]),
            kernel=parameters["kernel"],
            degree=int(parameters["kernel"]),
            cache_size=1000
        )

    raise ValueError(f"Unknown model: {model_name}")