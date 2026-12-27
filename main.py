import json
import time
import os

import openml
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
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
N_REPETITIONS = 5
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

MODELS = ["Random Forest", "SVM"]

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
            errors="coerce"
        ).fillna(0)

        fault_matrix["Other_Faults"] = (fault_matrix.sum(axis=1) == 0).astype(int)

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
        transformers.append(("categorical", categorical_pipeline, categorical_columns))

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

        if parameter_type == "integer":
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

        parameters[name] = decoded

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
            degree=int(parameters["degree"]),
            cache_size=1000
        )

    raise ValueError(f"Unknown model: {model_name}")


# Objective function
def evaluate_solution(vector, model_name, search_space, X_train, y_train, X_val, y_val, seed):
    parameters = decode_solution(vector, search_space)

    preprocessor = create_preprocessor(X_train)
    model = create_model(
        model_name,
        parameters,
        seed
    )

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_val)

    validation_f1 = f1_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    return -validation_f1

# Random Search
def random_search(objective, dimension, budget, seed):
    rng = np.random.default_rng(seed)

    best_solution = None
    best_score = float("inf")
    history = []

    for _ in range(budget):
        solution = rng.random(dimension)
        score = objective(solution)

        if score < best_score:
            best_score = score
            best_solution = solution.copy()

        history.append(-best_score)

    return best_solution, best_score, history

# Differential evaluation
def differential_evalutaion(objective, dimension, budget, seed, population_size=POPULATION_SIZE, F=0.8, CR=0.9):
    rng = np.random.default_rng(seed)
    population_size = min(population_size, budget)

    population = rng.random((population_size, dimension))
    scores = np.array([
        objective(individual)
        for individual in population
    ])

    history = []
    best_index = np.argmin(scores)
    history.extend([-np.min(scores)] * population_size)
    evaluations = population_size

    while evaluations < budget:
        for i in range(population_size):
            if evaluations >= budget:
                break

            candidates = [
                j for j in range(population_size)
                if j != i
            ]

            a, b, c = rng.choice(
                candidates,
                size=3,
                replace=False
            )

            # Muataion
            mutant = (population[a] + F * (population[b] - population[c]))
            mutant = np.clip(mutant, 0, 1)

            # Crossover
            trial = population[i].copy()
            random_dimension = rng.integers(dimension)

            for j in range(dimension):
                if rng.random() < CR or j == random_dimension:
                    trial[j] = mutant[j]

            trial_score = objective(trial)
            evaluations += 1

            # Selection
            if trial_score < scores[i]:
                population[i] = trial
                scores[i] = trial_score

            history.append(-np.min(scores))

    best_index = np.argmin(scores)
    
    return (population[best_index].copy(), scores[best_index], history)

# Particle swarm optimization 
def particle_swarm_optimization(
    objective,
    dimension,
    budget,
    seed,
    population_size=POPULATION_SIZE,
    w=0.7,
    c1=1.5,
    c2=1.5
):
    rng = np.random.default_rng(seed)
    population_size = min(population_size, budget)
    positions = rng.random((population_size, dimension))

    velocities = rng.uniform(-0.1, 0.1, (population_size, dimension))
    scores = np.array([objective(position) for position in positions])

    personal_best_positions = positions.copy()
    personal_best_scores = scores.copy()

    global_best_index = np.argmin(scores)
    global_best_position = positions[global_best_index].copy()
    global_best_score = scores[global_best_index]

    history = [-global_best_score] * population_size
    evaluations = population_size

    while evaluations < budget:
        for i in range(population_size):
            if evaluations >= budget:
                break

            r1 = rng.random(dimension)
            r2 = rng.random(dimension)

            velocities[i] = (
                w * velocities[i] + c1 * r1 * (personal_best_positions[i] - positions[i]) 
                + c2 * r2 * (global_best_position - positions[i]) 
            )

            positions[i] += velocities[i]
            positions[i] = np.clip(positions[i], 0, 1)

            score = objective(positions[i])
            evaluations += 1

            if score < personal_best_scores[i]:
                personal_best_scores[i] = score
                personal_best_positions[i] = (positions[i].copy())

            if score < global_best_score:
                global_best_score = score
                global_best_position = (positions[i].copy())

            history.append(-global_best_score)

    return (
        global_best_position,
        global_best_score,
        history
    )

# Optimizer seleciton
def run_optimizer(algorithm, objective, dimension, budget, seed):
    if algorithm == "Random Search":
        return random_search(objective, dimension, budget, seed)

    if algorithm == "Differential Evolution":
        return differential_evalutaion(objective, dimension, budget, seed)

    if algorithm == "Particle Swarm Optimization":
        return particle_swarm_optimization(objective, dimension, budget, seed)

    raise ValueError(f"Unknown algorithm: {algorithm}")

# Final test evaluation
def evaluate_on_test_set(model_name, parameters, X_train_val, y_train_val, X_test, y_test, seed):
    pipeline = Pipeline([
        ("preprocessing", create_preprocessor(X_train_val)),
        ("model", create_model(model_name, parameters, seed))
    ])

    pipeline.fit(X_train_val, y_train_val)
    predictions = pipeline.predict(X_test)
    test_accuracy = accuracy_score(y_test, predictions)

    test_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    return test_accuracy, test_f1

# Convergence plots
def save_convergence_plot(dataset_name, model_name, budget, repetition, histories):
    plt.figure(figsize=(9, 5))

    for algorithm, history in histories.items():
        plt.plot(
            range(1, len(history) + 1),
            history,
            label=algorithm
        )

    plt.xlabel("Number of evaluations")
    plt.ylabel("Best validation macro f1")
    plt.title(
        f"{dataset_name} - {model_name} - "
        f"Budget {budget} - Repetition {repetition + 1}"
    )
    plt.legend()

    filename = (
        f"{dataset_name.replace(' ', '_')}_"
        f"{model_name.replace(' ', '_')}_"
        f"budget_{budget}_rep_{repetition + 1}.png"
    )

    plt.savefig(os.path.join(RESULTS_DIR, filename))

    plt.close()



def main():
    all_results = []

    # Load each dataset once
    loaded_datasets = {}

    for dataset_name, dataset_id in DATASETS.items():
        loaded_datasets[dataset_name] = load_dataset(
            dataset_name,
            dataset_id
        )

    total_experiments = (len(DATASETS) * len(MODELS) * len(ALGORITHMS) * len(BUDGETS) * N_REPETITIONS)

    experiment_counter = 0

    print(f"Total optimizer runs: {total_experiments}\n")

    for dataset_name, (X, y) in loaded_datasets.items():

        for repetition in range(N_REPETITIONS):

            split_seed = RANDOM_STATE + repetition

            (
                X_train,
                X_val,
                X_test,
                y_train,
                y_val,
                y_test
            ) = split_dataset(X, y, split_seed)

            # Combining training and validation data after optimization is done
            X_train_val = pd.concat([X_train, X_val], axis=0)

            y_train_val = pd.concat([y_train, y_val], axis=0)

            for model_name in MODELS:
                search_space = SEARCH_SPACES[model_name]
                dimension = len(search_space)

                def objective(vector):
                    return evaluate_solution(
                        vector,
                        model_name,
                        search_space,
                        X_train,
                        y_train,
                        X_val,
                        y_val,
                        split_seed
                    )

                for budget in BUDGETS:
                    histories = {}

                    for algorithm_index, algorithm in enumerate(ALGORITHMS):
                        experiment_counter += 1
                        print(f"Experiment {experiment_counter} / {total_experiments}\n")
                        print(
                            f"Dataset: {dataset_name} | "
                            f"Model: {model_name} | "
                            f"Algorithm: {algorithm} | "
                            f"Budget {budget} | "
                            f"Repetition: {repetition + 1}"
                        )

                        algorithm_seed = (RANDOM_STATE + repetition * 1000 + algorithm_index * 100)
                        start_time = time.perf_counter()

                        best_solution, best_score, history = (
                            run_optimizer(
                                algorithm,
                                objective,
                                dimension,
                                budget,
                                algorithm_seed
                            )
                        )

                        runtime = (time.perf_counter() - start_time)

                        best_parameters = decode_solution(
                            best_solution,
                            search_space
                        )

                        test_accuracy, test_f1 = (
                            evaluate_on_test_set(
                                model_name,
                                best_parameters,
                                X_train_val,
                                y_train_val,
                                X_test,
                                y_test,
                                split_seed
                            )
                        )

                        best_validation_f1 = -best_score
                        histories[algorithm] = history

                        print(f"Best validation macro F1: {best_validation_f1:.4f}\n")
                        print(f"Test accuracy: {test_accuracy:.4f}\n")
                        print(f"Test macro F1: {test_f1:.4f}\n")
                        print(f"Runtime: {runtime:.2f} seconds\n")

                        all_results.append({

                                "dataset": dataset_name,
                                "model": model_name,
                                "algorithm": algorithm,
                                "budget": budget,
                                "repetition": repetition + 1,
                                "validation_macro_f1":
                                    best_validation_f1,
                                "test_accuracy":
                                    test_accuracy,
                                "test_macro_f1":
                                    test_f1,
                                "runtime_seconds":
                                    runtime,
                                "evaluations":
                                    len(history),
                                "best_hyperparameters":
                                    json.dumps(best_parameters)
                            })

                    save_convergence_plot(
                        dataset_name,
                        model_name,
                        budget,
                        repetition,
                        histories
                    )

        # Saving the results
        results_df = pd.DataFrame(all_results)

        results_df.to_csv(
            os.path.join(
                RESULTS_DIR,
                "optimization results.csv"
            ),
            index=False
        )

        summary_df = (
        results_df.groupby(
            ["dataset", "model", "algorithm", "budget"]
        ).agg({
            "validation_macro_f1": "mean",
            "test_accuracy": "mean",
            "test_macro_f1": "mean",
            "runtime_seconds": "mean"
        }).reset_index())

        summary_df.to_csv(
            os.path.join(
                RESULTS_DIR,
                "summary_results.csv"
            ),
            index=False
        )

        print("\nSummary: ")
        print(summary_df.to_string(index=False))
        print(f"\nResults saved in '{RESULTS_DIR}' folder")


if __name__ == "__main__":
    main()
