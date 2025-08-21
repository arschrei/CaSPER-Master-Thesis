import numpy as np
import pandas as pd
import json
from sklearn.model_selection import train_test_split

# Function to load configuration from JSON file
def load_config(file_path='config.json'):
    """
    Load configuration from a JSON file.
    Args:
        file_path (str): Path to the JSON configuration file.
    Returns:
        dict: Configuration dictionary containing model size, probabilities, and weights_Y.
    """
    with open(file_path, 'r') as f:
        config = json.load(f)

    # Extract parts for clarity
    model_size = config['model_size']
    probabilities = config['probabilities']
    weights_Y = config['weights_Y']

    return {
        'model_size': model_size,
        'probabilities': probabilities,
        'weights_Y': weights_Y
    }

# Sigmoid function
def sigmoid(x):
        """
        Sigmoid activation function.
        Args:
                x (float or np.ndarray): Input value(s).
        Returns:
                float or np.ndarray: Sigmoid of the input value(s).
        """
        return 1 / (1 + np.exp(-x))

# Function to create a synthetic dataset based on the defined causal model
def create_synthetic_dataset(save=True):
        """
        Create a synthetic dataset based on the defined causal model.
        The dataset includes sensitive attributes, observed variables, and a target variable.
        The data is saved to CSV files for training and testing purposes.
        """
        # ----------------- (1) Read defined Parameters -----------------
        # Load configurations from JSON file
        config = load_config()

        # Sample size
        model_size = config['model_size']

        # Probabilities of exogenous Bernoulli variables
        p_A1 = config['probabilities']['p_A1']
        p_A2 = config['probabilities']['p_A2']
        p_U = config['probabilities']['p_U']
        p_U_X1 = config['probabilities']['p_U_X1']
        p_U_X2 = config['probabilities']['p_U_X2']
        p_U_X4 = config['probabilities']['p_U_X4']
        p_U_M = config['probabilities']['p_U_M']

        # Weights of attributes in the linear model
        weights_Y = config['weights_Y']

        # ----------------- (2) Generate Data -----------------

        # Random seed
        np.random.seed(42)

        # Generate unobserved variables
        U_X1 = np.random.binomial(1, p_U_X1, size=model_size)
        U_X2 = np.random.binomial(1, p_U_X2, size=model_size)
        U_X3 = np.random.uniform(0, 1, size=model_size)
        U_X4 = np.random.binomial(1, p_U_X4, size=model_size)
        U_M = np.random.binomial(1, p_U_M, size=model_size)
        U = np.random.binomial(1, p_U, size=model_size)
        U_Y = np.random.uniform(0, 1, size=model_size)

        # Generate observed variables

        # Sensitive attributes (root nodes)
        A1 = np.random.binomial(1, p_A1, size=model_size)
        A2 = np.random.binomial(1, p_A2, size=model_size)

        # Causal relationships

        # X1 is influenced by A1 and U_X1
        X1 = [a1*u_x1 for a1, u_x1 in zip(A1, U_X1)]

        # X2 is influenced by A1 and U_X2
        X2 = [0 if a1 == 0 and u_x2 == 0 else 2 if a1 == 0 and u_x2 == 1
                else 1 for a1, u_x2 in zip(A1, U_X2)]

        # X3 is influenced by A2 and U_X3
        X3 = [1 if u_x3 < sigmoid(3*a2 - 1) else 0 for a2, u_x3 in zip(A2, U_X3)]

        # M is influenced by A2, U_M, and U
        M = [a2 + u_m + u for a2, u_m, u in zip(A2, U_M, U)]

        # X4 is influenced by M, U_X4, and U
        X4 = [2*m - u_x4 + u + 1 for m, u_x4, u in zip(M, U_X4, U)]

        # Y is influenced by A1, A2, X1, X2, X3, X4, and U_Y
        Y = [1 if u_y < sigmoid(sum(w*x for w, x in zip(weights_Y, [a1, a2, x1, x2, x3, x4])))
                else 0 for a1, a2, x1, x2, x3, x4, u_y
                in zip(A1, A2, X1, X2, X3, X4, U_Y)]

        # ----------------- (3) Create DataFrame -----------------

        # Create a DataFrame with the generated data
        data = pd.DataFrame({
        'A1': A1,
        'A2': A2,
        'X1': X1,
        'X2': X2,
        'X3': X3,
        'X4': X4,
        'M': M,
        'Y': Y
        })

        # Split into train and test datasets
        train_df, test_df = train_test_split(data, test_size=0.2, random_state=42)

        if save:
                # Save the DataFrame to a CSV file
                data.to_csv('data\\data.csv', index=False)
                # Save split datasets to CSV files
                train_df.to_csv("data\\data_train.csv", index=False)
                test_df.to_csv("data\\data_test.csv", index=False)

        return data, train_df, test_df

if __name__ == "__main__":   
        # Generate and save the synthetic dataset
        data, train_df, test_df = create_synthetic_dataset(save=True)
        print(f"[INFO] Generated and saved 'data.csv', 'data_train.csv', and 'data_test.csv' successfully.")