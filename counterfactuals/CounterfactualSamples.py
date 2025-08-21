import pandas as pd
import numpy as np
import json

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

# Function to generate counterfactual samples based on the given parameters
def generate_cf_samples(data, sensitive_attr, position):
    """
    Generate counterfactual samples based on the given parameters.
    Args:
        data(pd.DataFrame): DataFrame containing the original dataset.
        sensitive_attr (str): Sensitive attribute to base the counterfactuals on ('A1' or 'A2').
        position (int): Position in the dataset to generate counterfactuals for.
    Returns:
        pd.DataFrame: DataFrame containing the counterfactual samples.
    Raises:
        ValueError: If the sensitive attribute is not 'A1' or 'A2'.
    """
    # Read the data
    obs_ind = data.iloc[position:position+1].to_dict(orient='records')[0]

    # ----------------- (1) Read defined Parameters -----------------

    # Load configurations from JSON file
    config = load_config()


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

    # Sample size
    sample_size = int(config['model_size'] * 0.2)

    np.random.seed(42)

    # Initialize dataframe
    data = pd.DataFrame(index=range(sample_size))

    # Different counterfactual generation based on sensitive attribute
    if sensitive_attr == 'A1':
        data['A1_cf'] = [1 - obs_ind['A1'] for _ in range(sample_size)]
        data['A2_cf'] = [obs_ind['A2'] for _ in range(sample_size)]
        data['X3_cf'] = [obs_ind['X3'] for _ in range(sample_size)]
        data['X4_cf'] = [obs_ind['X4'] for _ in range(sample_size)]
        data['M_cf'] = [obs_ind['M'] for _ in range(sample_size)]

        # Counterfactuals for X1
        if obs_ind['A1'] == 1 and obs_ind['X1'] == 0:
            p_U_X1_cf = 0
        elif obs_ind['X1'] == 1:
            p_U_X1_cf = 1
        else:
            p_U_X1_cf = p_U_X1
        
        data['U_X1_cf'] = np.random.binomial(1, p_U_X1_cf, sample_size)

        data['X1_cf'] = [obs_ind['A1'] * u_x1 for u_x1 in data['U_X1_cf']]

        data.drop(columns=['U_X1_cf'], inplace=True)


        # Counterfactuals for X2
        if obs_ind['A1'] == 0 and obs_ind['X2'] == 0:
            p_U_X2_cf = 0
        elif obs_ind['A1'] == 0 and obs_ind['X2'] == 2:
            p_U_X2_cf = 1
        else:
            p_U_X2_cf = p_U_X2

        
        data['U_X2_cf'] = np.random.binomial(1, p_U_X2_cf, sample_size)

        data['X2_cf'] = [0 if a1 == 0 and u_x2 == 0
                            else 2 if a1 == 0 and u_x2 == 1
                            else 1 for a1, u_x2 in zip(data['A1_cf'], data['U_X2_cf'])]
        
        data.drop(columns=['U_X2_cf'], inplace=True)

        # Reorder columns
        data = data[['A1_cf', 'A2_cf', 'X1_cf', 'X2_cf', 'X3_cf', 'X4_cf', 'M_cf']]



    elif sensitive_attr == 'A2':
        data['A1_cf'] = [obs_ind['A1'] for _ in range(sample_size)]
        data['A2_cf'] = [1 - obs_ind['A2'] for _ in range(sample_size)]
        data['X1_cf'] = [obs_ind['X1'] for _ in range(sample_size)]
        data['X2_cf'] = [obs_ind['X2'] for _ in range(sample_size)]

        # Counterfactuals for X3
        p_U_X3_cf_bound = sigmoid(3 * obs_ind['A2'] - 1)

        if obs_ind['X3'] == 1:
            data['U_X3_cf'] = np.random.uniform(0, p_U_X3_cf_bound, sample_size)

        elif obs_ind['X3'] == 0:
            data['U_X3_cf'] = np.random.uniform(p_U_X3_cf_bound, 1, sample_size)

        data['X3_cf'] = [1 if obs_ind['X3'] == 1 and u_x3_cf < sigmoid(3*a2_cf - 1) * sigmoid(3*obs_ind['A2'] - 1)
                         else 1 if obs_ind['X3'] == 0 and u_x3_cf < sigmoid(3*a2_cf - 1) * (1 - sigmoid(3*obs_ind['A2'] - 1)) + sigmoid(3*obs_ind['A2'] - 1)
                         else 0 for u_x3_cf, a2_cf in zip(data['U_X3_cf'], data['A2_cf'])]
        
        data.drop(columns=['U_X3_cf'], inplace=True)

        # Unobserved variable U
        if obs_ind['M'] == obs_ind['A2'] or obs_ind['X4'] == 2 * obs_ind['M']:
            p_U_cf = 0
        elif (obs_ind['M'] == 2 and obs_ind['A2'] == 1) or obs_ind['X4'] == 2 * obs_ind['M'] + 2:
            p_U_cf = 1
        else:
            p_U_cf = p_U

        data['U_cf'] = np.random.binomial(1, p_U_cf, sample_size)

        # Counterfactuals for M
        if obs_ind['M'] == obs_ind['A2']:
            p_U_M_cf = 0
        elif obs_ind['M'] == 2 and obs_ind['A2'] == 0:
            p_U_M_cf = 1
        else:
            p_U_M_cf = p_U_M

        data['U_M_cf'] = np.random.binomial(1, p_U_M_cf, sample_size)

        
        data['M_cf'] = [a2 + u_m + u for a2, u_m, u
                        in zip(data['A2_cf'], data['U_M_cf'], data['U_cf'])]

        # Counterfactuals for X4
        if obs_ind['X4'] == 2 * obs_ind['M'] + 2:
            p_U_X4_cf = 0
        elif obs_ind['X4'] == 2 * obs_ind['M']:
            p_U_X4_cf = 1
        else:
            p_U_X4_cf = p_U_X4

        data['U_X4_cf'] = np.random.binomial(1, p_U_X4_cf, sample_size)

        data['X4_cf'] = [2*m - u_x4 + u + 1 for m, u_x4, u
                        in zip(data['M_cf'], data['U_X4_cf'], data['U_cf'])]
        
        data.drop(columns=['U_M_cf', 'U_X4_cf', 'U_cf'], inplace=True)


    # Counterfactuals for Y
    U_Y_cf_bound = sigmoid(sum(w*x for w, x in zip(weights_Y, [obs_ind['A1'], obs_ind['A2'], obs_ind['X1'],
                                                               obs_ind['X2'], obs_ind['X3'], obs_ind['X4']])))
    
    if obs_ind['Y'] == 1:
        data['U_Y_cf'] = np.random.uniform(0, U_Y_cf_bound, sample_size)
        data['Y_cf'] = [1 if u_y_cf < sigmoid(sum(w*x for w, x in zip(weights_Y, [a1_cf, a2_cf, x1_cf, x2_cf, x3_cf, x4_cf])))
                        * U_Y_cf_bound else 0 for u_y_cf, a1_cf, a2_cf, x1_cf, x2_cf, x3_cf, x4_cf
                        in zip(data['U_Y_cf'], data['A1_cf'], data['A2_cf'], data['X1_cf'], data['X2_cf'], data['X3_cf'], data['X4_cf'])]

    elif obs_ind['Y'] == 0:
        data['U_Y_cf'] = np.random.uniform(U_Y_cf_bound, 1, sample_size)
        data['Y_cf'] = [1 if u_y_cf < sigmoid(sum(w*x for w, x in zip(weights_Y, [a1_cf, a2_cf, x1_cf, x2_cf, x3_cf, x4_cf])))
                        * (1 - U_Y_cf_bound) + U_Y_cf_bound else 0 for u_y_cf, a1_cf, a2_cf, x1_cf, x2_cf, x3_cf, x4_cf
                        in zip(data['U_Y_cf'], data['A1_cf'], data['A2_cf'], data['X1_cf'], data['X2_cf'], data['X3_cf'], data['X4_cf'])]
        
    data.drop(columns=['U_Y_cf'], inplace=True)

    # Rename columns to match the expected output
    data = data[['A1_cf', 'A2_cf', 'X1_cf', 'X2_cf', 'X3_cf', 'X4_cf', 'M_cf', 'Y_cf']]

    data.rename(columns={
        'A1_cf': 'A1',
        'A2_cf': 'A2',
        'X1_cf': 'X1',
        'X2_cf': 'X2',
        'X3_cf': 'X3',
        'X4_cf': 'X4',
        'M_cf': 'M',
        'Y_cf': 'Y'
    }, inplace=True)


    return data

    
if __name__ == "__main__":
    # Example usage
    data_path = 'data/data_test.csv'
    sensitive_attr = 'A1'
    position = 0
    data = generate_cf_samples(data_path, sensitive_attr, position)
    print(data.head())