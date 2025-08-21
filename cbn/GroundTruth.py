from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from itertools import product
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

# Function to generate the ground truth Causal Bayesian Network (CBN) model
def CBN_ground_truth(df, save=True):
    """
    Generate the ground truth CBN model based on the provided dataset and configuration.
    Parameters:
    df (pd.DataFrame): The dataset containing the observed variables.
    save (bool): Whether to save the model to a file. Default is True.
    Returns:
    model (DiscreteBayesianNetwork): The generated ground truth CBN model.
    """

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

    # Define the relationships between observed variables
    rel_observed = [('A1', 'Y'), ('A1', 'X1'), ('A1', 'X2'), ('X1', 'Y'),
                    ('X2', 'Y'), ('A2', 'Y'), ('A2', 'X3'), ('A2', 'M'),
                    ('X3', 'Y'), ('M', 'X4'), ('X4', 'Y')]

    # Create a Bayesian Network model
    model = DiscreteBayesianNetwork(rel_observed)
    model.name='CBN_ground_truth'

    # Define the CPDs for the model
    
    # Conditional Probability Distribution (CPD) for A1
    cpd_A1 = TabularCPD(variable='A1', variable_card=2, values=[[p_A1], [1 - p_A1]])
    # Conditional Probability Distribution (CPD) for A2
    cpd_A2 = TabularCPD(variable='A2', variable_card=2, values=[[p_A2], [1 - p_A2]])

    # Conditional Probability Distribution (CPD) for X1
    cpd_X1 = TabularCPD(variable='X1', variable_card=2, values=[[1, 1-p_U_X1], [0,p_U_X1]],
                        evidence=['A1'], evidence_card=[2])

    # Conditional Probability Distribution (CPD) for X2
    cpd_X2 = TabularCPD(variable='X2', variable_card=3, values=[[1-p_U_X2, 0], [0, 1],
                            [p_U_X2, 0]],
                        evidence=['A1'], evidence_card=[2])

    # Conditional Probability Distribution (CPD) for X3
    cpd_X3 = TabularCPD(variable='X3', variable_card=2, values=[[sigmoid(1), sigmoid(-2)],
                        [sigmoid(-1), sigmoid(2)]], evidence=['A2'], evidence_card=[2])

    # Conditional Probability Distribution (CPD) for M
    cpd_M = TabularCPD(variable='M', variable_card=4, values=[[(1-p_U_M)*(1-p_U), 0],
                        [(1-p_U_M)*p_U + p_U_M * (1-p_U), (1-p_U_M)*(1-p_U)],
                        [p_U_M * p_U, (1-p_U_M)*p_U + p_U_M * (1-p_U)], [0, p_U_M * p_U]],
                        evidence=['A2'], evidence_card=[2])

    # Conditional Probability Distribution (CPD) for X4
    q_1 = (1 - p_A2) * (1-p_U_M) * (1-p_U) * (1-p_U_X4)
    q_2 = (1 - p_A2) * (1-p_U_M) * (1-p_U) * p_U_X4
    q_3 = (1 - p_A2) * (1-p_U_M) * p_U * (1-p_U_X4)
    q_4 = (1 - p_A2) * (1-p_U_M) * p_U * p_U_X4
    q_5 = (1 - p_A2) * p_U_M * (1-p_U) * (1-p_U_X4)
    q_6 = (1 - p_A2) * p_U_M * (1-p_U) * p_U_X4
    q_7 = (1 - p_A2) * p_U_M * p_U * (1-p_U_X4)
    q_8 = (1 - p_A2) * p_U_M * p_U * p_U_X4
    q_9 = p_A2 * (1-p_U_M) * (1-p_U) * (1-p_U_X4)
    q_10 = p_A2 * (1-p_U_M) * (1-p_U) * p_U_X4
    q_11 = p_A2 * (1-p_U_M) * p_U * (1-p_U_X4)
    q_12 = p_A2 * (1-p_U_M) * p_U * p_U_X4
    q_13 = p_A2 * p_U_M * (1-p_U) * (1-p_U_X4)
    q_14 = p_A2 * p_U_M * (1-p_U) * p_U_X4
    q_15 = p_A2 * p_U_M * p_U * (1-p_U_X4)
    q_16 = p_A2 * p_U_M * p_U * p_U_X4


    cpd_X4 = TabularCPD(variable='X4', variable_card=9, values=[[q_2 / (q_1 + q_2), 0, 0, 0],
                        [q_1 / (q_1 + q_2), 0, 0, 0], [0, (q_6 + q_10) / (q_3 + q_4 + q_5 + q_6 + q_9 + q_10), 0, 0],
                        [0, (q_4 + q_5 + q_9) / (q_3 + q_4 + q_5 + q_6 + q_9 + q_10), 0, 0],
                        [0, q_3 / (q_3 + q_4 + q_5 + q_6 + q_9 + q_10), q_14 / (q_7 + q_8 + q_11 + q_12 + q_13 + q_14), 0],
                        [0, 0, (q_8 + q_12 + q_13) / (q_7 + q_8 + q_11 + q_12 + q_13 + q_14), 0],
                        [0, 0, (q_7 + q_11) / (q_7 + q_8 + q_11 + q_12 + q_13 + q_14), 0],
                        [0, 0, 0, q_16 / (q_15 + q_16)], [0, 0, 0, q_15 / (q_15 + q_16)]],
                        evidence=['M'], evidence_card=[4])

    # Conditional Probability Distribution (CPD) for Y
    parents_Y = ['A1', 'A2', 'X1', 'X2', 'X3', 'X4']
    parent_card = [np.unique(df[parent].values).size for parent in parents_Y] # [2, 2, 2, 3, 2, 9]

    # Generate all combinations of parent values
    parent_combinations = list(product(*[range(card) for card in parent_card]))

    # Filter valid combinations based on the dataset
    valid_parent_combinations = list(set((a1, a2, x1, x2, x3, x4) for a1, a2, x1, x2, x3, x4, y
                                        in df[parents_Y + ['Y']].values.tolist()))
    
    # Initialize probabilities for P( Y = 1 | parents)
    p_y1 = []
    # Calculate P( Y = 1 | parents) 
    for vals in parent_combinations:
        # P( Y = 1 | parents) = sigmoid(linear_function(parents)) for each valid combination of parent values
        if vals in valid_parent_combinations:
            linear_sum = sum(w * x for w, x in zip(weights_Y, vals))
            prob = sigmoid(linear_sum)
            p_y1.append(prob)
        # If the combination is not in the data, set P( Y = 1 | parents) to 0.5
        else:
            p_y1.append(0.5)

    # P( Y = 0 | parents) = 1 - P( Y = 1 | parents)
    p_y0 = [1 - p for p in p_y1]
    # Format for TabularCPD
    cpd_table = [p_y0, p_y1]

    cpd_Y = TabularCPD(variable='Y', variable_card=2, values=cpd_table, evidence=parents_Y, evidence_card=parent_card)

    # Add CPDs to model
    model.add_cpds(cpd_A1, cpd_A2, cpd_M, cpd_X1, cpd_X2, cpd_X3, cpd_X4, cpd_Y)

    # Check if the model is valid
    assert model.check_model()

    # Save model to file or return it
    if save:
        model.save('results\\cbns\\CBN_gt.bif', filetype='bif')

    return model