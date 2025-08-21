import numpy as np
from scipy.stats import entropy
from pgmpy.models import BayesianNetwork
from pgmpy.factors.discrete import TabularCPD


def compare_cpds(cpd1: TabularCPD, cpd2: TabularCPD):
    """
    Compare two CPDs and return a dictionary with comparison metrics:
    - Mean Absolute Difference (MAD)
    - Root Mean Square Error (RMSE)
    - Kullback-Leibler Divergence (KL Divergence)
    Parameters:
    - cpd1: First TabularCPD object
    - cpd2: Second TabularCPD object
    Returns:
    - A dictionary with MAD, RMSE, and KL Divergence
    """
    # Make sure CPDs are for the same variable
    assert cpd1.variable == cpd2.variable, "CPDs are for different variables"
    
    # Get values as numpy arrays (shape: variable_card x product of evidence_card)
    vals1 = cpd1.get_values()
    vals2 = cpd2.get_values()
    
    # Flatten to 1D for comparison
    vals1 = vals1.flatten()
    vals2 = vals2.flatten()
    
    # Mean absolute difference
    mad = np.mean(np.abs(vals1 - vals2))
    
    # Root Mean Square Error
    rmse = np.sqrt(np.mean((vals1 - vals2)**2))
    
    # KL divergence (add small epsilon to avoid log(0))
    epsilon = 1e-10
    vals1_safe = vals1 + epsilon
    vals2_safe = vals2 + epsilon
    kl_div = entropy(vals1_safe, vals2_safe)
    
    return {"MAD": mad, "RMSE": rmse, "KL Divergence": kl_div}

def compare_models_cpds(model1: BayesianNetwork, model2: BayesianNetwork):
    """
    Compare the CPDs of two Bayesian Network models.
    Parameters:
    - model1: First BayesianNetwork object
    - model2: Second BayesianNetwork object
    Returns:
    - A dictionary with comparison results for each variable's CPD
    """
    results = {}
    # Loop through CPDs in model1 and compare with model2
    for cpd1 in model1.get_cpds():
        var = cpd1.variable
        cpd2 = model2.get_cpds(var)
        # Check if the variable exists in model2
        if cpd2 is None:
            print(f"Variable {var} missing in model2")
            continue
        # Compare the CPDs
        results[var] = compare_cpds(cpd1, cpd2)
    return results