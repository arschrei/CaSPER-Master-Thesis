from itertools import product
import pandas as pd
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.estimators import MaximumLikelihoodEstimator

def compute_categorical_cpd(df, child_var, parent_vars=None, child_card=None, parent_card=None, smoothing=0):
    """
    Computes CPD for a categorical variable, optionally conditioned on parents.

    Parameters:
    - df: pandas DataFrame
    - child_var: str, name of the child variable
    - parent_vars: list of str, names of parent variables (can be empty)
    - child_card: int, number of categories of the child variable (optional)
    - parent_card: list of int, cardinalities of parent variables (optional)
    - smoothing: int, Laplace smoothing parameter (set to 0 to disable)

    Returns:
    - cpd_table: list of lists where each inner list is P( Y = y | parents) for y in range(child_card)
    """
    # If no child_card is specified, determine it from the data
    if child_card is None:
        # Automatically determine the number of categories for the child variable
        child_card = df[child_var].nunique()
    
    # If no parent variables are specified, compute marginal distribution
    if not parent_vars:
        # If no parents, compute marginal distribution
        counts = df[child_var].value_counts().to_dict()
        total = sum(counts.get(y, 0) for y in range(child_card))
        # Apply Laplace smoothing if specified
        if smoothing > 0:
            total += smoothing * child_card
        cpd_table = []
        # Create a probability table for the child variable
        for y in range(child_card):
            count = counts.get(y, 0)
            prob = (count + smoothing) / total if total > 0 else 0
            cpd_table.append([prob])
        return cpd_table

    # If parent_card is not specified, determine it from the data
    if parent_card is None:
        parent_card = [df[col].nunique() for col in parent_vars]

    # Create a table for the conditional probabilities
    parent_combinations = list(product(*[range(card) for card in parent_card]))
    cpd_table = [[] for _ in range(child_card)]

    # Iterate over all combinations of parent values
    # and compute the conditional probabilities for the child variable
    for combo in parent_combinations:
        mask = (df[parent_vars] == pd.Series(combo, index=parent_vars)).all(axis=1)
        subset = df[mask]
        counts = subset[child_var].value_counts().to_dict()
        total = sum(counts.get(y, 0) for y in range(child_card))
        if smoothing > 0:
            total += smoothing * child_card
        # Create a probability distribution for the child variable given the parent combination
        probs = [(counts.get(y, 0) + smoothing) for y in range(child_card)]
        prob_sum = sum(probs)
        # Normalize the probabilities
        for y_val in range(child_card):
            prob = probs[y_val] / prob_sum if prob_sum > 0 else 1.0 / child_card
            cpd_table[y_val].append(prob)

    return cpd_table

def CBN_MLE(df, save=True, smoothing=0):
    """
    Computes the Maximum Likelihood Estimation (MLE) for a CBN using count-based method.
    Parameters:
    - df: pandas DataFrame containing the data
    - save: bool, whether to save the model to a file
    - smoothing: int, Laplace smoothing parameter (set to 0 to disable)
    Returns:
    - model: pgmpy.models.DiscreteBayesianNetwork object
    """
    # Define the relationships between observed variables
    rel_observed = [('A1', 'Y'), ('A1', 'X1'), ('A1', 'X2'), ('X1', 'Y'),
                    ('X2', 'Y'), ('A2', 'Y'), ('A2', 'X3'), ('A2', 'M'),
                    ('X3', 'Y'), ('M', 'X4'), ('X4', 'Y')]


    # Create a Bayesian Network model
    model = DiscreteBayesianNetwork(rel_observed)
    model.name='CBN_MLE_count'

    # Define the CPDs for the model   
    # Conditional Probability Distribution (CPD) for A1
    cpd_A1 = TabularCPD(variable='A1', variable_card=2,
                    values=compute_categorical_cpd(df, 'A1', parent_vars=None, child_card=2,
                                                   smoothing=smoothing),
                                                   evidence=None, evidence_card=None)
    
    # Conditional Probability Distribution (CPD) for A2
    cpd_A2 = TabularCPD(variable='A2', variable_card=2,
                        values=compute_categorical_cpd(df, 'A2', parent_vars=None, child_card=2,
                                                        smoothing=smoothing),
                                                        evidence=None, evidence_card=None)
    
    # Conditional Probability Distribution (CPD) for X1
    cpd_X1 = TabularCPD(variable='X1', variable_card=2,
                        values=compute_categorical_cpd(df, 'X1', parent_vars=['A1'], child_card=2,
                                                       parent_card=[2], smoothing=smoothing),
                        evidence=['A1'], evidence_card=[2])

    # Conditional Probability Distribution (CPD) for X2
    cpd_X2 = TabularCPD(variable='X2', variable_card=3,
                        values=compute_categorical_cpd(df, 'X2', parent_vars=['A1'], child_card=3,
                                                       parent_card=[2], smoothing=smoothing),
                        evidence=['A1'], evidence_card=[2])

    # Conditional Probability Distribution (CPD) for X3
    cpd_X3 = TabularCPD(variable='X3', variable_card=2,
                        values=compute_categorical_cpd(df, 'X3', parent_vars=['A2'], child_card=2,
                                                       parent_card=[2], smoothing=smoothing),
                        evidence=['A2'], evidence_card=[2])

    # Conditional Probability Distribution (CPD) for M
    cpd_M = TabularCPD(variable='M', variable_card=4,
                        values=compute_categorical_cpd(df, 'M', parent_vars=['A2'], child_card=4,
                                                       parent_card=[2], smoothing=smoothing),
                        evidence=['A2'], evidence_card=[2])

    # Conditional Probability Distribution (CPD) for X4                
    cpd_X4 = TabularCPD(variable='X4', variable_card=9,
                        values=compute_categorical_cpd(df, 'X4', parent_vars=['M'], child_card=9,
                                                       parent_card=[4], smoothing=smoothing),
                        evidence=['M'], evidence_card=[4])

    # Conditional Probability Distribution (CPD) for Y
    cpd_Y = TabularCPD(variable='Y', variable_card=2,
                        values=compute_categorical_cpd(df, 'Y', parent_vars=['A1', 'A2', 'X1', 'X2', 'X3', 'X4'],
                                                       child_card=2, parent_card=[2, 2, 2, 3, 2, 9], smoothing=smoothing),
                        evidence=['A1', 'A2', 'X1', 'X2', 'X3', 'X4'], evidence_card=[2, 2, 2, 3, 2, 9])

    # Add CPDs to the model
    model.add_cpds(cpd_A1, cpd_A2, cpd_M, cpd_X1, cpd_X2, cpd_X3, cpd_X4, cpd_Y)

    # Check if the model is valid
    assert model.check_model()

    # Save model to file
    if save:
        model.save('results\\cbns\\CBN_mle.bif', filetype='bif')
    
    return model


def CBN_MLE_pgmpy(df, save=True):
    """
    Computes the Maximum Likelihood Estimation (MLE) for a CBN using pgmpy.
    Parameters:
    - df: pandas DataFrame containing the data
    - save: bool, whether to save the model to a file
    Returns:
    - model: pgmpy.models.DiscreteBayesianNetwork object
    """

    # Define the relationships between observed variables
    rel_observed = [('A1', 'Y'), ('A1', 'X1'), ('A1', 'X2'), ('X1', 'Y'),
                    ('X2', 'Y'), ('A2', 'Y'), ('A2', 'X3'), ('A2', 'M'),
                    ('X3', 'Y'), ('M', 'X4'), ('X4', 'Y')]

    # Create a Bayesian Network model
    model = DiscreteBayesianNetwork(rel_observed)
    model.name='CBN_MLE_pgmpy'

    # Fit CPDs using Maximum Likelihood Estimation
    estimator = MaximumLikelihoodEstimator(model, df)

    cpd_A1 = estimator.estimate_cpd('A1')
    cpd_A2 = estimator.estimate_cpd('A2')
    cpd_X1 = estimator.estimate_cpd('X1')
    cpd_X2 = estimator.estimate_cpd('X2')
    cpd_X3 = estimator.estimate_cpd('X3')
    cpd_M = estimator.estimate_cpd('M')
    cpd_X4 = estimator.estimate_cpd('X4')
    cpd_Y = estimator.estimate_cpd('Y')

    # Add CPDs to model
    model.add_cpds(cpd_A1, cpd_A2, cpd_M, cpd_X1, cpd_X2, cpd_X3, cpd_X4, cpd_Y)

    # Check if model is valid
    assert model.check_model()

    # Save model to file
    if save:
        model.save('results\\cbns\\CBN_mle_pgmpy.bif', filetype='bif')
    
    return model