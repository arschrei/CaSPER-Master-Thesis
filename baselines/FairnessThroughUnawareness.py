import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.estimators import MaximumLikelihoodEstimator
from pgmpy.factors.discrete import TabularCPD
from itertools import product
import numpy as np

def CBN_ftu(train_df, test_df, target_column, sensitive_attr):
    """
    Train a logistic regression model and create a Conditional Bayesian Network (CBN) from the predictions,
    while ensuring fairness through unawareness.
    
    Args:
        train_df (pd.DataFrame): Training data containing features and target.
        test_df (pd.DataFrame): Test data containing features and target.
        target_column (str): The name of the target column in the DataFrame.
        sensitive_attr (str): The name of the sensitive attribute to be ignored in the model.
        
    Returns:
        dict: A dictionary containing the CBN model and performance metrics.
    """

    # Separate features and target, excluding sensitive attribute
    X_train = train_df.drop(columns=[target_column, sensitive_attr])
    y_train = train_df[target_column]
    X_test = test_df.drop(columns=[target_column, sensitive_attr])
    y_test = test_df[target_column]

    # Train logistic regression model
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)

    # Make predictions
    y_pred = model.predict(X_test)

    # Calculate classification report
    report = classification_report(y_test, y_pred, output_dict=True)
    accuracy = report['accuracy']
    precision = report['1']['precision']
    recall = report['1']['recall']
    f1_score = report['1']['f1-score']

    # Create a Bayesian Network structure
    cbn = DiscreteBayesianNetwork([('A1', 'Y'), ('A1', 'X1'), ('A1', 'X2'), ('X1', 'Y'), ('X2', 'Y'),
                                   ('A2', 'Y'), ('A2', 'X3'), ('A2', 'M'), ('X3', 'Y'), ('M', 'X4'), ('X4', 'Y')])
    cbn.name = f'CBN_ftu_{sensitive_attr}'

    # Convert predictions to a pd.Series
    y_pred_series = pd.Series(y_pred, index=X_test.index, name="Y")
    
    # Combine features and predictions into a single DataFrame
    data = pd.concat([test_df.drop(columns=[target_column]), y_pred_series], axis=1)

    # Fit CPDs using Maximum Likelihood Estimation
    estimator = MaximumLikelihoodEstimator(cbn, data)
    
    cpd_A1 = estimator.estimate_cpd('A1')
    cpd_A2 = estimator.estimate_cpd('A2')
    cpd_X1 = estimator.estimate_cpd('X1')
    cpd_X2 = estimator.estimate_cpd('X2')
    cpd_X3 = estimator.estimate_cpd('X3')
    cpd_M = estimator.estimate_cpd('M')
    cpd_X4 = estimator.estimate_cpd('X4')
    cpd_Y = estimator.estimate_cpd('Y')

    # Define cardinalities of parent variables
    card_parents = [
        data['A1'].nunique(),
        data['A2'].nunique(),
        data['X1'].nunique(),
        data['X2'].nunique(),
        data['X3'].nunique(),
        data['X4'].nunique()
    ]
    parents = ['A1', 'A2', 'X1', 'X2', 'X3', 'X4']

    # Generate full list of all possible combinations
    all_combos = list(product(*[range(c) for c in card_parents]))
    combo_to_index = {combo: idx for idx, combo in enumerate(all_combos)}

    # Initialize matrix 
    cpd_matrix = np.full((2, len(all_combos)), 0.5)

    # Get original CPD values into a usable format
    original_cpd_df = cpd_Y.to_dataframe().reset_index()
    original_cpd_df['combo'] = list(zip(
        original_cpd_df['A1'], original_cpd_df['A2'],
        original_cpd_df['X1'], original_cpd_df['X2'],
        original_cpd_df['X3'], original_cpd_df['X4']
    ))

    # Copy actual values into correct positions in the new matrix
    for _, row in original_cpd_df.iterrows():
        combo = row['combo']
        if combo in combo_to_index:
            col_idx = combo_to_index[combo]
            cpd_matrix[0, col_idx] = row[0]  # P(Y=0)
            cpd_matrix[1, col_idx] = row[1]  # P(Y=1)

    # STEP 6: Build new CPD
    cpd_Y = TabularCPD(
        variable='Y',
        variable_card=2,
        values=cpd_matrix,
        evidence=parents,
        evidence_card=card_parents
    )

    # Add CPDs to model
    cbn.add_cpds(cpd_A1, cpd_A2, cpd_M, cpd_X1, cpd_X2, cpd_X3, cpd_X4, cpd_Y)

    # Check the model
    assert cbn.check_model()

    # Save model to file
    cbn.save(f'results\cbns\CBN_ftu_{sensitive_attr}.bif', filetype='bif')

    # Return dictionary with CBN and performance metrics
    return {
        'cbn': cbn,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score
    }