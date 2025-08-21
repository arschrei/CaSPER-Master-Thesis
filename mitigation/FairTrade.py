from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import pandas as pd
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.estimators import MaximumLikelihoodEstimator
from pgmpy.factors.discrete import TabularCPD
from itertools import product
import numpy as np
import networkx as nx
from mitigation.FairTradeCEVAE.HC_det import HillClimbSearch_det

# Set seeds
seed_bn = 42
seed_ml = 42
GLOBAL_SEED = 42
np.random.seed(GLOBAL_SEED)

def causal_diagram_FairTrade(df):
    """
    Create a causal diagram using Hill Climb Search with BIC scoring method.
    """
    # Initialize the Hill Climb Search with the data
    est = HillClimbSearch_det(df)
    # Estimate the causal model using BIC scoring method
    model = est.estimate(scoring_method="bic-d")
    # Write the graph to a DOT file
    nx.drawing.nx_pydot.write_dot(model, f'results\\causal_diagrams\\causal_diagram_FairTrade.dot')
    return model


def CBN_FairTrade(train_df, test_df, redlining_attributes, ground_truth=False):
    """
    Train logistic regression models for various combinations of redlining attributes,
    create Conditional Bayesian Networks (CBNs) and save the results.
    """
    # Drop target and redlining attributes from training data
    to_drop = ['Y'] + redlining_attributes
    # Separate features and target, excluding to drop attributes
    X_train = train_df.drop(columns=to_drop)
    y_train = train_df['Y'].astype(int)
    X_test = test_df.drop(columns=to_drop)
    y_test = test_df['Y'].astype(int)

    # Train a logistic regression classifier
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)

    # Make predictions on the test data
    y_pred = model.predict(X_test).astype(int)

    # Calculate classification report
    report = classification_report(y_test, y_pred, output_dict=True)
    accuracy = report['accuracy']
    precision = report['1']['precision']
    recall = report['1']['recall']
    f1_score = report['1']['f1-score']

    # Create a Bayesian Network structure
    cbn = DiscreteBayesianNetwork([('A1', 'Y'), ('A1', 'X1'), ('A1', 'X2'), ('X1', 'Y'), ('X2', 'Y'),
                                   ('A2', 'Y'), ('A2', 'X3'), ('A2', 'M'), ('X3', 'Y'), ('M', 'X4'), ('X4', 'Y')])
    
    cbn.name = f'CBN_FairTrade'

    # Convert predictions to a pd.Series
    y_pred_series = pd.Series(y_pred, index=X_test.index, name="Y")
    
    # Combine features and predictions into a single DataFrame
    data = pd.concat([test_df.drop(columns=['Y']), y_pred_series], axis=1)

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
            cpd_matrix[1, col_idx] = row[1]  # P(Y=1)
            cpd_matrix[0, col_idx] = 1 - row[1]  # P(Y=0) = 1 - P(Y=1)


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
    if ground_truth:
        cbn.save(f'results\cbns\CBN_FairTrade_gt_{redlining_attributes}.bif', filetype='bif')
    else:
        cbn.save(f'results\cbns\CBN_FairTrade_{redlining_attributes}.bif', filetype='bif')
    
    # Return dictionary with CBN and performance metrics
    return {
        'cbn': cbn,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score
    }