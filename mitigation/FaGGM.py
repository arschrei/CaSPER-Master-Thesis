import numpy as np
import pandas as pd
from contextlib import redirect_stdout
import io
from mitigation.FairnessAwareHC.estimators import K2Score, BicScore, TreeSearch
from mitigation.FairnessAwareHC.estimators.FairnessAwareHillClimbSearch import FairnessAwareHCSearch as fhcs
from mitigation.FairnessAwareHC.models import BayesianNetwork
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.estimators import MaximumLikelihoodEstimator
from pgmpy.sampling import BayesianModelSampling
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

def CBN_FaGGM(df_train, df_test, sensitive_attr, lambda_fairness):
    """
    Train a Causal Bayesian Network (CBN) with fairness constraints using Fairness-aware Hill Climb Search.
    Args:
        df_train (pd.DataFrame): Training data containing features and target.
        df_test (pd.DataFrame): Test data containing features and target.
        sensitive_attr (str): The name of the sensitive attribute for fairness models.
        lambda_fairness (float): The fairness constraint parameter.
    Returns:
        dict: A dictionary containing the CBN model and performance metrics.
    """

    # Set seeds
    seed_bn = 42
    seed_ml = 42
    GLOBAL_SEED = 42
    np.random.seed(GLOBAL_SEED)

    X_test = df_test.drop(columns=['Y'])
    y_test = df_test['Y']

    # Build a initial graph with Chow-liu tree
    est = TreeSearch(df_train, root_node=sensitive_attr)
    dag0 = est.estimate(estimator_type="chow-liu")

    ## Reset the initial DAG for each run
    dag_initial = BayesianNetwork()
    dag_initial.add_nodes_from(dag0.nodes())
    dag_initial.add_edges_from(dag0.edges())

    # Create a file to log the results
    file_name = f'results\\FaGGM\\HC_withFairness_{sensitive_attr}_lambda_{lambda_fairness}.txt'

    # Open the file and redirect stdout to it
    with open(file_name,"w") as f:
        with redirect_stdout(f):
            # Define the scoring method
            scoring_method = BicScore(data=df_train)
            # Run the Fairness-Aware Hill Climb Search
            hc = fhcs(data=df_train, use_cache=False)
            # Estimate the Bayesian Network with fairness constraints
            bn_1 = hc.estimate(scoring_method=scoring_method, max_indegree=5, max_iter=int(1e4), start_dag=dag_initial, 
                            outcome_nodes=['Y'], protected_attribute=sensitive_attr, lambda_fairness=lambda_fairness)

            # Create a Bayesian Network model for sampling
            model = DiscreteBayesianNetwork(bn_1.edges())
            model.name= f'CBN_sample_FaGGM'

            # Fit CPDs using Maximum Likelihood Estimation
            estimator = MaximumLikelihoodEstimator(model, df_train)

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

            model.save(f'results\\FaGGM\\CBN_sample_lambda_{lambda_fairness}_{sensitive_attr}', filetype='bif')
        
            # Sample from the Bayesian Network
            inference = BayesianModelSampling(model)
            # Generate training data
            df_train = inference.forward_sample(size=80000, seed=42)
            # Ensure the order of columns matches the test set
            columns_order = df_test.columns.tolist()
            df_train = df_train[columns_order]
            # Separate features and target
            y_train = df_train['Y']
            X_train = df_train.drop(columns=['Y'])

            # Train logistic regression model
            logreg = LogisticRegression(max_iter=1000, random_state=42)
            logreg.fit(X_train, y_train)

            # Make predictions
            y_pred = logreg.predict(X_test).astype(int)

            # Calculate classification report
            report = classification_report(y_test, y_pred, output_dict=True)
            accuracy = report['accuracy']
            precision = report['1']['precision']
            recall = report['1']['recall']
            f1_score = report['1']['f1-score']

            # Create a Bayesian Network structure
            cbn = DiscreteBayesianNetwork([('A1', 'Y'), ('A1', 'X1'), ('A1', 'X2'), ('X1', 'Y'), ('X2', 'Y'),
                                            ('A2', 'Y'), ('A2', 'X3'), ('A2', 'M'), ('X3', 'Y'), ('M', 'X4'), ('X4', 'Y')])
            cbn.name=f'CBN_FaGGM'

            # Convert predictions to a pd.Series
            y_pred_series = pd.Series(y_pred, index=X_test.index, name="Y")
            # Combine features and predictions into a single DataFrame
            data = pd.concat([X_test, y_pred_series], axis=1)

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

            # Add CPDs to model
            cbn.add_cpds(cpd_A1, cpd_A2, cpd_M, cpd_X1, cpd_X2, cpd_X3, cpd_X4, cpd_Y)

            # Check the model
            assert cbn.check_model()

            # Save model to file
            cbn.save(f'results\\cbns\\CBN_FaGGM_{lambda_fairness}_{sensitive_attr}.bif', filetype='bif')

            return {
                'cbn': cbn,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1_score
            }