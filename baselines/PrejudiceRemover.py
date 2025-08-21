import pandas as pd
from sklearn.metrics import classification_report
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.estimators import MaximumLikelihoodEstimator
from aif360.datasets import BinaryLabelDataset
from aif360.algorithms.inprocessing import PrejudiceRemover

def CBN_prejudice_remover(train_df, test_df, target_column, sensitive_attr, eta=20.0):
    """
    Function to apply Prejudice Remover algorithm and create a CBN model.
    Args:
        train_df (pd.DataFrame): Training data.
        test_df (pd.DataFrame): Test data.
        target_column (str): Name of the target column.
        sensitive_attr (str): Name of the sensitive attribute.
        eta (float): Hyperparameter for Prejudice Remover.
    Returns:
        dict: A dictionary containing the CBN model and performance metrics.
    """    
    # Convert train data to BinaryLabelDataset
    train_df_binary = BinaryLabelDataset(
    favorable_label=1.0,
    unfavorable_label=0.0,
    df=train_df,
    label_names=[target_column],
    protected_attribute_names=[sensitive_attr])

    # Initialize and fit the Prejudice Remover model
    model = PrejudiceRemover(sensitive_attr=sensitive_attr, eta=eta)
    model.fit(train_df_binary)

    # Convert test data to BinaryLabelDataset
    test_df_binary = BinaryLabelDataset(
    favorable_label=1.0,
    unfavorable_label=0.0,
    df=test_df,
    label_names=[target_column],
    protected_attribute_names=[sensitive_attr])

    # Predict using the trained model
    y_pred = model.predict(test_df_binary)
    y_test = test_df_binary.labels

    # Calculate classification report
    report = classification_report(y_test, y_pred.labels, output_dict=True)
    accuracy = report['accuracy']
    precision = report['1.0']['precision']
    recall = report['1.0']['recall']
    f1_score = report['1.0']['f1-score']

    # Create a Bayesian Network structure
    cbn = DiscreteBayesianNetwork([('A1', 'Y'), ('A1', 'X1'), ('A1', 'X2'), ('X1', 'Y'), ('X2', 'Y'),
                                   ('A2', 'Y'), ('A2', 'X3'), ('A2', 'M'), ('X3', 'Y'), ('M', 'X4'), ('X4', 'Y')])
    
    cbn.name = f'CBN_pr_{sensitive_attr}'

    # Convert predictions to DataFrame
    data, _ = y_pred.convert_to_dataframe()
    data = data.astype('int')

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
    cbn.save(f'results\cbns\CBN_pr_{sensitive_attr}.bif', filetype='bif')

    # Return dictionary with CBN and performance metrics
    return {
        'cbn': cbn,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score
    }