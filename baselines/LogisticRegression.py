import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.estimators import MaximumLikelihoodEstimator

def CBN_log_reg(train_df, test_df, target_column):
    """
    Train a logistic regression model and create a Conditional Bayesian Network (CBN) from the predictions.
    Args:
        train_df (pd.DataFrame): Training data containing features and target.
        test_df (pd.DataFrame): Test data containing features and target.
        target_column (str): The name of the target column in the DataFrame.
    Returns:
        dict: A dictionary containing the CBN model and performance metrics.
    """

    # Separate features and target
    X_train = train_df.drop(columns=[target_column])
    y_train = train_df[target_column]
    X_test = test_df.drop(columns=[target_column])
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
    cbn.name='CBN_log_reg'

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
    cbn.save('results\\cbns\\CBN_log_reg.bif', filetype='bif')

    # Return dictionary with CBN and performance metrics
    return {
        'cbn': cbn,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score
    }