import pandas as pd
from aif360.datasets import BinaryLabelDataset
from aif360.algorithms.preprocessing import Reweighing
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.estimators import MaximumLikelihoodEstimator

def CBN_reweighing(train_df, test_df, target_column, sensitive_attr):
    """
    Train a logistic regression model with reweighing to mitigate bias and create a Conditional Bayesian Network (CBN).
    Args:
        train_df (pd.DataFrame): Training data containing features and target.
        test_df (pd.DataFrame): Test data containing features and target.
        target_column (str): The name of the target column in the DataFrame.
        sensitive_attr (str): The name of the sensitive attribute for fairness models.
    Returns:
        dict: A dictionary containing the CBN model and performance metrics.
    """
    # Convert train data to BinaryLabelDataset
    train_df_binary = BinaryLabelDataset(
        favorable_label=1.0,
        unfavorable_label=0.0,
        df=train_df,
        label_names=[target_column],
        protected_attribute_names=[sensitive_attr]
    )

    # Initialize and fit the Reweighing model
    reweighing = Reweighing(unprivileged_groups=[{sensitive_attr: 0}], privileged_groups=[{sensitive_attr: 1}])
    reweighing.fit(train_df_binary)

    # Transform the training data to apply reweighting
    train_df_reweighted = reweighing.transform(train_df_binary)

    # Extract sample weights from the reweighted dataset
    sample_weights = train_df_reweighted.instance_weights

    # Convert the reweighted dataset back to a DataFrame
    train_df_reweighted, meta = train_df_reweighted.convert_to_dataframe()
    train_df_reweighted = train_df_reweighted.astype(int)

    # Prepare training features and labels
    X_train = train_df_reweighted.drop(columns=[target_column])
    y_train = train_df_reweighted[target_column]

    # Train a logistic regression model on the reweighted training data
    model = LogisticRegression()
    model.fit(X_train, y_train, sample_weight=sample_weights)

    # Prepare test data
    X_test = test_df.drop(columns=[target_column])
    y_test = test_df[target_column]

    # Predict using the trained model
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
    
    cbn.name = f'CBN_rw_{sensitive_attr}'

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
    cbn.save(f'results\cbns\CBN_rw_{sensitive_attr}.bif', filetype='bif')

    # Return dictionary with CBN and performance metrics
    return {
        'cbn': cbn,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score
    }