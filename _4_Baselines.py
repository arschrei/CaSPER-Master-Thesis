import warnings
warnings.filterwarnings('ignore')
import logging
logging.getLogger('root').setLevel(logging.ERROR)
import pandas as pd
from baselines.FairnessThroughUnawareness import CBN_ftu
from baselines.LogisticRegression import CBN_log_reg
from baselines.Reweighing import CBN_reweighing
from baselines.PrejudiceRemover import CBN_prejudice_remover

def run_baselines(train_df, test_df, target_column, sensitive_attrs):
    """
    Run the baseline models and create Conditional Bayesian Networks (CBNs) from the predictions.
    
    Args:
        train_df (pd.DataFrame): Training data containing features and target.
        test_df (pd.DataFrame): Test data containing features and target.
        target_column (str): The name of the target column in the DataFrame.
        sensitive_attr (str): The name of the sensitive attribute for fairness models.
        
    Returns:
        dict: A dictionary containing the accuracy and CBN for each baseline model.
    """
    
    results = {}
    
    # Logistic Regression Baseline
    results['log_reg'] = CBN_log_reg(train_df, test_df, target_column)
    
    for sensitive_attr in sensitive_attrs:
        
        # Reweighing Baseline
        print(f"[INFO] Running Reweighing for sensitive attribute: {sensitive_attr}")
        results[f'rw_{sensitive_attr}'] = CBN_reweighing(train_df, test_df, target_column, sensitive_attr)

        # Fairness Through Unawareness Baseline
        print(f"[INFO] Running Fairness Through Unawareness for sensitive attribute: {sensitive_attr}")
        results[f'ftu_{sensitive_attr}'] = CBN_ftu(train_df, test_df, target_column, sensitive_attr)
        
        # Prejudice Remover Baseline
        print(f"[INFO] Running Prejudice Remover for sensitive attribute: {sensitive_attr}")
        results[f'pr_{sensitive_attr}'] = CBN_prejudice_remover(train_df, test_df, target_column, sensitive_attr)
    
    return results

if __name__ == "__main__":
    
    # Load training and test data
    train_df = pd.read_csv('data/data_train.csv')
    test_df = pd.read_csv('data/data_test.csv')
    
    # Define target column and sensitive attributes
    target_column = 'Y'
    sensitive_attrs = ['A1', 'A2']
    
    # Run the baseline models
    baseline_results = run_baselines(train_df = train_df, test_df = test_df,
                                        target_column = 'Y', sensitive_attrs = ['A1', 'A2'])
    
    # Define model keys and labels
    model_keys = [
        ('log_reg', 'CBN_log_reg'),
        ('ftu_A1', 'CBN_ftu_A1'),
        ('ftu_A2', 'CBN_ftu_A2'),
        ('pr_A1', 'CBN_pr_A1'),
        ('pr_A2', 'CBN_pr_A2'),
        ('rw_A1', 'CBN_rw_A1'),
        ('rw_A2', 'CBN_rw_A2')]

    # Unpack CBNs
    cbns = {label: baseline_results[key]['cbn'] for key, label in model_keys}

    # Create performance DataFrame
    baseline_performance = pd.DataFrame([
        {
            'model': label,
            'accuracy': baseline_results[key]['accuracy'],
            'precision': baseline_results[key]['precision'],
            'recall': baseline_results[key]['recall'],
            'f1_score': baseline_results[key]['f1_score']
        }
        for key, label in model_keys
    ])

    # Round the performance metrics to 5 decimal places
    baseline_performance['accuracy'] = baseline_performance['accuracy'].round(5)
    baseline_performance['precision'] = baseline_performance['precision'].round(5)
    baseline_performance['recall'] = baseline_performance['recall'].round(5)
    baseline_performance['f1_score'] = baseline_performance['f1_score'].round(5)


    # Save performance metrics to CSV file
    baseline_performance.to_csv('results\\baseline_performance.csv', index=False, header=True, sep=';')

    print(f"[INFO] Generated and saved CBNs and performance of baselines successfully.")