from random import random
from mitigation.FaGGM import CBN_FaGGM
from mitigation.FairTrade import CBN_FairTrade, causal_diagram_FairTrade
from mitigation.FairTradeCEVAE.CEVAE import train_cevae, generate_training_data, AdaptedCEVAE
from mitigation.FairTradeCEVAE.CEVAE_gt import train_cevae_gt, generate_training_data_gt, AdaptedCEVAE_gt
import torch
import pandas as pd
import numpy as np

def run_mitigaton_methods(train_df, test_df, sensitive_attrs, lambda_fairness_vals, redlining_attributes):
    """
    Run FaGGM and Fair Trade mitigation methods on the provided datasets.
    Args:
        train_df (pd.DataFrame): Training DataFrame.
        test_df (pd.DataFrame): Test DataFrame.
        sensitive_attrs (list): List of sensitive attributes for mitigation methods.
        lambda_fairness_vals (list): List of lambda values for FaGGM.
        redlining_attributes (list): List of redlining attributes for Fair Trade.
    Returns:
        dict: A dictionary containing results from the mitigation methods.
    """
    # Set seeds
    SEED = 42
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    # Ensure deterministic behavior
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    results = {}
    
    # Run FaGGM mitigation method for each sensitive attribute and lambda value
    for sens_attr in sensitive_attrs:
        for lambda_fairness in lambda_fairness_vals:
            print(f"[INFO] Running FaGGM for sensitive attribute: {sens_attr} with lambda: {lambda_fairness}")
            results[f'FaGGM_{sens_attr}_{lambda_fairness}'] = CBN_FaGGM(train_df, test_df, sens_attr, lambda_fairness)

    # Run Fair Trade mitigation method
    cd_FairTrade = causal_diagram_FairTrade(train_df)
    print(f"[INFO] Created causal diagram for Fair Trade.") 
    

    # Load trained model
    model_CEVAE = AdaptedCEVAE(z_dim=20)
    model_CEVAE.load_state_dict(torch.load('results\\FairTrade\\cevae_model.pth'))
    print("[INFO] CEVAE model loaded from file.")

    df_train_CEVAE = pd.read_csv("results\FairTrade\generated_df_train_CEVAE.csv")
    print("[INFO] Generated training data for FairTrade loaded from file.")

    # Load trained model
    model_CEVAE_gt = AdaptedCEVAE_gt(z_dim=20)
    model_CEVAE_gt.load_state_dict(torch.load('results\\FairTrade\\cevae_model_gt.pth'))
    print("[INFO] CEVAE model loaded from file.")

    df_train_CEVAE_gt = pd.read_csv("results\FairTrade\generated_df_train_CEVAE_gt.csv")
    print("[INFO] Generated training data for FairTrade loaded from file.")

    # # Alternative: Train the CEVAE model
    # model_CEVAE = train_cevae()
    # print("[INFO] CEVAE model trained.")

    # # Generate training data for logistic regression classifier
    # df_train_CEVAE = generate_training_data(model_CEVAE, num_samples=80000)
    # print("[INFO] Generated training data for FairTrade.")

    # # Alternative: Train the CEVAE_gt model
    # model_CEVAE_gt = train_cevae_gt()
    # print("[INFO] CEVAE_gt model trained.")

    # # Generate training data for logistic regression classifier
    # df_train_CEVAE_gt = generate_training_data_gt(model_CEVAE_gt, num_samples=80000)
    # print("[INFO] Generated training data for FairTrade.")
    
    # Run Fair Trade mitigation method for each redlining attribute
    for redl_attr in redlining_attributes:
        print(f"[INFO] Running FairTrade for redlining attributes: {redl_attr}")
        results[f'FairTrade_{redl_attr}'] = CBN_FairTrade(df_train_CEVAE, test_df, redl_attr, ground_truth=False)
        print(f"[INFO] Running FairTrade_gt for redlining attributes: {redl_attr}")
        results[f'FairTrade_gt_{redl_attr}'] = CBN_FairTrade(df_train_CEVAE_gt, test_df, redl_attr, ground_truth=True)

    return results


if __name__ == "__main__":
    # Set seeds
    GLOBAL_SEED = 42
    np.random.seed(GLOBAL_SEED)
    # Load training and test data
    train_df = pd.read_csv('data/data_train.csv')
    test_df = pd.read_csv('data/data_test.csv')

    # Define sensitive attributes and lambda values for FaGGM
    sensitive_attrs = ['A1', 'A2']
    lambda_fairness_vals = [0, 0.1, 0.5, 1.0] 
    # Define redlining attributes for Fair Trade
    redlining_attributes=[['A1'], ['X1'], ['X2'],
                          ['A1', 'X1'], ['A1', 'X2'],
                          ['X1', 'X2'], ['A1', 'X1', 'X2'],
                          ['A2'], ['X3'], ['M', 'X4'],
                          ['A2', 'X3'], ['A2', 'M', 'X4'], 
                          ['X3', 'M', 'X4'], ['A2', 'X3', 'M', 'X4']]
    
    mitigation_results = run_mitigaton_methods(train_df, test_df,
                                               sensitive_attrs, lambda_fairness_vals,
                                               redlining_attributes)
    
    # Create performance DataFrame
    mitigation_performance = pd.DataFrame([
        {
            'model': label,
            'accuracy': results['accuracy'],
            'precision': results['precision'],
            'recall': results['recall'],
            'f1_score': results['f1_score']
        }
        for key, results in mitigation_results.items()
        for label in [key]
    ])

    # Round performance metrics to 5 decimal places
    mitigation_performance['accuracy'] = mitigation_performance['accuracy'].round(5)
    mitigation_performance['precision'] = mitigation_performance['precision'].round(5)
    mitigation_performance['recall'] = mitigation_performance['recall'].round(5)
    mitigation_performance['f1_score'] = mitigation_performance['f1_score'].round(5)

    # Save the results to a CSV file
    mitigation_performance.to_csv('results/mitigation_performance.csv', index=False, header=True, sep=';')
    
    print(f"[INFO] Generated and saved CBNs and performance of mitigation methods successfully.")