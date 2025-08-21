import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def compute_FPI(df, models, w = 0.5):
    """
    Compute the FairPath Index (FPI) from the PSE results DataFrame.
    Args:
        df (pd.DataFrame): DataFrame containing the PSE results.
        models (list): List of model names to filter on.
        w (float): Weight for metric_1 in the FPI calculation.
    Returns:
        pd.DataFrame: DataFrame containing the FPI results.
    """
    # Filter on selected models
    df = df[df['model'].isin(models)]

    # If model name contains A1 or A2 only keep the rows where the sensitive_attr is also A1 or A2
    df = df[~((df['model'].str.contains('A1') & (df['sensitive_attr'] != 'A1')) |
            (df['model'].str.contains('A2') & (df['sensitive_attr'] != 'A2')))]

    # Filter FairTrade models
    for model, path in [("FairTrade_['A1']", "(('A1', 'Y'),)"),
                    ("FairTrade_['X1']", "(('A1', 'X1', 'Y'),)"),
                    ("FairTrade_['X2']", "(('A1', 'X2', 'Y'),)"),
                    ("FairTrade_['A1', 'X1']", "(('A1', 'X1', 'Y'), ('A1', 'Y'))"),
                    ("FairTrade_['A1', 'X2']", "(('A1', 'X2', 'Y'), ('A1', 'Y'))"),
                    ("FairTrade_['X1', 'X2']", "(('A1', 'X1', 'Y'), ('A1', 'X2', 'Y'))"),
                    ("FairTrade_['A1', 'X1', 'X2']", "(('A1', 'X1', 'Y'), ('A1', 'X2', 'Y'), ('A1', 'Y'))")]:
        df = df[~((df['model'] == model) & (df['pi_path'] != path))]


    for model, path in [("FairTrade_['A2']", "(('A2', 'Y'),)"),
                    ("FairTrade_['X3']", "(('A2', 'X3', 'Y'),)"),
                    ("FairTrade_['M', 'X4']", "(('A2', 'M', 'X4', 'Y'),)"),
                    ("FairTrade_['A2', 'X3']", "(('A2', 'X3', 'Y'), ('A2', 'Y'))"),
                    ("FairTrade_['A2', 'M', 'X4']", "(('A2', 'M', 'X4', 'Y'), ('A2', 'Y'))"),
                    ("FairTrade_['X3', 'M', 'X4']", "(('A2', 'X3', 'Y'), ('A2', 'M', 'X4', 'Y'))"),
                    ("FairTrade_['A2', 'X3', 'M', 'X4']", "(('A2', 'X3', 'Y'), ('A2', 'M', 'X4', 'Y'), ('A2', 'Y'))")]:
        df = df[~((df['model'] == model) & (df['pi_path'] != path))]

    # Filter FairTrade_gt models
    for model, path in [("FairTrade_gt_['A1']", "(('A1', 'Y'),)"),
                    ("FairTrade_gt_['X1']", "(('A1', 'X1', 'Y'),)"),
                    ("FairTrade_gt_['X2']", "(('A1', 'X2', 'Y'),)"),
                    ("FairTrade_gt_['A1', 'X1']", "(('A1', 'X1', 'Y'), ('A1', 'Y'))"),
                    ("FairTrade_gt_['A1', 'X2']", "(('A1', 'X2', 'Y'), ('A1', 'Y'))"),
                    ("FairTrade_gt_['X1', 'X2']", "(('A1', 'X1', 'Y'), ('A1', 'X2', 'Y'))"),
                    ("FairTrade_gt_['A1', 'X1', 'X2']", "(('A1', 'X1', 'Y'), ('A1', 'X2', 'Y'), ('A1', 'Y'))")]:
        df = df[~((df['model'] == model) & (df['pi_path'] != path))]


    for model, path in [("FairTrade_gt_['A2']", "(('A2', 'Y'),)"),
                    ("FairTrade_gt_['X3']", "(('A2', 'X3', 'Y'),)"),
                    ("FairTrade_gt_['M', 'X4']", "(('A2', 'M', 'X4', 'Y'),)"),
                    ("FairTrade_gt_['A2', 'X3']", "(('A2', 'X3', 'Y'), ('A2', 'Y'))"),
                    ("FairTrade_gt_['A2', 'M', 'X4']", "(('A2', 'M', 'X4', 'Y'), ('A2', 'Y'))"),
                    ("FairTrade_gt_['X3', 'M', 'X4']", "(('A2', 'X3', 'Y'), ('A2', 'M', 'X4', 'Y'))"),
                    ("FairTrade_gt_['A2', 'X3', 'M', 'X4']", "(('A2', 'X3', 'Y'), ('A2', 'M', 'X4', 'Y'), ('A2', 'Y'))")]:
        df = df[~((df['model'] == model) & (df['pi_path'] != path))]


    # Group by the three columns and aggregate over the two base_values for 'pse'
    metrics = df.groupby(['model', 'pi_path']).agg(
        # Calculate metric 1
        metric_1 = ('pse', lambda x: 1 - np.mean(np.abs(x))),
        # Calculate metric 2
        metric_2 = ('pse', lambda x: (1 - np.mean(x))/2)
    ).reset_index()

    # Round the metrics to 5 decimal places
    metrics['metric_1'] = metrics['metric_1'].round(5)
    metrics['metric_2'] = metrics['metric_2'].round(5)

    # Combine the two metrics into a single FairPath Index (FPI)
    metrics['FPI'] = ((metrics['metric_1'] * w) + (metrics['metric_2'] * (1 - w)))/(w + (1 - w)/2)

    # Round the FPI to 5 decimal places
    metrics['FPI'] = metrics['FPI'].round(5)

    return metrics

def plot_metrics_distribution(metrics):
    """
    Plot the distribution of the fairness metrics.
    """
    plt.figure(figsize=(12, 6))
    sns.histplot(metrics['metric_1'], kde=True, color='blue', label='Metric 1', stat='density')
    sns.histplot(metrics['metric_2'], kde=True, color='orange', label='Metric 2', stat='density')
    plt.title('Distribution of Fairness Metrics')
    plt.xlabel('Metric Value')
    plt.ylabel('Density')
    plt.legend()
    plt.savefig('results\\plots\\FairPathIndex\\fairness_metrics_distribution.png')

def plot_fpi_distribution(metrics):
    """
    Plot the distribution of the FairPath Index (FPI).
    """
    plt.figure(figsize=(12, 6))
    sns.histplot(metrics['FPI'], kde=True, color='blue', label='FairPath Index (FPI)', stat='density')
    plt.title('Distribution of FairPath Index (FPI)')
    plt.xlabel('FPI Value')
    plt.ylabel('Density')
    plt.legend()
    plt.savefig('results\\plots\\FairPathIndex\\fpi_distribution.png')