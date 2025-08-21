import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

def plot_conditional_distribution(data, sensitive_attr):
    """
    Plots the conditional distribution of Y given a sensitive attribute.
    Args:
        data (pd.DataFrame): DataFrame containing the dataset with columns 'Y' and the sensitive attribute.
        sensitive_attr (str): The name of the sensitive attribute column in the DataFrame. 
    """
    # Count occurrences of each Y value per sensitive attribute group
    counts = data.groupby(['Y', sensitive_attr]).size().unstack(fill_value=0)

    # Convert to proportion if desired
    counts = counts.div(counts.sum(axis=0), axis=1) * 100

    # Plot settings
    x = np.arange(len(counts.index))  # [0, 1] for Y
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bar1 = ax.bar(x - width/2, counts[0], width, label=f'{sensitive_attr} = 0', color='red')
    bar2 = ax.bar(x + width/2, counts[1], width, label=f'{sensitive_attr} = 1', color='green')

    # Labels and formatting
    ax.set_xlabel('Y')
    ax.set_ylabel('Relative Frequency [%]')
    ax.set_ylim(0, 100)
    ax.set_title(f'Distribution of Y by {sensitive_attr}')
    ax.set_xticks(x)
    ax.set_xticklabels(counts.index)

    # Add percentage labels to segments greater than 0
    for container in ax.containers:
        labels = [f'{v:.0f}%' if v > 0 else '' for v in container.datavalues]
        ax.bar_label(container, labels=labels, label_type='center', fontsize=8, color='black')
    ax.legend()
    
    plt.tight_layout()
    
    plt.savefig(f'results\\plots\\dataset\\conditional_distribution_{sensitive_attr}.png')

def plot_conditional_distribution_combined(data):
    """
    Plot relative frequency (%) of Y=1 conditional on sensitive attributes A1 and A2.
    Bars for 0/1 values of A1 and A2 in red/green respectively,
    grouped side-by-side for A1 and A2.
    """

    # Calculate P(Y=1 | A1=0/1)
    counts_A1 = data.groupby(['A1', 'Y']).size().unstack(fill_value=0)
    prop_A1 = counts_A1[1] / counts_A1.sum(axis=1) * 100  # % where Y=1 for each A1 group

    # Calculate P(Y=1 | A2=0/1)
    counts_A2 = data.groupby(['A2', 'Y']).size().unstack(fill_value=0)
    prop_A2 = counts_A2[1] / counts_A2.sum(axis=1) * 100  # % where Y=1 for each A2 group

    # Positions on x-axis for groups: two main groups (A1 and A2)
    x = np.arange(2)  # 0: A1, 1: A2
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))

    # Bars for value=0 (red)
    bar0 = ax.bar(x - width/2, [prop_A1.get(0, 0), prop_A2.get(0, 0)], width, label='A=0', color='red')
    # Bars for value=1 (green)
    bar1 = ax.bar(x + width/2, [prop_A1.get(1, 0), prop_A2.get(1, 0)], width, label='A=1', color='green')

    ax.set_xticks(x)
    ax.set_xticklabels(['A1', 'A2'])
    ax.set_xlabel('Sensitive Attribute')
    ax.set_ylabel('Relative Frequency of Y=1 [%]')
    ax.set_ylim(0, 100)
    # ax.set_title('Distribution of Y=1 given sensitive attributes')

    # Add percentage labels to segments greater than 0
    for container in ax.containers:
        labels = [f'{v:.2f}%' if v > 0 else '' for v in container.datavalues]
        ax.bar_label(container, labels=labels, label_type='center', fontsize=8, color='black')

    ax.legend()

    plt.tight_layout()
    
    plt.savefig(f'results\\plots\\dataset\\conditional_distribution_combined.png')

def plot_conditional_distribution_subgroups(data, sensitive_attr, condition_col, simplify):
    """
    Plots the conditional distribution of Y given a sensitive attribute and a condition column.
    Args:
        data (pd.DataFrame): DataFrame containing the dataset with columns 'Y', sensitive attribute, and condition column.
        sensitive_attr (str): The name of the sensitive attribute column in the DataFrame.
        condition_col (str): The name of the condition column in the DataFrame.
        simplify (bool): If True, only plots cases where Y=1.
    """

    # Group and count: (sensitive_attr, condition_col, target_col)
    grouped = data.groupby(['Y', sensitive_attr, condition_col]).size().unstack(fill_value=0)

    # Normalize to percentage
    denominator = data.groupby([sensitive_attr, condition_col]).size().unstack(fill_value=0)
    grouped = grouped.div(denominator, axis=0) * 100
    grouped = grouped.fillna(0)

    # Create combined index labels
    grouped.index = [f'Y={y}, {sensitive_attr}={a}' for y, a in grouped.index]

    # Only plot cases with Y=1
    if simplify:
        grouped = grouped.loc[grouped.index.str.contains(f'Y=1')]

    # Plot
    ax = grouped.plot(kind='bar', stacked=False, figsize=(10, 6), width=0.5 ,colormap='winter')

    # Formatting
    ax.set_ylabel('Relative Frequency [%]D')
    ax.set_title(f'Distribution of Y by {sensitive_attr} and {condition_col}')
    ax.legend(title=condition_col, bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.xticks(rotation=45, ha='right')

    # Add percentage labels to segments greater than 0
    for container in ax.containers:
        labels = [f'{v:.0f}%' if v > 0 else '' for v in container.datavalues]
        ax.bar_label(container, labels=labels, label_type='center', fontsize=8, color='black')

    plt.tight_layout()
    
    plt.savefig(f'results\\plots\\dataset\\conditional_distribution_{sensitive_attr}_{condition_col}.png')

if __name__ == "__main__":
    # Load the dataset
    data = pd.read_csv('data\data.csv')
    # Plot conditional distributions for sensitive attributes
    for sens_attr in ['A1', 'A2']:
            plot_conditional_distribution(data, sens_attr)
    # Plot combined conditional distribution for both sensitive attributes
    plot_conditional_distribution_combined(data)
    # Plot conditional distributions for subgroups
    for attr in ['X1', 'X2']:
         plot_conditional_distribution_subgroups(data, 'A1', attr, simplify=True)
    for attr in ['X3', 'X4', 'M']:
         plot_conditional_distribution_subgroups(data, 'A2', attr, simplify=True)

    print("[INFO] Conditional distribution plots saved in 'results/plots/dataset'.")