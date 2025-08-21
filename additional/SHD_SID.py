from pgmpy.metrics import SHD
from pgmpy.readwrite import BIFReader
import pandas as pd
import networkx as nx
import random
import numpy as np
import torch
from cdt.metrics import SID

def compute_shd_sid(model):
    """
    Computes the Structural Hamming Distance (SHD) and Structural Independence Distance (SID) for a given Causal Bayesian Network (CBN).
    
    Args:
        model: CBN model to evaluate.
    
    Returns:
        tuple: SHD and SID values.
    """
    # Set seeds
    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    # Ensure deterministic behavior
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Ground truth model
    reader = BIFReader('results\cbns\CBN_gt.bif')
    ground_truth = reader.get_model()

    # Compute SHD
    shd_value = SHD(ground_truth, model)

    # Ensure node order is consistent
    if isinstance(ground_truth, nx.DiGraph) and isinstance(model, nx.DiGraph):
        node_order = list(ground_truth.nodes())
        model = nx.relabel_nodes(model, {node: node for node in node_order})

    # Compute SID
    sid_value = int(SID(ground_truth, model))

    return shd_value, sid_value

if __name__ == "__main__":

    # Initialize results dictionary
    results = {}

    # Initialize models dictionary
    models ={}

    # Add the ground truth model for test correctness
    models['gt'] = nx.drawing.nx_pydot.read_dot('results\causal_diagrams\causal_diagram.dot')

    # Add the FairTrade model
    models['FairTrade'] = nx.drawing.nx_pydot.read_dot('results\causal_diagrams\causal_diagram_FairTrade.dot')

    # Add FaGGM models
    lambda_values = [0, 0.1, 0.5, 1.0]
    sensitive_attrs = ['A1', 'A2']

    for lambda_value in lambda_values:
            for attr in sensitive_attrs:
                reader = BIFReader(f'results\\FaGGM\\CBN_sample_lambda_{lambda_value}_{attr}')
                cbn = reader.get_model()
                models[f'FaGGM_{lambda_value}_{attr}'] = cbn

    # Compute SHD and SID for each model
    for model_name, model in models.items():
        shd_value, sid_value = compute_shd_sid(model)
        results[model_name] = {
            'SHD': shd_value,
            'SID': sid_value
        }

    # Convert results to DataFrame
    results_df = pd.DataFrame.from_dict(results, orient='index').reset_index()
    results_df.columns = ['Model', 'SHD', 'SID']
    # Save results to CSV
    results_df.to_csv('additional\\results\\shd_sid_results.csv', index=False, header=True, sep=';')

    print(f"[INFO] Computed and saved SHD and SID results to 'additional\\results\\shd_sid_results.csv'.")