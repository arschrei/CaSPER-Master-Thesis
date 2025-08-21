import pandas as pd
import networkx as nx
import dowhy.gcm as gcm

def ISCM(graph_path, data_path):
    """
    Invertible Structural Causal Model (ISCM) function to fit a causal model
    and evaluate it using the provided graph and data.
    Args:
        graph_path (str): Path to the causal graph in DOT format.
        data_path (str): Path to the CSV file containing the data.
    Returns:
        model (gcm.InvertibleStructuralCausalModel): The fitted causal model.
        summary_auto_assignment (dict): Summary of the auto-assignment of causal mechanisms.
        summary_evaluation (dict): Summary of the evaluation of the causal model.
    """

    # Load the data and graph
    data = pd.read_csv(data_path)
    graph = nx.drawing.nx_pydot.read_dot(graph_path)

    # Ensure the graph is directed
    if not graph.is_directed():
        graph = graph.to_directed() 

    # Initialize the Invertible Structural Causal Model
    model = gcm.InvertibleStructuralCausalModel(graph)

    # Assign the data automatically to the model
    summary_auto_assignment = gcm.auto.assign_causal_mechanisms(model, data)

    # Fit the model with the data
    gcm.fit(model, data)

    # Evaluate the causal model
    summary_evaluation = gcm.evaluate_causal_model(model, data)

    return model, summary_auto_assignment, summary_evaluation

if __name__ == "__main__":

    # Define the paths for the graph and data
    graph_path = "results\\causal_diagrams\\causal_diagram.dot"
    data_path = "data\\data.csv" 

    model, summary_auto_assignment, summary_evaluation = ISCM(graph_path, data_path)

    # Save summary results as txt files
    with open('additional\\results\\auto_assignment_summary.txt', 'w') as f:
        f.write(str(summary_auto_assignment))
    with open('additional\\results\\evaluation_summary.txt', 'w') as f:
        f.write(str(summary_evaluation))

    print("[INFO] Invertible Structural Causal Model (ISCM) completed successfully.")
    print("[INFO] Auto-assignment and evaluation summaries saved to 'additional/results/' directory.")