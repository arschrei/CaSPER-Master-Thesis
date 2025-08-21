import pandas as pd
from dowhy import CausalModel
from dowhy.causal_estimators.linear_regression_estimator import LinearRegressionEstimator
import warnings
warnings.filterwarnings('ignore')

def causal_effect_estimator(data_path, sensitive_attr, target_column, graph):
    """
    Estimate the Average Treatment Effect (ATE), Natural Direct Effect (NDE), and Natural Indirect Effect (NIE)
    using DoWhy causal inference framework.
    Args:
        data_path (str): Path to the dataset CSV file.
        sensitive_attr (str): The sensitive attribute to be treated as treatment.
        target_column (str): The target column for the outcome variable.
        graph (str): Path to the causal graph in DOT format.
    Returns:
        dict: A dictionary containing the estimated effects (ATE, NDE, NIE) for the sensitive attribute.
    """
    
    # Load the data
    data = pd.read_csv(data_path)

    # Define the model
    model = CausalModel(
        data=data,
        treatment=sensitive_attr,
        outcome=target_column,
        graph=graph)  

    # Identify ATE
    identified_estimand_ate = model.identify_effect(estimand_type="nonparametric-ate", proceed_when_unidentifiable=True)
    
    # Estimate ATE
    causal_estimate_ate = model.estimate_effect(identified_estimand_ate,
                                            method_name="backdoor.linear_regression",
                                            test_significance=False)

    # Identify NDE
    identified_estimand_nde = model.identify_effect(estimand_type="nonparametric-nde", proceed_when_unidentifiable=True)

    # Estimate NDE
    causal_estimate_nde = model.estimate_effect(identified_estimand_nde,
                                        method_name="mediation.two_stage_regression",
                                       confidence_intervals=False,
                                       test_significance=False,
                                        method_params = {
                                            'first_stage_model': LinearRegressionEstimator,
                                            'second_stage_model': LinearRegressionEstimator})

    # Identify NIE
    identified_estimand_nie = model.identify_effect(estimand_type="nonparametric-nie", proceed_when_unidentifiable=True)

    # Estimate NIE
    causal_estimate_nie = model.estimate_effect(identified_estimand_nie,
                                        method_name="mediation.two_stage_regression",
                                       confidence_intervals=False,
                                       test_significance=False,
                                        method_params = {
                                            'first_stage_model': LinearRegressionEstimator,
                                            'second_stage_model': LinearRegressionEstimator})
    
    # Return the estimated effects
    return {# filename of data
        "data": data_path,
        "sensitive_attr": sensitive_attr,
        "ATE": causal_estimate_ate.value,
        "NDE": causal_estimate_nde.value,
        "NIE": causal_estimate_nie.value
    }

if __name__ == "__main__":

    # Define datasets, sensitive attributes and target column
    sensitive_attrs = ['A1', 'A2']
    target_column = 'Y'
    data =[
        'data/data.csv',
        'data/data_train.csv',
        'data/data_test.csv'
    ]

    # Define the causal graph
    graph = "results\causal_diagrams\causal_diagram.dot"

    # Run the causal effect estimator for each sensitive attribute
    results = []
    for df in data:
        for attr in sensitive_attrs:
            result = causal_effect_estimator(df, attr, target_column, graph)
            results.append(result)

    # Convert results to DataFrame and save to CSV
    results_df = pd.DataFrame(results)
    results_df.to_csv('additional\\results\\causal_effects_estimations.csv', index=False, sep=';')

    print("[INFO] Causal effect estimations completed and saved to 'additional/results/causal_effects_estimations.csv'.")