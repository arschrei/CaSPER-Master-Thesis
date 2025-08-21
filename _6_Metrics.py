import pandas as pd
from metrics.PSE import compute_pse, get_pi_paths
from metrics.PSE_CF import compute_pse_cf
from metrics.FPI import compute_FPI, plot_metrics_distribution, plot_fpi_distribution
from counterfactuals.CounterfactualSamples import generate_cf_samples
from cbn.MLE import CBN_MLE
from pgmpy.readwrite import BIFReader
from pgmpy.inference.CausalInference import CausalInference
from tqdm import tqdm

def run_pse(cbns):
    """
    Computes Path-Specific Effects (PSE) for given Causal Bayesian Networks (CBNs) and saves the results to a CSV file.
    Args:
        cbns (dict): Dictionary of Causal Bayesian Networks where keys are model names and values are the models.
    Returns:
        pd.DataFrame: DataFrame containing the PSE results.
    """

    # Sample list to collect PSE results
    pse_results = []

    # Iterate over sensitive attributes and their base values
    for sensitive_attr in ['A1', 'A2']:
        # Get the paths of interest (PI) for the sensitive attribute
        pi_paths = get_pi_paths(sensitive_attr)
        # Iterate over base values (0 and 1)
        for base_value in [0,1]:
            # Iterate over each path of interest       
            for pi_path in pi_paths:
                # Iterate over each CBN model
                for name, model in cbns.items():
                    # Compute PSE
                    pse = compute_pse(model=model, sens_attr=sensitive_attr, base_val=base_value, pi_paths=pi_path)
                    
                    # Append results to the list
                    pse_results.append({
                        'model': name,
                        'sensitive_attr': sensitive_attr,
                        'base_value': base_value,
                        'pi_path': pi_path,
                        'pse': pse
                    })
            

    # Convert results to DataFrame
    pse_results_df = pd.DataFrame(pse_results)

    # Round pse values to 5 decimal places
    pse_results_df['pse'] = pse_results_df['pse'].round(5)

    return pse_results_df


def run_pse_cf(df, quarter=1):
    """
    Computes Counterfactual Path-Specific Effects (PSE_cf) for given data and saves intermediate results to CSV files.
    
    Args:
        df (pd.DataFrame): DataFrame containing the data for which PSE_cf is to be computed.
        quarter (int): The quarter for which to compute PSE_cf (1 to 4).
    Returns:
        pd.DataFrame: DataFrame containing all the PSE_cf results.
    """
    # Define the scope of the data
    scope = len(df)

    # Calculate the range for the given quarter
    quarter_size = scope // 4
    start_idx = (quarter - 1) * quarter_size
    end_idx = scope if quarter == 4 else quarter * quarter_size

    # Read the ground truth CBN model
    reader = BIFReader('results\cbns\CBN_gt.bif')
    gt_model = reader.get_model()
    infer = CausalInference(model=gt_model)

    for sens_attr in ['A1', 'A2']:
        pi_paths = get_pi_paths(sens_attr)
        partial_results = []

        for pos in tqdm(range(start_idx, end_idx), desc=f"Processing {sens_attr} (Quarter {quarter}/4)"):
            try:
                cf_data = generate_cf_samples(df, sensitive_attr=str(sens_attr), position=pos)
                base_val = 1 - cf_data[sens_attr][pos]
                q_baseline= infer.query(['Y'], evidence={'A1': str(df['A1'].iloc[pos]),
                                                        'X1': str(df['X1'].iloc[pos]),
                                                        'X2':str(df['X2'].iloc[pos]),
                                                        'A2': str(df['A2'].iloc[pos]),
                                                        'X3': str(df['X3'].iloc[pos]),
                                                        'X4':str(df['X4'].iloc[pos]),
                                                        'M': str(df['M'].iloc[pos])
                                                        } ,
                                                        show_progress=False)
                
                try:
                # Attempt to access the value for state as integer
                    base_line = q_baseline.values[q_baseline.state_names['Y'].index(1)]
                except ValueError:
                # Else access state name as string
                    base_line = q_baseline.values[q_baseline.state_names['Y'].index('1')]

                cbn = CBN_MLE(df=cf_data, save=False, smoothing=0)

                for pi_path in pi_paths:
                    pse_cf = compute_pse_cf(model=cbn, sens_attr=sens_attr, base_val=base_val, pi_paths=pi_path, baseline=base_line)
                    partial_results.append({
                        'position': pos,
                        'sensitive_attr': sens_attr,
                        'base_value': base_val,
                        'pi_path': str(pi_path),
                        'pse_cf': pse_cf
                    })

            except Exception as e:
                print(f"[ERROR] Failed at position {pos} for {sens_attr}: {e}")
                continue

        # Save this quarter's results
        filepath = f"results\\pse_cf\\pse_cf_{sens_attr}_results_part{quarter}.csv"
        pd.DataFrame(partial_results).to_csv(filepath, index=False, sep=';')
        print(f"[INFO] Saved: {filepath}")

    print(f"[INFO] Completed PSE_cf calculations for sensitive attribute '{sens_attr}', quarter {quarter}/4.")


def run_fpi(df, models):
    """
    Computes FairPath Index (FPI) for given PSE results and specified models.
    
    Args:
        df (pd.DataFrame): DataFrame containing the PSE results.
        models (list): List of model names to compute FPI for.
    
    Returns:
        pd.DataFrame: DataFrame containing the FPI results.
    """
    fpi_results = compute_FPI(df, models)

    # Save the results to a CSV file
    fpi_results.to_csv('results\\fpi_results.csv', sep=';', index=False)

    # Plot the distribution of metrics
    plot_metrics_distribution(fpi_results)
    plot_fpi_distribution(fpi_results)

    return fpi_results

if __name__ == "__main__":

    # (1) Compute Path-Specific Effects (PSE)

    # Load the Causal Bayesian Networks (CBNs) from BIF files
    cbn_models = ['gt', 'mle', 'log_reg', 'ftu_A1', 'ftu_A2',
                  'rw_A1', 'rw_A2', 'pr_A1', 'pr_A2',
                  'FaGGM_0_A1', 'FaGGM_0_A2', 'FaGGM_0.1_A1', 'FaGGM_0.1_A2',
                  'FaGGM_0.5_A1', 'FaGGM_0.5_A2','FaGGM_1.0_A1', 'FaGGM_1.0_A2',
                  "FairTrade_['A1']", "FairTrade_['X1']", "FairTrade_['X2']",
                  "FairTrade_['A1', 'X1']", "FairTrade_['A1', 'X2']",
                  "FairTrade_['X1', 'X2']", "FairTrade_['A1', 'X1', 'X2']",
                  "FairTrade_['A2']", "FairTrade_['X3']", "FairTrade_['M', 'X4']",
                  "FairTrade_['A2', 'X3']", "FairTrade_['A2', 'M', 'X4']",
                  "FairTrade_['X3', 'M', 'X4']", "FairTrade_['A2', 'X3', 'M', 'X4']",
                  "FairTrade_gt_['A1']", "FairTrade_gt_['X1']", "FairTrade_gt_['X2']",
                  "FairTrade_gt_['A1', 'X1']", "FairTrade_gt_['A1', 'X2']",
                  "FairTrade_gt_['X1', 'X2']", "FairTrade_gt_['A1', 'X1', 'X2']",
                  "FairTrade_gt_['A2']", "FairTrade_gt_['X3']", "FairTrade_gt_['M', 'X4']",
                  "FairTrade_gt_['A2', 'X3']", "FairTrade_gt_['A2', 'M', 'X4']",
                  "FairTrade_gt_['X3', 'M', 'X4']", "FairTrade_gt_['A2', 'X3', 'M', 'X4']"]
    cbns = {}

    for model_name in cbn_models:
        # Read the Bayesian Network from a BIF file
        reader = BIFReader(f"results\\cbns\\CBN_{model_name}.bif")
        model = reader.get_model()
        # Store the model in a dictionary
        cbns[model_name] = model

    # Run PSE calculations
    pse_results = run_pse(cbns)

    # Save to CSV
    pse_results.to_csv("results\\pse_results.csv", index=False, header=True, sep=';')
    print(f"[INFO] Computed and saved Path-Specific Effects (PSE) results to 'results\\pse_results.csv'.")

    # # (2) Compute Counterfactual Path-Specific Effects (PSE_cf)

    # # Load the test data
    # test_df = pd.read_csv('data\\data_test.csv')
    # # Run PSE_cf calculations
    # for quarter in range(1, 5):
    #     run_pse_cf(test_df, quarter=quarter)

    # print(f"[INFO] Completed Counterfactual Path-Specific Effects (PSE_cf) calculations for all quarters.")

    # (3) Compute FairPath Index (FPI)

    # Load and overwrite the PSE results to avoid filter problems
    pse_results = pd.read_csv("results\\pse_results.csv", sep=';')

    fpi_results = run_fpi(pse_results, cbn_models)

    print(f"[INFO] Computed and saved FairPath Index (FPI) results to 'results\\fpi_results.csv'.")