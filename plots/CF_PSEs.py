import pandas as pd
import matplotlib.pyplot as plt

def plot_pse_cf_distributions():
    '''
    Plots the distribution of Counterfactual Path-Specific Effects (PSE_cf) values for each path of interest (pi_path)
    for different sensitive attributes and base values, and saves the plots to files.
    This function reads the PSE results and PSE_cf results from CSV files, filters the data based on sensitive attributes
    and base values, and generates histograms for each pi_path.
    The plots are saved in the 'results/plots/cf_distributions' directory.
    '''
    # read the pse results from the csv file
    df = pd.read_csv('results\pse_results.csv', sep=';')

    # define sensitive attributes
    sensitive_attrs = ['A1', 'A2']

    # define base values
    base_values = [0,1]

    for sensitive_attr in sensitive_attrs:
        # read the pse_cf results from the csv file
        file_path = f'results\\pse_cf_{sensitive_attr}_results.csv'
        df_cf= pd.read_csv(file_path, sep=';')
        # iterate over base values
        for base_value in base_values:
            # filter on entities with base value
            df_cf_filtered = df_cf[df_cf['base_value'] == base_value]
            # filter on CBN_gt model, sense_attr and base value
            df_filtered = df[(df['model'] == 'gt') & (df['sensitive_attr'] == sensitive_attr) & (df['base_value'] == base_value)]
            # plot distribution of PSE_cf values for each pi_path with an own plot for each pi_path
            pi_paths = df_cf_filtered['pi_path'].unique()
            for pi_path in pi_paths:
                plt.figure(figsize=(10, 6))
                path_data = df_cf_filtered[df_cf_filtered['pi_path'] == pi_path]
                plt.hist(path_data['pse_cf'], bins=30, alpha=0.7, color='blue')
                # add vertical line for pse value from the original PSE results
                pse_value = df_filtered[df_filtered['pi_path'] == pi_path]['pse'].values[0]
                plt.axvline(pse_value, color='red', linestyle='dashed', linewidth=1, label=f'PSE: {pse_value}')
                # plt.title(f'Distribution of PSE_cf values for pi_path: {pi_path}')
                # plt.xlabel(f'PSE_cf values sensitive attribute: {sensitive_attr}, base value: {base_value}')
                plt.legend()
                plt.xlabel('Counterfactual Path-Specific Effect')
                plt.ylabel('Frequency')
                plt.grid(axis='y', alpha=0.75)
                # plt.show()
                plt.tight_layout()
                plt.savefig(f'results\\plots\\cf_distributions\\pse_cf_distribution_{sensitive_attr}_{base_value}_{pi_path}.png')
                plt.close()
        
if __name__ == "__main__":
    # Call the function to plot PSE_cf distributions
    plot_pse_cf_distributions()
    print("[INFO] Plotted and saved Counterfactual Path-Specific Effects (PSE_cf) distributions.")