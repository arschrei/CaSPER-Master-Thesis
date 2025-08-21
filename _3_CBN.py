import pandas as pd
from pgmpy.models import DiscreteBayesianNetwork
from cbn.GroundTruth import CBN_ground_truth
from cbn.MLE import CBN_MLE

def run_cbn(data):
    """
    Run the CBN generation and comparison process.
    This function generates the ground truth CBN and the MLE CBN, then compares them.
    """
    # Generate the ground truth CBN
    CBN_gt = CBN_ground_truth(df=data, save=True)

    # Generate the MLE CBN using count-based method
    CBN_mle = CBN_MLE(df=data, save=True, smoothing=0)

    return CBN_gt, CBN_mle

if __name__ == "__main__":
    # Run the CBN generation and comparison
    CBN_gt, CBN_mle = run_cbn(data = pd.read_csv('data\\data_test.csv'))
    print("[INFO] CBN generation and comparison completed successfully.")
