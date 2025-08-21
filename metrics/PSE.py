from pgmpy.inference.CausalInference import CausalInference
from itertools import product, combinations
import warnings
warnings.filterwarnings("ignore")

# Indicator function 𝟙_pi
def indicator_path(base_val, var_list, pi_paths):
    """
    Indicator function for paths in a causal diagram.
    Args:
        base_val (float): Base value to return if the path is not in pi_paths.
        var_list (list): List of variables to check against pi_paths.
        pi_paths (list): List of paths to check against var_list.
    Returns:
        int: 1 if the set of variables in var_list is in pi_paths, else base_val.
    """
    return 1 - base_val if set(var_list) in [set(path) for path in pi_paths] else base_val

# ----------------- (1) Calculate PSEs for sensitive attribute A1 -----------------

def compute_pse_pi_a1(model, base_val, pi_paths):
    """
    Computes:
    PSE_pi_a1 = E[Y under pi-affected paths] - E[Y | A1=0],
    where E[Y under pi-affected paths] is:
      ∑_{x1, x2} P(x1 | A1=𝟙_pi([A1,X1,Y])) · P(x2 | A1=𝟙_pi([A1,X2,Y])) ·
                P(Y=1 | A1=𝟙_pi([A1,Y]), x1, x2)

    Args:
        model: pgmpy BayesianModel with fitted CPDs
        base_val: the base value for the sensitive attribute
        pi_paths: a set of tuples/lists of variable names representing affected paths

    Returns:
        Float value of PSE_pi_a1
    """
    # Initialize causal inference object
    infer = CausalInference(model=model)

    # Get all value domains
    x1_vals = model.get_cpds('X1').state_names['X1']
    x2_vals = model.get_cpds('X2').state_names['X2']


    # Determine values of A1 for affected paths
    a1_val_x1 = indicator_path(base_val=base_val,var_list=['A1', 'X1', 'Y'], pi_paths=pi_paths)
    a1_val_x2 = indicator_path(base_val=base_val,var_list=['A1', 'X2', 'Y'], pi_paths=pi_paths)
    a1_val_y  = indicator_path(base_val=base_val,var_list=['A1', 'Y'], pi_paths=pi_paths)

    # Precompute P(x1 | A1=𝟙_pi([A1,X1,Y]))
    try:
        # Attempt to access the value for state as integer
        px1 = infer.query(['X1'], evidence={'A1': a1_val_x1}, show_progress=False)
    except KeyError:
        # Else access state name as string
        px1 = infer.query(['X1'], evidence={'A1': str(a1_val_x1)}, show_progress=False)

    p_x1_dict = dict(zip(px1.state_names['X1'], px1.values))

    # Precompute P(x2 | A1=𝟙_pi([A1,X2,Y]))
    try:
        # Attempt to access the value for state as integer
        px2 = infer.query(['X2'], evidence={'A1': a1_val_x2}, show_progress=False)
    except KeyError:
        # Else access state name as string
        px2 = infer.query(['X2'], evidence={'A1': str(a1_val_x2)}, show_progress=False)

    p_x2_dict = dict(zip(px2.state_names['X2'], px2.values))

    # Main expectation sum
    total = 0.0
    for x1, x2 in product(x1_vals, x2_vals):
        p_x1 = p_x1_dict[x1]
        p_x2 = p_x2_dict[x2]

        try:
            # Attempt to access the value for state as integer
            q_y = infer.query(
                ['Y'],
                evidence={'A1': a1_val_y, 'X1': x1, 'X2': x2},
                show_progress=False
            )
        except KeyError:
            # Else access state name as string
            q_y = infer.query(
                ['Y'],
                evidence={'A1': str(a1_val_y), 'X1': x1, 'X2': x2},
                show_progress=False
            )
        # P(Y=1 | A1=𝟙_pi([A1,Y]), x1, x2)
        try:
            # Attempt to access the value for state as integer
            p_y1 = q_y.values[q_y.state_names['Y'].index(1)]
            # Else access state name as string
        except ValueError:
            p_y1 = q_y.values[q_y.state_names['Y'].index('1')]

        total += p_x1 * p_x2 * p_y1

    # Baseline: P(Y = 1 | A1 = base_val)
    try:
        # Attempt to access the value for state as integer
        q_baseline = infer.query(['Y'], evidence={'A1': base_val}, show_progress=False)
    except KeyError:
        # Else access state name as string
        q_baseline = infer.query(['Y'], evidence={'A1': str(base_val)}, show_progress=False)

    try:
        # Attempt to access the value for state as integer
        baseline = q_baseline.values[q_baseline.state_names['Y'].index(1)]
    except ValueError:
        # Else access state name as string
        baseline = q_baseline.values[q_baseline.state_names['Y'].index('1')]

    return total - baseline


# ----------------- (2) Calculate PSEs for sensitive attribute A2 -----------------

def compute_pse_pi_a2(model, base_val, pi_paths):
    """
    Computes:
    PSE_pi_A2 = E[Y under pi-affected paths] - E[Y | A2=0],
    where E[Y under pi-affected paths] is:
      ∑_{x3, x4, m} P(m | A2=𝟙_pi([A2,M,X4,Y])) · P(x4 | m) · 
                P(x3 | A2=𝟙_pi([A2,X3,Y])) · P(Y=1 | A2=𝟙_pi([A2,Y]), x3, x4)

    Args:
        model: pgmpy BayesianModel with fitted CPDs
        base_val: the base value for the sensitive attribute
        pi_paths: a set of tuples/lists of variable names representing affected paths

    Returns:
        Float value of PSE_pi_A2
    """
    # Initialize causal inference object
    infer = CausalInference(model=model)

    # Get all value domains
    x3_vals = model.get_cpds('X3').state_names['X3']
    x4_vals = model.get_cpds('X4').state_names['X4']
    m_vals = model.get_cpds('M').state_names['M']

    # Determine values of A2 for affected paths
    a2_val_mx4y = indicator_path(base_val=base_val,var_list=['A2', 'M', 'X4', 'Y'], pi_paths=pi_paths)
    a2_val_x3y  = indicator_path(base_val=base_val,var_list=['A2', 'X3', 'Y'], pi_paths=pi_paths)
    a2_val_y    = indicator_path(base_val=base_val,var_list=['A2', 'Y'], pi_paths=pi_paths)

    # Precompute P(x3 | A2=𝟙_pi([A2,X3,Y]))
    try:
        # Attempt to access the value for state as integer
        px3 = infer.query(['X3'], evidence={'A2': a2_val_x3y}, show_progress=False)
    except KeyError:
        # Else access state name as string
        px3 = infer.query(['X3'], evidence={'A2': str(a2_val_x3y)}, show_progress=False)

    p_x3_dict = dict(zip(px3.state_names['X3'], px3.values))

    # Precompute P(m | A2=𝟙_pi([A2,M,X4,Y]))
    try:
        # Attempt to access the value for state as integer
        q_m = infer.query(['M'], evidence={'A2': a2_val_mx4y}, show_progress=False)
    except KeyError:
        # Else access state name as string
        q_m = infer.query(['M'], evidence={'A2': str(a2_val_mx4y)}, show_progress=False)

    p_m_dict = dict(zip(q_m.state_names['M'], q_m.values))

    # Main expectation sum
    total = 0.0
    for x3, x4, m in product(x3_vals, x4_vals, m_vals):
        p_m = p_m_dict[m]
        p_x3 = p_x3_dict[x3]

        q_x4 = infer.query(
            ['X4'],
            evidence={'M': m},
            show_progress=False
        )

        p_x4 = q_x4.values[q_x4.state_names['X4'].index(x4)]

        try: 
            # Attempt to access the value for state as integer
            q_y = infer.query(
                ['Y'],
                evidence={'A2': a2_val_y, 'X3': x3, 'X4': x4},
                show_progress=False
            )
        except KeyError:
            # Else access state name as string
            q_y = infer.query(
                ['Y'],
                evidence={'A2': str(a2_val_y), 'X3': x3, 'X4': x4},
                show_progress=False
            )

        # P(Y=1 | A2=𝟙_pi([A2,Y]), x3, x4)
        try:
            # Attempt to access the value for state as integer
            p_y1 = q_y.values[q_y.state_names['Y'].index(1)]
        except ValueError:
            # Else access state name as string
            p_y1 = q_y.values[q_y.state_names['Y'].index('1')]

        total += p_m * p_x3 * p_y1 * p_x4

    # Baseline: P(Y = 1 | A2 = base_val)
    try:
        # Attempt to access the value for state as integer
        q_baseline = infer.query(['Y'], evidence={'A2': base_val}, show_progress=False)
    except KeyError:
        # Else access state name as string
        q_baseline = infer.query(['Y'], evidence={'A2': str(base_val)}, show_progress=False)

    try:
        # Attempt to access the value for state as integer
        baseline = q_baseline.values[q_baseline.state_names['Y'].index(1)]
    except ValueError:
        # Else access state name as string
        baseline = q_baseline.values[q_baseline.state_names['Y'].index('1')]

    return total - baseline

# ----------------- (3) Combine PSE functions -----------------

def compute_pse(model, sens_attr, base_val, pi_paths):
    """
    Computes the PSE for a given sensitive attribute and base value.
    """
    if sens_attr == 'A1':
        return compute_pse_pi_a1(model=model, base_val=base_val, pi_paths=pi_paths)
    elif sens_attr == 'A2':
        return compute_pse_pi_a2(model=model, base_val=base_val, pi_paths=pi_paths)
    else:
        raise ValueError("Invalid sensitive attribute. Choose 'A1' or 'A2'.")

    
def get_pi_paths(sensitive_attr):
    """
    Returns the paths affected by the given sensitive attribute.
    Args:
        sensitive_attr (str): The sensitive attribute ('A1' or 'A2').
    Returns:
        list: A list of tuples representing the paths affected by the sensitive attribute.
    """
    if sensitive_attr == 'A1':
        paths = [('A1', 'X1', 'Y'), ('A1', 'X2', 'Y'), ('A1', 'Y')]
        # Generate all subsets (power set)
        all_subsets = []
        for r in range(1, len(paths) + 1):
            subsets = combinations(paths, r)
            all_subsets.extend(subsets)
        
    elif sensitive_attr == 'A2':
        paths = [('A2', 'X3', 'Y'), ('A2', 'M', 'X4', 'Y'), ('A2', 'Y')]
        # Generate all subsets (power set)
        all_subsets = []
        for r in range(1, len(paths) + 1):
            subsets = combinations(paths, r)
            all_subsets.extend(subsets)
    
    return all_subsets