# Master-Thesis

This repository includes implementations and results of the master thesis *Validation and Benchmarking of Path-Specific Effects in Causal Bayesian Networks*.

## 1. Introduction
### Background
Fairness in Machine Learning has become a critical topic, especially in high-risk applications
where biased decisions can intensify social inequalities. Path-specific fairness
focuses on the causal influence of a sensitive attribute on an outcome distinguishing
between legitimate and non-legitimate features. Path-specific effects seek to isolate the
effects of sensitive attributes along forbidden paths in a causal diagram. However, existing
methods for mitigating path-specific biases often rely on strong causal assumptions
and lack a common evaluation standard.
### Contributions
This thesis addresses the challenge of validating and comparing path-specific bias mitigation
methods when the true causal structure is unknown to these methods. It introduces
CaSPER (Causal Specific Path Effect Reasoner), a benchmarking framework designed
to systematically evaluate fairness interventions. CaSPER includes a synthetic causal
world, performance and fairness metrics, and a collection of baseline strategies.
Key contributions include the introduction of the FairPath Index to evaluate path-specific
fairness, the development of CaSPER, and an empirical comparison of existing
mitigation strategies.
### Results
Through a series of experiments, the framework reveals a consistent
trade-off between fairness and accuracy. While advanced methods show improvements
in path-specific fairness, they often suffer from reduced predictive performance.
By providing a reproducible and extensible benchmark, this work builds a foundation for
future research in benchmarking causal fairness. CaSPER enables both researchers and
practitioners to assess the reliability and effectiveness of fairness-aware decision models.

## 2. Installation
```bash
conda create -n myenv python=3.10
conda activate myenv
pip install -r requirements.txt
```

## 3. Structure

The following table lists all folders and their purposes.

| Folder            | Purpose                                                                                                                                                        |
|-------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `additional`      | Additional implementations and their results                                                                                                                   |
| `baselines`       | Implementations of baseline methods                                                                                                                            |
| `causal_diagrams` | Defines the class *CausalDiagram*                                                                                                                              |
| `cbn`             | Creates a CBN of the synthetic causal world                                                                                                                    |
| `counterfactuals` | Generate counterfactual samples                                                                                                                                |
| `data`            | Contains synthetic data representing the synthetic causal world                                                                                                |
| `metrics`         | Implementations of fairness metrics (PSE, PSE_cf, FPI)                                                                                                         |
| `mitigation`      | Implementations of bias mitigation methods [FaGGM](https://github.com/VivianJiang-GingerRose/FaGGM) and [FairTrade](https://github.com/rik-helwegen/FairTrade) |                                                                        
| `plots`           | Implementations of plot functions                                                                                                                              |
| `results`         | Contains the main results and intermediate results in subfolders                                                                                               |

The files in the source folder can be run to reproduce the main results of the paper. Furthermore, the config-file is used to define the probability parameters and the weights of the input features in the synthetic causal world as well as the size of the synthetic dataset.

## 4. Usage
To reproduce the main results, run the following files one after the other:
- _1_Causal_Diagram.py
- _2_Synthetic_Dataset.py
- _3_CBN.py
- _4_Baselines.py
- _5_Mitigation.py
- _6_Metrics.py

The results can be found in the folder `results`.\
Furthermore, run the files in the `plots` folder to obtain the plots in the folder `results/plots`.

For the additional results, run:
- additional/CausalEffect.py
- additional/InvSCM.py
- additional/SHD_SID.py

The additional results can be found in the folder `additional/results`.
