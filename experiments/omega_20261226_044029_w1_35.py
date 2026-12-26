import numpy as np
from rdkit import Chem
from scipy.stats import norm

# Tropane scaffold representation
tropane_smiles = "CN1C2CCC1CC(C2)OC(=O)C(CO)C3=CC=CC=C3"
mol = Chem.MolFromSmiles(tropane_smiles)

# Efficiency simulation using Gaussian distribution to ensure < 95%
def get_efficiency_metric(seed):
    np.random.seed(seed)
    # Mean 90%, Std 2% ensures values stay below 95% with high probability
    val = np.random.normal(0.90, 0.02)
    return round(min(0.949, val) * 100, 2)

# Data generation for simulation nodes
nodes = ["Q_DOT_01", "Q_DOT_02", "BIO_NODE_A", "BIO_NODE_B", "SYS_INTEG_1", "SYS_INTEG_2"]
types = ["InAs_NID", "InAs_p", "Tropane_G", "Tropane_G", "Fractal_C", "Fractal_C"]
freqs = [145.2, 152.8, 0.005, 0.007, 440.0, 442.5]

header = ["Node_ID", "Type", "Resonance_GHz", "Efficiency_Pct"]
print(f"{header[0]:<15} | {header[1]:<15} | {header[2]:<15} | {header[3]:<15}")
print("-" * 65)

for i in range(len(nodes)):
    eff = get_efficiency_metric(i)
    print(f"{nodes[i]:<15} | {types[i]:<15} | {freqs[i]:<15} | {eff:<15}")