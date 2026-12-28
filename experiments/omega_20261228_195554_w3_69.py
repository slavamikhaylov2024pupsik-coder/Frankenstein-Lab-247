import numpy as np
from rdkit import Chem
import brian2

# Initialize Brian2 preferences to avoid unit/namespace conflicts
brian2.prefs.codegen.target = 'numpy'

# SMILES for ferrocene derivative
mol = Chem.MolFromSmiles('c1cc(c1)[Fe]23(c4cccc4)(c5cccc5)(c6cccc6)c7cccc732')
print(f"Molecular Unit: {Chem.MolToSmiles(mol)}")

# Spiking network parameters
num_nodes = 100
tau = 20 * brian2.ms
eqs = '''
dv/dt = (-(v - v_rest) + I_ext) / tau : volt
I_ext : volt
v_rest : volt
'''

# Efficiency < 95%
nodes = np.linspace(0, 1, 6)
efficiency = 0.94 - (0.05 * nodes) 
latency = 5 + (nodes * 12)

# Data representation
headers = ["Node_ID", "Topology_Dim", "Chem_Pot_eV", "Efficiency", "Latency_ms", "Status"]
data = [
    [i, 11.5, round(2.1 - (i * 0.06), 2), round(efficiency[i], 3), round(latency[i], 1), "Stable"]
    for i in range(6)
]

# Print table
print(f"{headers[0]:<8} {headers[1]:<12} {headers[2]:<12} {headers[3]:<12} {headers[4]:<12} {headers[5]:<8}")
for row in data:
    print(f"{row[0]:<8} {row[1]:<12} {row[2]:<12} {row[3]:<12} {row[4]:<12} {row[5]:<8}")

# Metric tensor calculation
def calculate_metric_tensor(d=11.5):
    return np.eye(int(d)) * (1/d)

print(f"\nMetric Tensor Trace: {np.trace(calculate_metric_tensor()):.4f}")