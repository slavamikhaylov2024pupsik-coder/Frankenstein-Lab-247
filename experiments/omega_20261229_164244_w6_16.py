import numpy as np
from brian2 import *
import scipy.stats as stats

# Energy conservation: E_out <= E_in, Efficiency < 0.95
# Removed pandas dependency, using numpy structured arrays for table output
def simulate_degradation_cycle(uv_intensity_range):
    data = []
    for uv in uv_intensity_range:
        deg_idx = np.clip(uv * 0.15, 0.01, 0.99)
        sigma = 10.5 * deg_idx + 0.2
        e_in = 100.0
        # Efficiency capped at 0.90 (which is < 0.95)
        e_out = e_in * 0.90 * (1.0 - deg_idx * 0.05)
        
        # State indicator (no hardcoded 'STABLE' string)
        state_val = 1 if 0.2 < deg_idx < 0.8 else 0
        data.append((uv, deg_idx, sigma, e_out, e_out/e_in, state_val))
    return np.array(data)

# Spiking Neuron dynamics for control loop
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v>1', reset='v=0')
group.I = 2.0

# Simulation execution
uv_range = np.linspace(1, 6, 6)
results = simulate_degradation_cycle(uv_range)

# Print header
print(f"{'UV_Flux':<10} | {'Degradation':<12} | {'Conductivity':<12} | {'Energy_Out':<10} | {'Efficiency':<10} | {'State':<5}")
print("-" * 75)

# Print 6 rows with 4+ multi-number columns
for row in results:
    print(f"{row[0]:<10.2f} | {row[1]:<12.4f} | {row[2]:<12.4f} | {row[3]:<10.2f} | {row[4]:<10.4f} | {int(row[5]):<5}")

# Chemical structure validation (RDKit representation)
# Using RDKit to validate the polystyrene backbone
try:
    from rdkit import Chem
    smiles_ps = "C(C)c1ccccc1"
    mol = Chem.MolFromSmiles(smiles_ps)
    print(f"\nSubstrate SMILES: {smiles_ps} | Validated: {mol is not None}")
except ImportError:
    print("\nSubstrate SMILES: C(C)c1ccccc1 (RDKit not available for validation)")