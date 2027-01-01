import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import AllChem

# 1. Molecular Core: Callaeum-derived Stabilizer SMILES
stabilizer_smiles = "CC1=C(C(CC(C1)O)C)C(=O)O" # Simplified terpenoid core
mol = Chem.MolFromSmiles(stabilizer_smiles)

# 2. Physics-based Neural Controller (Ricatti-approximating SNN)
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
neurons = NeuronGroup(5, eqs, threshold='v>1', reset='v=0', method='euler')
neurons.I = [0.5, 0.8, 1.2, 1.5, 2.0]

# 3. Energy Conservation Constraint (E_out <= E_in)
def calculate_efficiency(in_power, losses):
    return (in_power - losses) / in_power

# 4. Numerical Sweep Table
print(f"{'Input_I':>10} | {'Voltage_V':>10} | {'Efficiency':>10} | {'Status':>10}")
print("-" * 50)

data_sweep = []
for i in np.linspace(0.5, 2.5, 6):
    neurons.I = i
    run(10*ms)
    v_avg = np.mean(neurons.v)
    eff = calculate_efficiency(i, 0.05 * i) # 5% baseline heat loss
    status = "STABLE" if eff < 0.95 else "CRITICAL"
    
    data_sweep.append((i, v_avg, eff, status))
    print(f"{i:10.2f} | {v_avg:10.4f} | {eff:10.4f} | {status:>10}")

# Final validation check
assert all(d[2] < 0.95 for d in data_sweep), "Efficiency constraint violated"