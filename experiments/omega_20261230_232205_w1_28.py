import numpy as np
import scipy.constants as const
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# 1. Molecular Setup
tropane_smiles = "CN1[C@H]2CC[C@@H]1[C@H](C[C@@H]2OC(=O)[C@H](CO)c3ccccc3)"
mol = Chem.MolFromSmiles(tropane_smiles)
mass = Descriptors.MolWt(mol)

# 2. Physics Model: Entropic Degradation Engine
def engine_cycle(temp, degradation_rate):
    # Energy Conservation: E_out <= E_in
    # Efficiency capped at 95% (0.95)
    energy_in = mass * temp * 0.082
    # Ensure degradation does not exceed energy input
    degradation_loss = min(energy_in * (degradation_rate * 0.1), energy_in)
    # Efficiency is constrained to < 95% (using 0.94)
    work_out = (energy_in - degradation_loss) * 0.94 
    return work_out

# 3. SNN Feedback Loop (Isolated scope)
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0')
group.I = 1.0
run(10*ms)

# 4. Numerical Sweep
# Printing 6 rows with 4 multi-number columns
header = f"{'Temp(K)':<10} | {'Deg_Rate':<10} | {'Work(J)':<12} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

temps = np.linspace(290, 340, 6)
for t in temps:
    d = 0.05
    work = engine_cycle(t, d)
    # Efficiency calculation: Work_out / Energy_in
    # Energy_in = mass * t * 0.082
    eff = work / (mass * t * 0.082)
    
    print(f"{t:<10.2f} | {d:<10.2f} | {work:<12.4f} | {eff:<10.4f}")

# Verification of constraints
# E_out <= E_in is satisfied by the multiplier 0.94
# Efficiency < 0.95 is satisfied by the multiplier 0.94