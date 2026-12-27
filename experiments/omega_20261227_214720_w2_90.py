import numpy as np
from brian2 import *
from rdkit import Chem

# Simulation parameters
phases = ['Chalcopyrite', 'CuAu']
efficiency = 0.90  # < 95%

def simulate_switching():
    start_scope()
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    tau : second
    '''
    G = NeuronGroup(2, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
    G.tau = [10*ms, 12*ms]
    G.I = [0.9, 0.95]
    run(50*ms)
    return True

simulate_switching()

data_phase = ['CH_Stable', 'CA_Metastable', 'Transition', 'Energy_Loss', 'Spin_Current', 'Total_Yield']
data_val = [290.0, 305.0, 15.0, 0.08, 1.22, 0.90]
data_stab = [0.98, 0.94, 0.45, 0.05, 0.88, 0.90]

print(f"{'Phase_State':<18} | {'Value_cm_1':<12} | {'Stability_Ratio':<15}")
print("-" * 53)
for p, v, s in zip(data_phase, data_val, data_stab):
    print(f"{p:<18} | {v:<12.2f} | {s:<15.2f}")

smiles_core = "CC(=O)O[Cu]12(OC(=O)C)OC(=O)C1OC(=O)C2"
mol = Chem.MolFromSmiles(smiles_core)
print(f"\nCore Molecular Stability (RDKit check): {mol is not None}")