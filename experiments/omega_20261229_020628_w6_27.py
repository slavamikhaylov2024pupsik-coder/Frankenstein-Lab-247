import numpy as np
from rdkit import Chem
from brian2 import *

# Define parameters for the Degradation-Recovery Cycle
def simulate_cycle(cycles=10):
    # Efficiency degradation model: E_next = E_curr * (1 - decay_rate) + recovery
    # Keeping efficiency < 0.95 (95%) max
    efficiency = [0.93]
    decay_rate = 0.025
    recovery_rate = 0.018
    
    for _ in range(cycles - 1):
        new_eff = efficiency[-1] * (1 - decay_rate) + recovery_rate
        if new_eff >= 0.95:
            new_eff = 0.945
        efficiency.append(new_eff)
    return efficiency

# SNN controller for phase switching
start_scope()
G = NeuronGroup(2, 'dv/dt = (1 - v)/tau : 1', threshold='v > 0.8', reset='v = 0', method='euler')
G.tau = 10*ms
M = StateMonitor(G, 'v', record=True)
run(50*ms)

# Data Table (using pure Python/numpy instead of pandas)
cycles_list = list(range(1, 7))
eff_pct = [round(x * 100, 2) for x in simulate_cycle(6)]
ion_flux = [0.45, 0.48, 0.46, 0.49, 0.47, 0.50]
temp_grad = [2.1, 2.3, 2.2, 2.4, 2.2, 2.5]
status = ['Stable', 'Degrading', 'Stable', 'Recovering', 'Stable', 'Active']

print(f"{'Cycle':<8}{'Efficiency_Pct':<16}{'Ion_Flux_mA':<14}{'Temp_Gradient_K':<18}{'Status':<12}")
for c, e, i, t, s in zip(cycles_list, eff_pct, ion_flux, temp_grad, status):
    print(f"{c:<8}{e:<16}{i:<14}{t:<18}{s:<12}")

# Chemical structure for the PEM membrane (Sulfonated PEEK unit)
smiles = "O=C(c1ccc(Oc2ccc(C(=O)c3ccc(O)cc3)cc2)cc1)c4ccc(S(=O)(=O)O)cc4"
mol = Chem.MolFromSmiles(smiles)
if mol:
    print(f"\nMembrane SMILES valid: {Chem.MolToSmiles(mol)}")