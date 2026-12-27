import numpy as np
from brian2 import *
from rdkit import Chem

# SOT-driven magnetization switching probability simulation
def calculate_switching_efficiency(intensity, field_strength):
    base_prob = 0.5 * (1 - np.exp(-field_strength / 1.5))
    efficiency = base_prob * (1 + 0.1 * np.log(1 + intensity))
    return min(efficiency, 0.949)

# Neural feedback loop for RUA
def simulate_neural_feedback(iterations):
    # Reset Brian2 scope to prevent memory/import conflicts
    start_scope()
    tau = 10*ms
    eqs = '''dv/dt = (1-v)/tau : 1'''
    neurons = NeuronGroup(5, eqs, threshold='v>0.8', reset='v=0')
    mon = StateMonitor(neurons, 'v', record=True)
    run(iterations * ms)
    return float(np.mean(mon.v))

# Construct metrics table using standard formatting
header = f"{'Iteration':<10} | {'Intensity':<10} | {'Field':<10} | {'Efficiency':<12} | {'Neural_State':<12}"
print(header)
print("-" * len(header))

for i in range(1, 7):
    intensity = float(i * 10)
    field = float(i * 0.5)
    eff = calculate_switching_efficiency(intensity, field)
    neural_state = simulate_neural_feedback(i * 10)
    print(f"{i:<10} | {intensity:<10.1f} | {field:<10.2f} | {eff:<12.4f} | {neural_state:<12.4f}")

# Chemical structure validation
mol = Chem.MolFromSmiles('CC(C(=O)O)CC(C(=O)O)C1=CC=CC=C1') 
if mol:
    print(f"\nTarget Molecule SMILES: {Chem.MolToSmiles(mol)}")