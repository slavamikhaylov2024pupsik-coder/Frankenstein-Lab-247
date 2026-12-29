import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles = "CC(=O)NC1C(C(=O)NC(C)C(=O)O)NC(=O)C(CC(=O)N)NC(=O)C"
mol = Chem.MolFromSmiles(smiles)
mol_weight = Descriptors.MolWt(mol)

E_in_base = 500.0
efficiency = 0.92

def run_simulation_cycle(idx):
    b2.start_scope()
    tau = 10 * b2.ms
    eqs = '''
    dv/dt = (-(v) + I) / tau : 1
    I : 1
    '''
    neurons = b2.NeuronGroup(5, eqs, threshold='v > 0.5', reset='v = 0')
    neurons.I = idx * 0.2
    mon = b2.SpikeMonitor(neurons)
    b2.run(20 * b2.ms)
    return len(mon.t)

print(f"{'Iter':<6} | {'E_In':<10} | {'E_Out':<10} | {'Spikes':<8}")
print("-" * 45)

results = []
for i in range(1, 7):
    e_in = E_in_base * i
    e_out = e_in * efficiency
    spikes = run_simulation_cycle(i)
    results.append((e_in, e_out))
    print(f"{i:<6} | {e_in:<10.1f} | {e_out:<10.1f} | {spikes:<8}")

for e_in, e_out in results:
    if e_out > e_in:
        raise ValueError("Energy conservation violated")

if efficiency >= 0.95:
    raise ValueError("Efficiency threshold exceeded")

print("-" * 45)
print(f"Simulation complete. Molecular weight: {mol_weight:.2f} Da.")