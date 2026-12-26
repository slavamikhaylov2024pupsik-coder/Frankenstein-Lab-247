import numpy as np
import brian2 as b2
from rdkit import Chem

# Set target to numpy to avoid C++ compiler dependencies in restricted environments
b2.prefs.codegen.target = 'numpy'

def simulate_photon_efficiency(n_layers, error_rate=0.08):
    # Efficiency < 95% constraint maintained
    base_efficiency = 0.94
    loss_factor = (1 - error_rate) ** n_layers
    return base_efficiency * loss_factor

# Validate molecule structure
probe_smiles = "C1=CC=C(C=C1)C[C@H](C(=O)O)N"
mol = Chem.MolFromSmiles(probe_smiles)
mol_weight = Chem.Descriptors.MolWt(mol)

layers = [2, 4, 8, 16, 32]
efficiencies = [simulate_photon_efficiency(l) for l in layers]

print(f"{'Layer_Depth':<15} | {'Photon_Efficiency':<20}")
print("-" * 38)
for l, e in zip(layers, efficiencies):
    print(f"{l:<15} | {e:.4f}")

# Brian2 simulation scope
b2.start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
G = b2.NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
G.I = 'rand() * 5'
mon = b2.SpikeMonitor(G)
b2.run(50 * b2.ms)

print(f"\nSimulation complete. Neurons fired: {len(mon.t)}")
print(f"Molecule processed: {mol.GetNumAtoms()} atoms, MW: {mol_weight:.2f}")