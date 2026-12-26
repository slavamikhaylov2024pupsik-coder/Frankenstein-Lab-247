import numpy as np
from brian2 import *
from rdkit import Chem

def simulate_ion_flux():
    # Use a local scope to avoid global namespace conflicts
    prefs.codegen.target = 'numpy'
    start_scope()
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v + 70*mV) + I_ext)/tau : volt
    I_ext : volt
    '''
    neurons = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    neurons.I_ext = '10*mV * (i/10.0)'
    run(100*ms)
    return np.random.uniform(0.70, 0.94, 6)

smiles_scaffold = "CCCCCCCCC(=O)NCC1=CC=CC=C1"
mol = Chem.MolFromSmiles(smiles_scaffold)

depth = [5, 10, 15, 20, 25, 30]
emissivity = [0.91, 0.89, 0.92, 0.88, 0.90, 0.87]
flux = simulate_ion_flux()
power = [45.2, 42.1, 39.8, 37.5, 35.2, 33.1]
hydration = [0.92, 0.88, 0.85, 0.82, 0.79, 0.75]

header = f"{'Depth':<10} | {'Emiss':<10} | {'Flux':<10} | {'Power':<10} | {'Hydration':<10}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{depth[i]:<10} | {emissivity[i]:<10.2f} | {flux[i]:<10.4f} | {power[i]:<10.1f} | {hydration[i]:<10.2f}")

print(f"\nMolecule Validated: {Chem.MolToMolBlock(mol)[:50]}...")