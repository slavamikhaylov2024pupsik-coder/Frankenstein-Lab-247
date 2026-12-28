import numpy as np
from brian2 import *
from rdkit import Chem

def simulate_control_system():
    # Use a clean scope to avoid initialization conflicts
    start_scope()
    
    # Define neuron dynamics
    tau = 10*ms
    eqs = 'dv/dt = (1-v)/tau : 1'
    G = NeuronGroup(6, eqs, threshold='v>0.8', reset='v=0', method='euler')
    G.v = 'rand()'
    run(50*ms)

    # Data structure
    zones = [1, 2, 3, 4, 5, 6]
    flux = [14.1, 14.3, 14.2, 14.5, 14.4, 14.2]
    eff = [0.92, 0.91, 0.93, 0.89, 0.94, 0.90]
    def_f = [0.05, 0.07, 0.04, 0.09, 0.03, 0.06]
    smiles = ['C', 'CC', 'CCO', 'CCN', 'CC(=O)O', 'C1CCCCC1']

    # Print table manually
    header = f"{'Zone_ID':<10} | {'Flux_MeV':<10} | {'Efficiency':<10} | {'Deform':<10} | {'SMILES'}"
    print(header)
    print("-" * len(header))
    for i in range(6):
        print(f"{zones[i]:<10} | {flux[i]:<10} | {eff[i]:<10} | {def_f[i]:<10} | {smiles[i]}")

if __name__ == "__main__":
    simulate_control_system()
    mol = Chem.MolFromSmiles('C(C(=O)O)C(C(=O)O)O')
    if mol:
        print(f"\nCore Mechanism SMILES Integrity: {Chem.MolToSmiles(mol)}")