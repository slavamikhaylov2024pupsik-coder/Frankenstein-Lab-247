import numpy as np
from rdkit import Chem
from brian2 import *

# Use a local scope to avoid global namespace conflicts with brian2
def run_simulation():
    start_scope()
    # Define catalyst properties via RDKit
    smiles_catalyst = "C1=CC=C(C=C1)P(C2=CC=CC=C2)(C3=CC=CC=C3)[Pd]Cl"
    mol = Chem.MolFromSmiles(smiles_catalyst)
    
    # Simulation parameters
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    # 6 neurons representing catalyst sites
    neurons = NeuronGroup(6, eqs, threshold='v>1', reset='v=0', method='euler')
    
    # Efficiency constraints < 0.95
    neurons.I = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 0.94])
    
    run(10*ms)
    return np.array(neurons.I)

efficiency_data = run_simulation()
node_ids = [1, 2, 3, 4, 5, 6]
flux_potentials = [0.15, 0.32, 0.48, 0.61, 0.78, 0.89]
topology_factors = [1.1, 1.2, 1.3, 1.4, 1.5, 1.6]
thermal_noise = [0.02, 0.03, 0.04, 0.04, 0.05, 0.06]

header = f"{'Node_ID':<10} | {'Flux':<10} | {'Eff':<10} | {'Topo':<10} | {'Noise':<10}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{node_ids[i]:<10} | {flux_potentials[i]:<10.2f} | {efficiency_data[i]:<10.2f} | {topology_factors[i]:<10.1f} | {thermal_noise[i]:<10.2f}")