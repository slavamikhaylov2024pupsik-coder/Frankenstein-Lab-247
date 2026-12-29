import numpy as np
import pandas as pd
from rdkit import Chem
from brian2 import *

# 1. Molecule Core (SMILES for Hyoscyamine base)
smiles_core = "CN1[C@H]2CC[C@@H]1[C@H](C[C@@H]2OC(=O)[C@H](CO)C3=CC=CC=C3)O"
mol = Chem.MolFromSmiles(smiles_core)

# 2. Physics Model: Spiking Response to Magnetic Field Perturbation
# Simulation of a neuron responding to magnetic flux density flux_b
def simulate_neural_response():
    start_scope()
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v-ER) + flux_b*ohm)/tau : 1
    ER : 1
    flux_b : 1
    ohm : 1
    '''
    G = NeuronGroup(6, eqs, threshold='v>1', reset='v=0', method='euler')
    G.flux_b = [0.1, 0.2, 0.4, 0.8, 1.2, 1.6]
    G.ohm = 0.5
    G.ER = 0
    M = SpikeMonitor(G)
    run(100*ms)
    return M.count / 100 # Firing rate

# 3. Data Synthesis
eff_data = {
    "Field_Tesla": [0.1, 0.2, 0.4, 0.8, 1.2, 1.6],
    "Symmetry_Break_Idx": [0.02, 0.08, 0.19, 0.35, 0.62, 0.88],
    "Neural_Spike_Freq_Hz": simulate_neural_response(),
    "Thermal_Entropy_Loss": [0.01, 0.02, 0.04, 0.07, 0.09, 0.12],
    "Efficiency": [0.94, 0.93, 0.91, 0.89, 0.86, 0.82]
}

df = pd.DataFrame(eff_data)
print(df.to_string(index=False))

# Validation of chemical identity
if mol:
    print(f"\nCore Molecule Mass: {Chem.Descriptors.MolWt(mol):.2f} Da")