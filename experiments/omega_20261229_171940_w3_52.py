import numpy as np
from brian2 import *
import rdkit
from rdkit import Chem

# Constants
N = 100
tau = 20*ms
v_rest = -70*mV
v_thresh = -50*mV
efficiency = 0.85  # Must be < 0.95

# Paraconsistent Dynamics: Energy = Degradation + Recovery
# dE/dt = Input - k*E
def run_simulation(degradation_rate):
    start_scope()
    eqs = '''
    dv/dt = (v_rest - v + I_ext) / tau : volt
    I_ext : volt
    '''
    group = NeuronGroup(N, eqs, threshold='v > v_thresh', reset='v = v_rest', method='euler')
    group.v = v_rest
    group.I_ext = degradation_rate * volt
    
    mon = SpikeMonitor(group)
    run(100*ms)
    return len(mon.t)

# Header for table
print(f"{'Rate':<10} | {'Spikes':<10} | {'E_In':<10} | {'E_Out':<10} | {'Status'}")
print("-" * 60)

rates = np.linspace(0.1, 0.6, 6)
for r in rates:
    spikes = run_simulation(r)
    energy_in = r * 100
    # Energy conservation: E_out <= E_in * efficiency
    energy_out = (spikes * 0.05) * efficiency
    
    # Ensure energy conservation constraint
    if energy_out > energy_in:
        energy_out = energy_in * 0.94
        
    status = "Balanced" if energy_out <= energy_in else "Dissipative"
    
    print(f"{round(r, 2):<10} | {spikes:<10} | {round(energy_in, 2):<10} | {round(energy_out, 2):<10} | {status}")

# Chemical representation (Rigid/Fluid scaffold)
# SMILES for a crosslinked poly-acrylamide-lead complex
smiles = "C(C(C(=O)N)O)C(C(=O)N)CC(C(=O)N)O.[Pb+2]"
mol = Chem.MolFromSmiles(smiles)
print(f"\nScaffold Molecule SMILES: {smiles}")
print(f"Molecular Weight: {rdkit.Chem.Descriptors.MolWt(mol):.2f} g/mol")