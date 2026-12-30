import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.constants import k

# 1. Molecular Modeling (SMILES: Salicylic Acid variant)
mol = Chem.MolFromSmiles('Oc1ccccc1C(=O)O')
mw = Descriptors.MolWt(mol)

# 2. Spiking Node Architecture (Integrate-and-Fire)
def run_simulation(coupling_strength):
    b2.start_scope()
    tau = 10 * b2.ms
    eqs = '''
    dv/dt = (I - v) / tau : 1
    I : 1
    '''
    G = b2.NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
    G.I = coupling_strength
    M = b2.SpikeMonitor(G)
    b2.run(50 * b2.ms)
    return len(M.t)

# 3. Energy Conservation Check (E_out <= E_in)
def validate_system(input_energy, coupling):
    efficiency = 0.85 # Theoretical max 95%
    spikes = run_simulation(coupling)
    output_energy = spikes * 0.01 * input_energy 
    return output_energy <= (input_energy * efficiency)

# Numerical Sweep Table
print("Coupling | Spikes | Energy_Out | Valid")
print("-" * 40)
for c in np.linspace(1.0, 5.0, 6):
    spk = run_simulation(c)
    e_out = spk * 0.01 * 100
    valid = "True" if e_out <= (100 * 0.95) else "False"
    print(f"{c:.1f}      | {spk:<6} | {e_out:<10.2f} | {valid}")