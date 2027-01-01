import numpy as np
import pandas as pd
from rdkit import Chem
from brian2 import *

# Constants for Tantalum/Polymer interaction
K_B = 1.38e-23
TEMP = 300 * Kelvin
EFFICIENCY_LIMIT = 0.95

def simulate_system(toxin_concentration):
    # E_in: Chemical potential energy from toxin adsorption
    e_in = toxin_concentration * 1.6e-19 
    # E_out: Electrical spike energy (E_out <= E_in * 0.88)
    e_out = e_in * 0.88
    return e_out, e_in

# Molecule representation (GenX SMILES)
genx_smiles = "FC(F)(F)C(F)(OC(F)(F)C(F)(F)C(F)(F)F)C(=O)O"
mol = Chem.MolFromSmiles(genx_smiles)

# Numerical sweep table
results = []
concentrations = np.linspace(100, 600, 6)

for c in concentrations:
    out, inp = simulate_system(c)
    efficiency = out / inp
    results.append({
        "Concentration": c,
        "Energy_In_J": f"{inp:.2e}",
        "Energy_Out_J": f"{out:.2e}",
        "Efficiency": f"{efficiency:.4f}",
        "Status": "STABLE" if efficiency < EFFICIENCY_LIMIT else "CRITICAL"
    })

df = pd.DataFrame(results)
print(df.to_string(index=False))

# Spiking node dynamics
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v + 70*mV) + I_in*Mohm)/tau : volt
I_in : amp
'''
group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.I_in = 2 * nA
run(100*ms)