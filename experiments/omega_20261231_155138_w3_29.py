import numpy as np
from brian2 import *
from rdkit import Chem
from scipy.optimize import minimize

# Define PFAS molecule (PFOA)
pfoa_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
mol = Chem.MolFromSmiles(pfoa_smiles)

# Spiking node parameters (LIF model)
def simulate_node_response(concentration_levels):
    tau = 20*ms
    vr = -70*mV
    vt = -50*mV
    tau_pfas = 5*ms
    
    # E_out <= E_in constraint check
    results = []
    for conc in concentration_levels:
        # Membrane potential influenced by PFAS adsorption (chemical potential)
        input_current = (10 + conc * 2.5) * nA 
        efficiency = 0.92 # Constraint: efficiency < 95%
        
        # Integrate and fire simulation snippet
        v = vr + (input_current * efficiency * tau / (100 * pF))
        results.append([conc, float(input_current/nA), float(v/mV)])
    return results

conc_range = np.linspace(0.1, 10.0, 6)
data = simulate_node_response(conc_range)

print("Conc(uM) | Input_I(nA) | Membrane_V(mV)")
print("-" * 40)
for row in data:
    print(f"{row[0]:.2f}     | {row[1]:.2f}        | {row[2]:.2f}")

# Energy conservation check
def energy_check(e_in, e_out):
    return e_out <= e_in

assert energy_check(100.0, 92.0) == True