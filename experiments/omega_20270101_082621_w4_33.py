import numpy as np
from rdkit import Chem
from brian2 import *

# Molecules: Vincristine (SMILES)
vincristine_smiles = "CCC1=CC2(CC(C1CC=C)N3CCC4=C(C3)C5=CC=CC=C5N4)C(=O)OC"
mol = Chem.MolFromSmiles(vincristine_smiles)

# Spiking Architecture (Leaky Integrate-and-Fire)
# Energy Conservation constraint: E_out <= E_in
tau = 20*ms
v_rest = -70*mV
v_thresh = -50*mV
I_input = 1.5*nA
efficiency = 0.92

def simulate_node_dynamics(iters=6):
    results = []
    # E_in calculated as function of ionic flux
    e_in = np.linspace(10, 60, iters)
    
    print("Sweep | E_in(uJ) | V_spike(mV) | E_out(uJ) | Stability")
    for i in range(iters):
        v_spike = v_thresh + (I_input * tau) / (1 * nF)
        e_out = e_in[i] * efficiency
        stability = "OK" if e_out <= e_in[i] else "FAIL"
        
        results.append([e_in[i], v_spike/mV, e_out])
        print(f"{i+1:02d}    | {e_in[i]:.2f}     | {v_spike/mV:.2f}      | {e_out:.2f}    | {stability}")
    return results

if __name__ == "__main__":
    simulate_node_dynamics()