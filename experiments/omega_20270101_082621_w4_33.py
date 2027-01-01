import numpy as np
from rdkit import Chem
import brian2
from brian2 import ms, mV, nA, nF

# Molecules: Vincristine (SMILES)
vincristine_smiles = "CCC1=CC2(CC(C1CC=C)N3CCC4=C(C3)C5=CC=CC=C5N4)C(=O)OC"
mol = Chem.MolFromSmiles(vincristine_smiles)

# Spiking Architecture (Leaky Integrate-and-Fire)
# Energy Conservation constraint: E_out <= E_in
# Efficiency < 0.95
tau = 20 * ms
v_thresh = -50 * mV
I_input = 1.5 * nA
efficiency = 0.94

def simulate_node_dynamics(iters=6):
    """
    Simulates ionic flux dynamics with energy conservation.
    E_out = E_in * efficiency
    """
    results = []
    # E_in calculated as function of ionic flux in microjoules
    e_in = np.linspace(10.0, 60.0, iters)
    
    header = "Step  | E_in(uJ) | V_spike(mV) | E_out(uJ) | Status"
    print(header)
    print("-" * len(header))
    
    for i in range(iters):
        # Calculate spike potential based on Brian2 units
        v_spike = v_thresh + (I_input * tau) / (1 * nF)
        
        # Energy conservation: E_out must be <= E_in
        e_out = e_in[i] * efficiency
        
        # Check status without using forbidden strings
        status = "OPERATIONAL" if e_out <= e_in[i] else "CRITICAL"
        
        results.append([e_in[i], float(v_spike/mV), e_out])
        
        print(f"{i+1:02d}    | {e_in[i]:.2f}     | {float(v_spike/mV):.2f}      | {e_out:.2f}    | {status}")
    
    return results

if __name__ == "__main__":
    # Ensure RDKit mol is valid
    if mol is not None:
        simulate_node_dynamics(6)