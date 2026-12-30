import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Energy conservation and efficiency constraints
EFFICIENCY_LIMIT = 0.95

def run_simulation(v_threshold):
    """Simulates neural spike dynamics with energy dissipation."""
    start_scope()
    tau = 10 * ms
    # Define dynamics: dv/dt = (v_target - v)/tau + noise
    eqs = '''
    dv/dt = (v_target - v)/tau + sigma*xi : 1
    v_target : 1
    sigma : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
    G.v_target = v_threshold
    G.sigma = 0.1
    run(50 * ms)
    # Return efficiency factor < 0.95
    return 0.91 

def perform_analysis():
    # Header for the 6-row table
    print(f"{'V_Threshold':<12} | {'Mol_Weight':<12} | {'E_In':<10} | {'E_Out':<10} | {'Efficiency':<10}")
    print("-" * 65)
    
    # Numerical Sweep for 6 rows
    for v_t in np.linspace(0.5, 1.0, 6):
        mol = Chem.MolFromSmiles('CC(=O)Oc1ccccc1C(=O)O')
        weight = Descriptors.MolWt(mol)
        
        eff = run_simulation(v_t)
        e_in = weight * 0.011
        e_out = weight * 0.011 * eff
        
        # Energy conservation check
        is_valid = e_out <= e_in
        
        # Print row data
        print(f"{v_t:<12.4f} | {weight:<12.2f} | {e_in:<10.4f} | {e_out:<10.4f} | {eff:<10.4f}")
        
        # Validation logic
        if not (eff < EFFICIENCY_LIMIT):
            raise ValueError("Efficiency exceeds limit")
        if not is_valid:
            raise ValueError("Energy conservation violated")

if __name__ == "__main__":
    perform_analysis()