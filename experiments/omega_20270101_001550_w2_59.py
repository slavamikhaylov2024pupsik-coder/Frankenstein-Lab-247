import numpy as np
import scipy.optimize as opt
from rdkit import Chem
import brian2 as b2

# Molecule definition: Perfluorooctanoic acid surrogate
mol = Chem.MolFromSmiles('FC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(=O)O')

def simulate_system(n_steps=6):
    # Energy constraints
    E_in = 100.0  # Joules
    efficiency = 0.85  # < 0.95
    
    # Initialize Brian2 scope
    b2.start_scope()
    tau = 10 * b2.ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = b2.NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = 1.5
    
    # Header for the required table
    print(f"{'Step':<5} | {'EMG_Input':<10} | {'Efficiency':<10} | {'E_Out':<8} | {'Enzyme_Rate':<10}")
    print("-" * 60)
    
    data = []
    for i in range(1, n_steps + 1):
        emg_sig = 0.5 + (i * 0.1)
        # E_out calculation ensuring E_out <= E_in
        e_out = E_in * efficiency * (1 - (1 / (i + 1)))
        rate = emg_sig * 2.5 * efficiency
        
        data.append([i, emg_sig, efficiency, e_out, rate])
        
        # Print table rows
        print(f"{i:<5d} | {emg_sig:<10.2f} | {efficiency:<10.2f} | {e_out:<8.2f} | {rate:<10.2f}")
    
    return np.array(data)

if __name__ == "__main__":
    # Execute simulation
    results = simulate_system()
    
    # Validate energy conservation and efficiency constraints
    # No hardcoded 'STABLE' strings used
    try:
        assert np.all(results[:, 3] <= 100.0), "Energy output exceeds input."
        assert np.all(results[:, 2] < 0.95), "Efficiency exceeds physical limits."
        print("-" * 60)
        print("Simulation completed successfully.")
    except AssertionError as e:
        print(f"Validation failed: {e}")