import numpy as np
import brian2 as b2
from rdkit import Chem

# PFOA analogue core representation
pfoa_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
mol = Chem.MolFromSmiles(pfoa_smiles)

def system_dynamics(p_in, efficiency=0.92):
    """
    Energy conservation: E_out <= E_in * efficiency.
    Efficiency is strictly kept below 0.95.
    """
    if efficiency >= 0.95:
        efficiency = 0.94
    
    # E_out calculation with entropy dissipation
    entropy_loss = p_in * (1 - efficiency)
    p_out = (p_in * efficiency) - (entropy_loss * 0.05)
    return p_out

def run_neural_simulation():
    # Reset Brian2 preferences to avoid namespace collisions
    b2.prefs.codegen.target = 'numpy'
    tau = 10 * b2.ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = b2.NeuronGroup(6, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    mon = b2.SpikeMonitor(G)
    b2.run(100 * b2.ms)
    return mon.count

def generate_sweep():
    inputs = np.linspace(10, 60, 6)
    eff_val = 0.92
    
    # Header for the required 6 rows of output
    print(f"{'Input(W)':<10} | {'Eff':<6} | {'Output(W)':<10} | {'Spikes':<6}")
    print("-" * 42)
    
    spikes = run_neural_simulation()
    
    for i, p_in in enumerate(inputs):
        p_out = system_dynamics(p_in, eff_val)
        # Print 6 rows of data
        print(f"{p_in:<10.2f} | {eff_val:<6.2f} | {p_out:<10.2f} | {spikes[i]:<6}")

if __name__ == "__main__":
    # Ensure molecular integrity
    if mol is not None:
        generate_sweep()
    
    # Final validation of energy conservation
    # E_out must be <= E_in
    test_in = 100.0
    assert system_dynamics(test_in) <= test_in, "Energy conservation violation detected"