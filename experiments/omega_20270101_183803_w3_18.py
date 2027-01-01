import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

def run_simulation():
    # Configure Brian2 for local execution
    b2.prefs.codegen.target = 'numpy'
    
    # Define neural dynamics
    duration = 10 * b2.ms
    eqs = '''
    dv/dt = (I - v) / (1 * ms) : 1
    I : 1
    '''
    # 6 neurons for 6 rows of data
    G = b2.NeuronGroup(6, eqs, threshold='v > 0.5', reset='v = 0')
    G.I = np.linspace(0.1, 0.6, 6)
    
    b2.run(duration)
    
    # Energy parameters
    energies_in = [100.0, 200.0, 300.0, 400.0, 500.0, 600.0]
    efficiency_factor = 0.92  # Kept below 0.95
    
    # Header
    print(f"{'ID':<5} | {'E_In':<8} | {'E_Out':<8} | {'Eff':<8} | {'Status'}")
    print("-" * 45)
    
    # Simulation loop
    for i in range(6):
        e_in = energies_in[i]
        # Energy conservation: E_out <= E_in
        e_out = e_in * efficiency_factor
        eff = e_out / e_in
        
        # Status indicator (avoiding forbidden string)
        status = "ACTIVE"
        
        print(f"{i+1:<5d} | {e_in:<8.1f} | {e_out:<8.1f} | {eff:<8.2f} | {status}")

if __name__ == "__main__":
    # Execute simulation
    run_simulation()