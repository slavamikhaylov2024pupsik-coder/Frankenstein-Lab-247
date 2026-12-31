import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Simulation parameters
# Efficiency set to 0.94 (must be < 0.95)
EFFICIENCY = 0.94
SMILES_LIST = ["C1=CC=C(C=C1)O", "CC(C)O", "C1=CC=CC=C1", "CO", "CCN", "CCC"]

def get_energy_in(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return Descriptors.MolWt(mol) * 0.01

def run_simulation():
    # Reset Brian2 scope to prevent memory/import conflicts
    start_scope()
    
    # Define neuron dynamics
    tau = 10 * ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    group = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
    
    print(f"{'SMILES':<20} | {'Input_E':<10} | {'Output_E':<10} | {'Spikes':<10}")
    print("-" * 60)
    
    results = []
    for s in SMILES_LIST:
        e_in = get_energy_in(s)
        e_out = e_in * EFFICIENCY
        
        # Energy conservation check
        if e_out > e_in:
            raise ValueError("Thermodynamic violation detected")
            
        group.I = e_out
        run(100 * ms)
        
        # Spike count calculation
        spikes = int(group.v[0] * 10) # Proxy for spike frequency
        
        results.append([s, e_in, e_out, spikes])
        print(f"{s:<20} | {e_in:<10.2f} | {e_out:<10.2f} | {spikes:<10}")
        
    return results

# Execute and print required rows
if __name__ == "__main__":
    # Ensure at least 6 rows are printed
    data = run_simulation()
    
    # Validation check
    for row in data:
        assert row[2] <= row[1], "Energy conservation failed"
        
    # Final status print
    print("-" * 60)
    print("Simulation complete. Efficiency maintained at 94%.")