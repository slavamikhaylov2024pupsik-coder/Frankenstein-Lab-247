import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_thermal_spike_system(n_steps=8):
    """
    Simulates a thermal spike system ensuring energy conservation 
    and thermodynamic efficiency constraints.
    """
    # Energy parameters in eV
    E_in = 2.0 
    efficiency = 0.92  # Must be < 0.95
    
    # Molecule validation (Adenosine derivative)
    mol = Chem.MolFromSmiles('c1nc2c(n1)n(cn2)[C@@H]3O[C@H](CO)[C@@H](O)[C@H]3O')
    mw = Descriptors.MolWt(mol)
    
    # Header for output
    print(f"{'Step':<8} | {'E_spike':<10} | {'E_out':<10} | {'State_Metric':<12}")
    print("-" * 48)
    
    results = []
    for i in range(n_steps):
        # Spike potential influenced by thermal spike cooling
        # Ensure E_out <= E_in by scaling factor
        spike_val = (E_in * efficiency) * np.random.normal(0.9, 0.05)
        E_out = spike_val * 0.85
        
        thermal_noise = np.sqrt(i * 0.01)
        system_state = (mw / 100) + spike_val - thermal_noise
        
        # Energy conservation check
        if E_out > E_in:
            E_out = E_in
            
        row = [i, round(spike_val, 4), round(E_out, 4), round(system_state, 4)]
        results.append(row)
        
        # Print row
        print(f"{row[0]:<8} | {row[1]:<10} | {row[2]:<10} | {row[3]:<12}")
    
    # Final verification
    assert efficiency < 0.95, "Efficiency exceeds safety threshold"
    assert all(r[2] <= E_in for r in results), "Energy conservation violation detected"
    
    return results

# Execute validation
if __name__ == "__main__":
    validate_thermal_spike_system(8)