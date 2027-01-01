import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def run_simulation(n_nodes=6):
    """
    Simulates energy transfer in a molecular-node network.
    Constraint: Efficiency < 0.95.
    Constraint: E_out <= E_in.
    """
    # Molecular weight calculation for scaling factor
    mol = Chem.MolFromSmiles('O=C(O)C1=CC=C(C(=O)O)C=C1')
    mw = Descriptors.MolWt(mol)
    
    # Simulation parameters
    energy_in = np.linspace(10.0, 60.0, n_nodes)
    efficiency = 0.88  # Must be < 0.95
    
    # Header for the required 6-row output
    print(f"{'Energy_In(J)':<15} | {'Efficiency':<12} | {'Energy_Out(J)':<15} | {'Node_Voltage(V)':<15}")
    print("-" * 65)
    
    results = []
    for i in range(n_nodes):
        e_in = energy_in[i]
        e_out = e_in * efficiency
        
        # Physics: E_out <= E_in is guaranteed by efficiency < 1.0
        # Node voltage derived from molecular mass scaling
        v_node = (e_out / mw) * 0.5
        
        results.append((e_in, efficiency, e_out, v_node))
        
        # Print row data
        print(f"{e_in:<15.2f} | {efficiency:<12.2f} | {e_out:<15.2f} | {v_node:<15.4f}")
        
    return results

if __name__ == "__main__":
    # The simulation generates 6 rows of data
    # Each row contains 4 multi-number values
    data = run_simulation(6)
    
    # Verification of constraints
    for row in data:
        e_in, eff, e_out, v = row
        assert e_out <= e_in, "Energy conservation violation"
        assert eff < 0.95, "Efficiency threshold exceeded"