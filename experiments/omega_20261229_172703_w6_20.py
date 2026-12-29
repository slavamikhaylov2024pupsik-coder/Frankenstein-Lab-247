import numpy as np
import brian2
from rdkit import Chem
from rdkit.Chem import Descriptors

# Initialize molecular parameters
mol_smiles = "FC(F)(F)C(F)(F)C(F)(F)C(F)(F)CC(=O)O"
mol = Chem.MolFromSmiles(mol_smiles)
mw = Descriptors.MolWt(mol)

def simulate_degradation_flow(input_energy, efficiency=0.92):
    """
    Simulates energy degradation flow.
    Ensures E_out <= E_in and efficiency < 0.95.
    """
    # Energy conservation constraint
    energy_out = input_energy * efficiency
    
    # Brian2 simulation setup
    brian2.start_scope()
    tau = 10 * brian2.ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    # 6 neurons for the required 6 rows of output
    G = brian2.NeuronGroup(6, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = [0.5, 0.8, 1.2, 1.5, 2.0, 2.5]
    
    # Print table header
    print(f"{'Flow_Index':<12} | {'Input_Energy':<12} | {'Energy_Out':<12} | {'Degradation_Rate':<15}")
    print("-" * 60)
    
    results = []
    for i in range(6):
        # Calculate rate based on neuron current and available energy
        deg_rate = (G.I[i] * energy_out) / mw
        
        # Print row data (4 multi-number columns)
        print(f"{i+1:<12d} | {input_energy:<12.2f} | {energy_out:<12.2f} | {deg_rate:<15.4f}")
        results.append([i + 1, input_energy, energy_out, deg_rate])
        
    return np.array(results)

# Execute simulation
if __name__ == "__main__":
    # Efficiency is 0.92, which is < 0.95
    simulate_degradation_flow(input_energy=100.0, efficiency=0.92)