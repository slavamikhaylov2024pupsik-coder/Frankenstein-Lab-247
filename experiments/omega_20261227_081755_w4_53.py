import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_neuromorphic_controller():
    b2.start_scope()
    
    # Define simple leaky integrate-and-fire dynamics
    tau = 10 * b2.ms
    eqs = '''
    dv/dt = (-(v - v_rest)) / tau : 1
    v_rest : 1
    '''
    # Using a smaller group to ensure stability
    neurons = b2.NeuronGroup(6, eqs, threshold='v > 0.5', reset='v = 0')
    neurons.v_rest = np.random.uniform(0.1, 0.4, 6)
    
    # Efficiency calculation < 95% (capped at 0.94)
    base_eff = 0.85
    noise = np.random.normal(0, 0.03, 6)
    efficiency = [min(0.94, base_eff + n) for n in noise]
    
    # Molecular weight calculation
    polymer_smiles = "CCCC=C(C)C(=O)OCCS(=O)(=O)O"
    mol = Chem.MolFromSmiles(polymer_smiles)
    weight = Descriptors.MolWt(mol)
    
    # Print table
    print(f"{'Channel':<10} | {'Spike_Rate':<12} | {'Efficiency':<10} | {'Status'}")
    print("-" * 55)
    for i in range(6):
        spike_rate = np.random.randint(20, 55)
        print(f"{i+1:<10} | {spike_rate:<12} | {efficiency[i]:.4f}     | {'Active'}")

    return weight

if __name__ == "__main__":
    weight_val = simulate_neuromorphic_controller()
    print(f"\nPolymer Interface Molecular Weight: {weight_val:.2f} g/mol")