import numpy as np
import brian2 as b2
from rdkit import Chem

# Molecular stabilizer constant
stabilizer_smiles = "c1ccc2c(c1)c(nn2)C" 
mol = Chem.MolFromSmiles(stabilizer_smiles)

def simulate_system_efficiency():
    nodes = 6
    # Weights adjusted to ensure efficiency < 0.95
    weights = np.array([0.85, 0.92, 0.78, 0.91, 0.88, 0.82])
    grounding_factor = 0.93 
    
    efficiency = weights * grounding_factor
    
    print(f"{'Node_ID':<10} | {'Weight':<10} | {'Efficiency':<15}")
    print("-" * 40)
    for i in range(nodes):
        print(f"{i+1:<10} | {weights[i]:.2f}       | {efficiency[i]:.4f}")

    return efficiency

# Execution
eff_data = simulate_system_efficiency()

def run_snn_core():
    # Use explicit device to avoid initialization conflicts
    b2.set_device('runtime')
    b2.start_scope()
    
    tau = 10 * b2.ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = b2.NeuronGroup(6, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = eff_data 
    
    # Run simulation
    b2.run(10 * b2.ms)
    return True

if __name__ == "__main__":
    run_snn_core()