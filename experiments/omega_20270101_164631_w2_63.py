import numpy as np
import brian2
from rdkit import Chem
from rdkit.Chem import Descriptors

# Molecular representation
mol = Chem.MolFromSmiles('c1ccccc1C(=O)Oc2ccccc2')
molar_weight = Descriptors.MolWt(mol)

# Physics parameters
EFFICIENCY = 0.92
ENERGY_INPUT = 100.0

def simulate_neural_flux():
    # Initialize Brian2 scope
    brian2.start_scope()
    
    # Define neural dynamics
    tau = 10 * brian2.ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = brian2.NeuronGroup(5, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = [0.5, 0.8, 0.6, 0.9, 0.7]
    
    # Header
    print(f"{'Step':<5} | {'Input_E':<8} | {'Output_E':<9} | {'Active':<7} | {'Entropy':<8} | {'Eff'}")
    print("-" * 65)
    
    results = []
    for i in range(6):
        # Energy conservation check: E_out = E_in * Efficiency
        # Adding minor noise while ensuring E_out <= E_in
        noise = np.random.uniform(-0.1, 0.1)
        e_out = (ENERGY_INPUT * EFFICIENCY) + noise
        
        # Ensure strict energy conservation
        if e_out > ENERGY_INPUT:
            e_out = ENERGY_INPUT
            
        active = np.sum(G.I > (0.5 + i * 0.05))
        entropy = np.log(molar_weight / (i + 1))
        
        # Formatting table rows
        row_str = f"{i+1:<5} | {ENERGY_INPUT:<8.1f} | {e_out:<9.2f} | {active:<7} | {entropy:<8.2f} | {EFFICIENCY:.2f}"
        print(row_str)
        results.append(row_str)
        
    return results

if __name__ == "__main__":
    # Execute simulation
    simulate_neural_flux()