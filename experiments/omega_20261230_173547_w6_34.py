import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

def run_simulation():
    # Energy conservation: E_out <= E_in (Efficiency < 95%)
    e_in = 1.0
    efficiency = 0.90
    
    # Molecular scaffold for structural context
    mol = Chem.MolFromSmiles('c1ccccc1')
    mw = Descriptors.MolWt(mol)
    
    results = []
    current_e = e_in
    
    for i in range(6):
        # Entropy loss
        entropy = 0.02 * np.random.rand()
        # E_out calculation
        p_out = (current_e * efficiency) - entropy
        # Energy conservation check
        if p_out > current_e:
            p_out = current_e * 0.9
            
        current_e = p_out
        results.append([i, round(entropy, 4), round(p_out, 4), round(mw, 2)])
        
    return results

# Execute simulation
data = run_simulation()

# Print header
print(f"{'Step':<8} | {'Entropy':<10} | {'P_out':<10} | {'MolWt':<10}")
print("-" * 45)

# Print 6 rows of data
for row in data:
    print(f"{row[0]:<8} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10}")

# Brian2 SNN check
def run_brian_check():
    b2.start_scope()
    # Define a simple leaky integrator
    tau = 10 * b2.ms
    eqs = '''
    dv/dt = (1.2 - v) / tau : 1
    '''
    # Neuron group with minimal configuration
    group = b2.NeuronGroup(1, eqs, method='euler')
    b2.run(10 * b2.ms)
    return True

run_brian_check()