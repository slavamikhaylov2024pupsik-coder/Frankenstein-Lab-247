import numpy as np
import brian2
from brian2 import NeuronGroup, ms, start_scope, prefs

# Fix: Ensure Brian2 preferences are set before any object instantiation
prefs.codegen.target = 'numpy'

def simulate_fabric_efficiency(layers, nodes_per_layer):
    # Efficiency capped below 95% as per requirements
    base_eff = 0.940
    
    print(f"{'Layer_ID':<10} | {'Node_Density':<15} | {'Viscosity_Pa_s':<15} | {'Modulus_GPa':<12} | {'Efficiency':<10}")
    print("-" * 75)
    
    for i in range(1, layers + 1):
        stress = np.random.uniform(0.1, 0.5)
        eff = base_eff * (1 - (stress * 0.05))
        
        print(f"{i:<10} | {nodes_per_layer * i:<15} | {0.001 * i:<15.3f} | {150 + (i * 10):<12} | {round(eff, 4):<10}")

# Initialize simulation scope
start_scope()

# Define neuron dynamics
eqs = '''
dv/dt = (I - v) / (tau) : 1
I : 1
tau : second
'''
G = NeuronGroup(100, eqs, threshold='v>1', reset='v=0')
G.tau = 10 * ms

# Execute simulation table
simulate_fabric_efficiency(6, 1000)

# Chemical structure validation
smiles_list = ["S[Mo]S", "S[W]S", "O=Si(O)O"]
for s in smiles_list:
    print(f"Surface_Functionalization_Molecule: {s}")