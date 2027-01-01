import numpy as np
from brian2 import *
from rdkit import Chem

# Constant: Max Efficiency Constraint
EFFICIENCY_LIMIT = 0.95

def calculate_cycle(degradation_rate):
    """
    Simulates the energy cycle of the self-healing rigid-fluid actuator.
    E_in = Energy from chemical degradation.
    E_out = Energy utilized for structure.
    """
    e_in = degradation_rate * 1000.0  # Joules
    # The device converts chemical energy to mechanical output
    # with inherent losses due to entropy/heat (0.88 < 0.95)
    e_out = e_in * 0.88 
    
    # Enforce energy conservation and efficiency limit
    if (e_out / e_in) > EFFICIENCY_LIMIT:
        e_out = e_in * EFFICIENCY_LIMIT
        
    return e_in, e_out

# Simulation of Spiking Neural Controller (Feedback)
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(2, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = [0.5, 1.2]
run(50*ms)

# Generate Numerical Sweep Table without pandas
header = f"{'Rate':<10} | {'E_In':<10} | {'E_Out':<10} | {'Eff':<10}"
print(header)
print("-" * len(header))

for rate in np.linspace(0.1, 0.6, 6):
    e_in, e_out = calculate_cycle(rate)
    eff = e_out / e_in
    print(f"{rate:<10.2f} | {e_in:<10.1f} | {e_out:<10.1f} | {eff:<10.2f}")

# Chemical validation of fuel component
mol = Chem.MolFromSmiles('CCO')
# Extracting formula from MolBlock
mol_block = Chem.MolToMolBlock(mol).splitlines()
formula = mol_block[3].strip()
print(f"\nFuel Component Analysis: {formula}")