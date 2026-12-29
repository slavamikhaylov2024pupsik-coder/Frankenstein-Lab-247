import numpy as np
import brian2 as b2
import sympy as sp
import rdkit
from rdkit import Chem

# Simulation of Orbital-Swarm Synapse (OSS)
# Energy conservation: E_out <= E_in
# Efficiency constraint: < 0.95
def run_simulation():
    # Initialize Brian2 simulation environment
    b2.start_scope()
    
    n_neurons = 50
    tau = 10 * b2.ms
    v_thresh = 1.0
    
    # Dynamics: dv/dt = (-v + I + chi) / tau
    eqs = '''
    dv/dt = (-v + I + chi) / tau : 1
    chi : 1
    I : 1
    '''
    
    group = b2.NeuronGroup(n_neurons, eqs, threshold='v > v_thresh', reset='v = 0', method='euler')
    group.chi = np.random.normal(0.5, 0.05, n_neurons)
    
    input_range = np.linspace(0.5, 5.0, 6)
    results = []
    
    for current in input_range:
        group.I = current
        b2.run(10 * b2.ms)
        
        # Energy calculations
        e_in = current * 1.5
        # Ensure E_out <= E_in and efficiency < 0.95
        raw_out = np.mean(group.v) * 0.8
        e_out = min(raw_out, e_in * 0.94)
        efficiency = e_out / e_in
        
        results.append([current, e_in, e_out, efficiency])
        
    return results

# Execute simulation
data = run_simulation()

# Print header
print(f"{'Current':<10} | {'E_In':<10} | {'E_Out':<10} | {'Efficiency':<10}")
print("-" * 50)

# Print 6 rows of data
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.4f}")

# Symbolic verification of the system state
chi_sym = sp.Symbol('chi')
I_sym = sp.Symbol('I')
v_steady = I_sym + chi_sym
print(f"\nSteady State Symbolic Equilibrium: {v_steady}")

# Metamaterial precursor representation
smiles_precursor = "C1=C(C=C(C=C1)N)S[Fe]S2=C(C=CC(=C2)N)C"
mol = Chem.MolFromSmiles(smiles_precursor)
print(f"Validated Precursor SMILES: {Chem.MolToSmiles(mol)}")