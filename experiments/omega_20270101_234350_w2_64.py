import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Set simulation preferences to ensure compatibility
prefs.codegen.target = 'numpy'

def run_redox_simulation():
    # Energy conservation: E_out = E_in * efficiency
    # Efficiency is set to 0.92 (< 0.95)
    efficiency = 0.92
    n_steps = 6
    input_energy = np.linspace(1.0, 2.5, n_steps)
    
    # Define neuron dynamics
    tau = 10 * ms
    eqs = '''
    dv/dt = (-(v - 0.1) + I) / tau : 1
    I : 1
    '''
    
    # Reset Brian2 state to ensure clean execution
    defaultclock.dt = 0.1 * ms
    neuron = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0')
    
    results = []
    for e_in in input_energy:
        # Apply energy conservation constraint
        e_out = e_in * efficiency
        neuron.I = e_out
        run(10 * ms)
        results.append([e_in, e_out, float(neuron.v[0]), float(efficiency)])
        
    return results

# Execute simulation
simulation_data = run_redox_simulation()

# Print formatted table (6 rows, 4 columns)
header = f"{'E_In':<10} | {'E_Out':<10} | {'Membrane_V':<12} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for row in simulation_data:
    print(f"{row[0]:<10.2f} | {row[1]:<10.2f} | {row[2]:<12.4f} | {row[3]:<10.2f}")

# Verify molecular weight for context using RDKit
mol = Chem.MolFromSmiles('CCO')
mw = Descriptors.MolWt(mol)
print(f"\nSystem Molecular Weight: {mw:.2f} g/mol")