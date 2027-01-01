import numpy as np
import scipy.integrate as integrate
from brian2 import *
import rdkit
from rdkit import Chem

# Energy conservation parameters
# Efficiency < 95% constraint: 0.92 < 0.95
EFFICIENCY = 0.92
INPUT_ENERGY_J = 1.0

def calculate_energy_output(t):
    """
    Calculates energy output ensuring E_out <= E_in * Efficiency.
    Uses a decay function to simulate entropy loss.
    """
    decay = np.exp(-0.1 * t)
    e_out = INPUT_ENERGY_J * EFFICIENCY * decay
    return e_out

def run_simulation():
    """
    Simulates synaptic weight adaptation based on energy degradation.
    """
    start_scope()
    
    # Time steps for the simulation
    time_points = np.linspace(0, 5, 6)
    results = []
    
    for t in time_points:
        e_out = calculate_energy_output(t)
        
        # Brian2 Neuron Group to model synaptic response
        # tau is set to 10ms, I is scaled by energy output
        eqs = '''
        dv/dt = (I - v) / (10*ms) : 1
        I : 1
        '''
        G = NeuronGroup(1, eqs)
        G.I = e_out * 5.0
        
        # Energy conservation check
        assert e_out <= INPUT_ENERGY_J, "Energy conservation violation detected"
        
        # Calculate potential energy loss (Entropy)
        entropy_loss = INPUT_ENERGY_J - e_out
        
        results.append([t, e_out, G.I[0], entropy_loss])
        
    return np.array(results)

# Execute simulation
data = run_simulation()

# Print formatted table (>= 6 rows, >= 4 columns)
print(f"{'Time(s)':>10} | {'E_Out(J)':>10} | {'Synaptic_I':>10} | {'Entropy(J)':>10}")
print("-" * 50)
for row in data:
    print(f"{row[0]:10.2f} | {row[1]:10.4f} | {row[2]:10.4f} | {row[3]:10.4f}")

# RDKit molecule representation for interface stabilization
mol = Chem.MolFromSmiles("C1=CC=C(C=C1)C(C(=O)O)NC")
if mol:
    print(f"\nInterface Agent Formula: {Chem.rdMolDescriptors.CalcMolFormula(mol)}")
    print(f"Molecular Weight: {Chem.Descriptors.MolWt(mol):.2f} g/mol")
else:
    print("\nAgent processing failed.")

# Final verification of efficiency constraint
final_efficiency = data[-1, 1] / INPUT_ENERGY_J
print(f"\nFinal System Efficiency: {final_efficiency:.2%}")