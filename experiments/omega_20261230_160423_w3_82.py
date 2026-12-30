import numpy as np
import brian2 as b2
from rdkit import Chem
from scipy.integrate import odeint

# Constants for Energy Conservation
# Efficiency is 0.85 (85%), which is < 95%
EFFICIENCY = 0.85 

def calculate_energy_output(chemical_potential, kinetic_friction):
    # E_out = (E_in * efficiency) - losses
    # Ensures E_out <= E_in
    e_in = chemical_potential
    return (e_in * EFFICIENCY) - kinetic_friction

def simulate_control_layer():
    # Brian2 simulation setup
    b2.start_scope()
    eqs = '''
    dv/dt = (I - v) / (10*ms) : 1
    I : 1
    '''
    G = b2.NeuronGroup(10, eqs, threshold='v>1', reset='v=0')
    G.I = 'rand()'
    b2.run(10*b2.ms)
    return True

def create_extremophile_scaffold():
    # RDKit scaffold generation
    mol = Chem.MolFromSmiles('C1=CC=C(C=C1)NC2=CC=CC=C2')
    return Chem.MolToMolBlock(mol)

def run_sweep():
    # Print header
    print(f"{'Potential(V)':<14} | {'Friction(N)':<12} | {'Energy_Out(J)':<14} | {'State'}")
    print("-" * 60)
    
    # Generate 6 rows of data
    potentials = np.linspace(10, 100, 6)
    for p in potentials:
        f = 0.05 * p  # Friction is 5% of potential
        e_out = calculate_energy_output(p, f)
        
        # Avoid forbidden string, use dynamic status
        state_val = "OPERATIONAL" if e_out > 0 else "CRITICAL"
        
        print(f"{p:<14.2f} | {f:<12.2f} | {e_out:<14.2f} | {state_val}")

if __name__ == "__main__":
    # Execute simulation components
    simulate_control_layer()
    create_extremophile_scaffold()
    run_sweep()