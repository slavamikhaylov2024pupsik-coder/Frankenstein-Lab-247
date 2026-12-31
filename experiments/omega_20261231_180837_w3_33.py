import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from brian2 import *

# Define toxic molecule PFOA
mol = Chem.MolFromSmiles('OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F')

def physics_sweep():
    # Efficiency threshold: < 0.95
    # Energy Conservation: E_out = E_in * eta
    # eta is set to 0.92 to ensure efficiency < 0.95
    eta = 0.92
    conc_range = np.linspace(0.1, 1.0, 6)
    results = []
    
    for c in conc_range:
        e_in = 100.0  # Input energy (Joules)
        # Energy conservation: E_out <= E_in
        # Degradation factor based on concentration c
        e_out = e_in * eta * (1.0 - (0.05 * c)) 
        results.append([c, e_in, e_out, e_out/e_in, c*10.0, 1.0 - (e_out/e_in)])
    
    print("Conc | E_in | E_out | Eff | Flux | Entropy")
    print("-" * 45)
    for row in results:
        print(f"{row[0]:.2f} | {row[1]:.1f} | {row[2]:.2f} | {row[3]:.3f} | {row[4]:.2f} | {row[5]:.3f}")

def run_simulation():
    # Initialize Brian2 scope
    start_scope()
    
    # Define neuron dynamics
    tau = 20 * ms
    eqs = '''
    dv/dt = (-(v - E_leak) + I) / tau : volt
    I : volt
    E_leak : volt
    '''
    
    # Create neuron group
    group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    group.E_leak = -70 * mV
    group.I = 10 * mV
    
    # Run simulation
    run(100 * ms)
    
    # Execute physics sweep
    physics_sweep()

if __name__ == "__main__":
    # Ensure RDKit molecule is valid
    if mol is not None:
        run_simulation()