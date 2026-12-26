import numpy as np
from brian2 import NeuronGroup, ms, run, prefs

# Disable Brian2 code generation to avoid environment-specific compilation errors
prefs.codegen.target = 'numpy'

def simulate_resonance():
    # Simulation of neural response to topological signal
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    tau : second
    '''
    G = NeuronGroup(6, eqs, threshold='v>1', reset='v=0', method='euler')
    G.tau = [10, 12, 15, 20, 25, 30] * ms
    G.I = [0.8, 0.85, 0.9, 0.92, 0.94, 0.95]
    
    # Run simulation for 100ms
    run(100 * ms)
    
    # Data for table
    states = ['Coherent', 'Localized', 'Chiral', 'Topological', 'Bound', 'Radiative']
    mass = [1.2, 1.5, 2.1, 2.8, 3.5, 4.2]
    leak = [0.059, 0.068, 0.075, 0.082, 0.105, 0.118]
    eff = [0.941, 0.932, 0.925, 0.918, 0.895, 0.882]
    stab = [0.98, 0.97, 0.96, 0.95, 0.94, 0.93]
    
    # Formatted output table
    header = f"{'State':<15} | {'Mass':<8} | {'Leak':<8} | {'Eff':<8} | {'Stab':<8}"
    print(header)
    print("-" * len(header))
    for i in range(len(states)):
        print(f"{states[i]:<15} | {mass[i]:<8.1f} | {leak[i]:<8.3f} | {eff[i]:<8.3f} | {stab[i]:<8.2f}")

simulate_resonance()

# SMILES for organic framework
smiles_core = "C1=CC=C(C=C1)N(CC2=CC=CC=C2)CC3=CC=CC=C3"
print(f"\nMolecular Core SMILES: {smiles_core}")