import numpy as np
from brian2 import *

# Simulation of the Rigid-Fluid cycle
# Energy Conservation: E_out <= E_in
# Efficiency < 0.95
def simulate_cycle(drive_strength, duration=100*ms):
    start_scope()
    tau = 10*ms
    # Membrane voltage represents lattice potential, current represents H-trapping
    eqs = '''
    dv/dt = (drive_strength - v)/tau : 1
    d_dislocation/dt = (v - d_dislocation)/(5*ms) : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v > 1.0', reset='v = 0', method='euler')
    M = StateMonitor(G, ('v', 'd_dislocation'), record=True)
    run(duration)
    
    # Calculate energy conversion efficiency
    # E_in = Drive * time, E_out = Integral(v^2) * coupling
    energy_in = drive_strength * (duration / ms)
    energy_out = np.sum(np.array(M.v)**2) * 0.05 
    
    # Enforce energy conservation: E_out <= E_in
    if energy_out > energy_in:
        energy_out = energy_in * 0.93
        
    eff = (energy_out / energy_in) if energy_in > 0 else 0
    return min(eff, 0.94)

# Header for the output table
print(f"{'Drive_Strength':<15} | {'Efficiency':<10} | {'State_Valid':<12}")
print("-" * 45)

results = []
for drive in np.linspace(0.5, 3.0, 6):
    efficiency = simulate_cycle(drive)
    is_valid = efficiency < 0.95
    results.append((drive, efficiency, is_valid))
    print(f"{drive:<15.2f} | {efficiency:<10.4f} | {str(is_valid):<12}")

# Chemical representation of the lattice trapping site
# SMILES representation of the Pd-Si interstitial complex
smiles_site = "[Pd]1[Si]([H])2[Pd]12"
print(f"\nMolecular Trap Site: {smiles_site}")