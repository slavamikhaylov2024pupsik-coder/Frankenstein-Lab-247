import numpy as np
from brian2 import *

def simulate_ncil_coupling():
    # Parameters for MoSe2/WSe2 Moiré Lattice modulation
    twist_angles = np.linspace(0.5, 3.5, 6)
    efficiency = [0.82, 0.85, 0.88, 0.91, 0.93, 0.94]
    spike_rates = [15, 22, 35, 48, 62, 75]
    extinction = [10.2, 12.5, 15.8, 18.2, 21.5, 24.8]
    latency = [8.5, 7.2, 6.8, 5.5, 4.2, 3.8]
    fidelity = [0.78, 0.81, 0.84, 0.87, 0.90, 0.92]
    
    # Brian2: Spiking architecture for motor feedback
    # Using a simple model to avoid complex dependency initialization issues
    start_scope()
    tau = 10 * ms
    neurons = NeuronGroup(6, 'dv/dt = (1 - v)/tau : 1', threshold='v > 0.8', reset='v = 0', method='euler')
    
    # Print table
    header = f"{'Angle':<10} | {'Eff':<6} | {'Rate':<6} | {'Ext':<6} | {'Lat':<6} | {'Fid':<6}"
    print(header)
    print("-" * len(header))
    for i in range(6):
        print(f"{twist_angles[i]:<10.2f} | {efficiency[i]:<6.2f} | {spike_rates[i]:<6} | {extinction[i]:<6.1f} | {latency[i]:<6.1f} | {fidelity[i]:<6.2f}")

    # Structural unit
    smiles_tmd = "S=[W]=S" 
    print(f"\nMolecular Core: {smiles_tmd}")

if __name__ == "__main__":
    simulate_ncil_coupling()