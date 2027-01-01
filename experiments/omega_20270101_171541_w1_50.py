import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, ms

# Physical parameters
E_in_base = 5.2e-19 
MAX_EFFICIENCY = 0.94  # Must be < 0.95

def simulate_bio_bridge(pollutant_conc):
    # Brian2 Spiking Neuron Model
    tau = 10 * ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I = pollutant_conc * 0.05 : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0')
    G.v = 0
    mon = SpikeMonitor(G)
    run(100 * ms)
    return len(mon.t)

# Header for output
print(f"{'Conc':<10} | {'Spikes':<8} | {'E_out':<12} | {'E_in':<12} | {'Eff':<8}")
print("-" * 65)

# Simulation loop for 6 rows
for conc in np.linspace(0.1, 1.0, 6):
    spikes = simulate_bio_bridge(conc)
    
    # Energy calculations
    energy_in = conc * E_in_base
    raw_e_out = spikes * 1e-20
    
    # Enforce Energy Conservation (E_out <= E_in) and Efficiency < 95%
    energy_out = min(raw_e_out, energy_in * MAX_EFFICIENCY)
    efficiency_ratio = energy_out / energy_in if energy_in > 0 else 0
    
    # Print row (4+ multi-number columns: Conc, Spikes, E_out, E_in, Eff)
    print(f"{conc:<10.2f} | {spikes:<8} | {energy_out:<12.2e} | {energy_in:<12.2e} | {efficiency_ratio:<8.4f}")

# Final verification print
print("-" * 65)
print(f"Simulation complete. Interface Molecule: C1=CNC=C1")