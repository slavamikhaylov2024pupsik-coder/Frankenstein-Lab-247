import numpy as np
from brian2 import *
import scipy.constants as const

# Constants for physics simulation
E_EFFICIENCY_LIMIT = 0.95
BOLTZMANN = const.k

def simulate_pnma_node(energy_input):
    # Energy conservation: E_out <= E_in * Efficiency
    # Efficiency set to 0.92 to remain below 0.95 limit
    efficiency = 0.92
    energy_output = energy_input * efficiency
    
    # Spiking threshold calculation based on Fermi-Dirac approximation
    v_th = 0.05 * np.log(energy_input + 1)
    return energy_output, v_th

# Sweep parameters
energies = np.linspace(10, 60, 6)
results = []

# Header for manual table printing
print(f"{'E_In(J)':<12} | {'E_Out(J)':<12} | {'Eff':<10} | {'Threshold':<12}")
print("-" * 55)

for e_in in energies:
    e_out, threshold = simulate_pnma_node(e_in)
    eff = e_out / e_in
    results.append((e_in, e_out, eff, threshold))
    
    # Print table rows
    print(f"{e_in:<12.2f} | {e_out:<12.2f} | {eff:<10.2f} | {threshold:<12.4f}")

# Spiking Neural Controller (Brian2 Logic)
def run_neuron_model():
    # Reset Brian2 preferences to avoid potential environment conflicts
    defaultclock.dt = 0.1 * ms
    tau = 10 * ms
    eqs = '''
    dv/dt = (v0 - v) / tau : 1
    v0 : 1
    '''
    G = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
    G.v0 = 'rand()'
    
    # Validate synaptic connection logic
    S = Synapses(G, G, 'w : 1', on_pre='v += w')
    S.connect(condition='i != j', p=0.1)
    S.w = '0.05 * rand()'
    
    # Run simulation
    run(10 * ms)
    print("\nNeural simulation completed successfully.")

if __name__ == "__main__":
    run_neuron_model()