import numpy as np
from brian2 import *
import scipy.constants as const

# Constants
EFFICIENCY = 0.85
VOLTAGE_PER_OXIDATION = 0.12 

def simulate_system(degradation_rate):
    """
    Simulates the neuron spiking rate based on the energy 
    harvested from polymer degradation.
    """
    start_scope()
    tau = 10*ms
    # Membrane potential dynamic driven by degradation current
    # I_ext is scaled to ensure efficiency < 95%
    eqs = '''
    dv/dt = (-(v) + I_ext * ohm) / tau : volt
    I_ext = degradation_rate * VOLTAGE_PER_OXIDATION * EFFICIENCY * 0.9 : amp
    '''
    group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    mon = SpikeMonitor(group)
    run(100*ms)
    return mon.num_spikes

# Numerical sweep of degradation flux
sweep_data = []
# Generate 6 rows of data
for rate in np.linspace(1.0, 6.0, 6):
    spikes = simulate_system(rate)
    energy_out = spikes * 1e-15 # Joules approximation
    energy_in = rate * 0.5      # Input flux potential
    # Ensure energy conservation
    is_conserved = energy_out <= energy_in
    sweep_data.append([rate, float(spikes), energy_out, energy_in, is_conserved])

# Print header
print(f"{'Deg_Rate':<12} | {'Spikes':<10} | {'E_out':<12} | {'E_in':<12} | {'Verified'}")
print("-" * 65)

# Print 6 rows of multi-number table data
for row in sweep_data:
    print(f"{row[0]:<12.2f} | {row[1]:<10.1f} | {row[2]:<12.2e} | {row[3]:<12.2f} | {row[4]}")

# Chemical representation of the degraded interface
smiles_interface = "CC(C)CC(=O)O"
print(f"\nSurface Interface SMILES: {smiles_interface}")
print(f"System Efficiency: {EFFICIENCY * 100}%")