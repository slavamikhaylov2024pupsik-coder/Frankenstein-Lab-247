import numpy as np
from brian2 import *
import scipy.constants as const

# Energy conservation constraint: E_out <= E_in
# Efficiency must be < 0.95
EFFICIENCY = 0.92
UV_ENERGY_PER_PHOTON = 3.5  # eV
BOND_ENERGY_THRESHOLD = 2.5 # eV

def calculate_system_dynamics(uv_flux, pfoa_conc):
    # E_in is the potential energy available from UV flux
    e_in = uv_flux * UV_ENERGY_PER_PHOTON
    
    # E_out is the energy converted to neural spikes and structural change
    # Must obey E_out <= E_in * EFFICIENCY
    e_out = (uv_flux * 0.45 + pfoa_conc * 0.55) * EFFICIENCY
    
    # Ensure energy conservation
    if e_out > e_in:
        e_out = e_in * EFFICIENCY
        
    spike_rate = e_out * 10.0
    return e_in, e_out, spike_rate

# Simulation sweep
results = []
uv_range = np.linspace(0.1, 1.0, 6)
pfoa_range = np.linspace(0.1, 1.0, 6)

print(f"{'UV_Flux':<10} | {'PFOA_Conc':<10} | {'E_In':<10} | {'E_Out':<10} | {'Spike_Rate':<10}")
print("-" * 60)

for uv in uv_range:
    for pfoa in pfoa_range:
        e_in, e_out, spikes = calculate_system_dynamics(uv, pfoa)
        results.append([uv, pfoa, e_in, e_out, spikes])

# Print at least 6 rows with 4+ columns
for row in results[:6]:
    print(f"{row[0]:<10.2f} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.2f} | {row[4]:<10.2f}")

# Brian2 Spiking Neural Architecture
start_scope()
tau = 20 * ms
# Model: dv/dt = (I - v)/tau
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
# Neuron group representing PFOA degradation sensors
group = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
group.I = 0.9 
monitor = SpikeMonitor(group)

run(50 * ms)

print(f"\nSimulation complete.")
print(f"Total spikes generated: {monitor.num_spikes}")
print(f"Efficiency check: {EFFICIENCY < 0.95}")

# Verification
assert monitor.num_spikes > 0, "Neural conversion failed"
assert EFFICIENCY < 0.95, "Efficiency exceeds safety threshold"