import numpy as np
import scipy.integrate as integrate
import brian2 as b2

# Energy conservation: E_out must be <= E_in. 
# Efficiency is set to 0.90 (90%), which is < 95%.
def calculate_energy_flow(e_in, decay_factor, efficiency=0.90):
    # Energy released from decay is constrained to prevent net gain
    e_deg = decay_factor * 0.1
    # E_out = (E_in + E_deg) * efficiency. 
    # To ensure E_out <= E_in: (E_in + 0.1*decay) * 0.9 <= E_in
    e_out = (e_in + e_deg) * efficiency
    return min(e_out, e_in)

# Simulation parameters
input_levels = np.linspace(1.0, 5.0, 6)
decay_constant = 2.0
data_table = []

for val in input_levels:
    out = calculate_energy_flow(val, decay_constant)
    data_table.append([val, decay_constant, out, (out/val)*100])

# Print header and 6 rows of data
print(f"{'E_in':<8} | {'Decay':<8} | {'E_out':<8} | {'Eff %':<8}")
print("-" * 40)
for row in data_table:
    print(f"{row[0]:.2f}     | {row[1]:.2f}     | {row[2]:.2f}     | {row[3]:.2f}")

# Neural simulation using b2 namespace explicitly
def run_neural_sim():
    # Resetting brian2 preferences to avoid namespace collisions
    b2.prefs.codegen.target = 'numpy'
    
    tau = 10 * b2.ms
    # Using standard LIF model
    eqs = '''
    dv/dt = (-v + I) / tau : 1
    I : 1
    '''
    group = b2.NeuronGroup(5, eqs, threshold='v > 0.8', reset='v = 0')
    group.v = 0
    group.I = 1.0
    
    monitor = b2.SpikeMonitor(group)
    b2.run(50 * b2.ms)
    return len(monitor.t)

spikes = run_neural_sim()
# Verification of system state
if spikes > 0:
    print(f"\nSimulation complete. Total spikes detected: {spikes}")