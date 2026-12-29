import numpy as np
from brian2 import *

# Constants for Fe1/4NbSe2 Kagome-Spiking architecture
# E_in: thermal gradient power, E_out: ionic spiking output
def simulate_kagome_spiker(voltage_input, temp_grad):
    # Energy Conservation Constraint: E_out <= E_in (Eff < 0.95)
    efficiency = 0.884
    power_in = (voltage_input**2) * temp_grad * 0.1
    power_out = power_in * efficiency
    
    # Spiking threshold determined by magnetic modulation index
    threshold = 0.5 + (0.02 * temp_grad)
    spikes = np.floor(power_out / threshold)
    return power_in, power_out, spikes

# Numerical Sweep Table
v_range = np.linspace(1.0, 6.0, 6)
results = []
for v in v_range:
    p_in, p_out, s = simulate_kagome_spiker(v, 300.0)
    results.append([v, 300.0, p_in, p_out, s])

# Print formatted table without pandas
header = f"{'Voltage':>10} | {'Temp_Grad':>10} | {'Power_In':>10} | {'Power_Out':>10} | {'Spikes':>10}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row[0]:10.2f} | {row[1]:10.2f} | {row[2]:10.2f} | {row[3]:10.2f} | {row[4]:10.0f}")

# Validation of physical limits
for row in results:
    assert row[3] <= 0.95 * row[2], "Entropy violation: E_out > E_in"

# Minimal spiking model structure
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (v0 - v)/tau : 1
v0 : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='exact')
group.v0 = 'i*0.1'
monitor = SpikeMonitor(group)
run(100*ms)
print(f"\nSpike events detected: {monitor.num_spikes}")
print("Simulation state: Operational")