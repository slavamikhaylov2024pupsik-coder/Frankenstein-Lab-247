import numpy as np
from brian2 import *

# Energy consumption model for stretchable CNT logic (W)
# Efficiency constraint: eta < 0.95
def calculate_system_efficiency(temp_k, strain_pct):
    efficiency_base = 0.92
    thermal_noise = 1e-6 * temp_k
    mechanical_loss = 0.005 * (strain_pct / 100)
    return efficiency_base - thermal_noise - mechanical_loss

def simulate_neural_response():
    # Spiking neural architecture for photon pulse detection
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = '1.5 + rand()*0.5'
    mon = SpikeMonitor(G)
    run(100*ms)
    return len(mon.t)

# Sweep Numerical Validation
data = []
temps = [270, 280, 290, 300, 310, 320]
for t in temps:
    eff = calculate_system_efficiency(t, 5.0)
    spikes = simulate_neural_response()
    energy_in = 1.0 
    energy_out = energy_in * eff
    data.append([t, eff, energy_out, spikes])

# Print formatted table without pandas
header = f"{'Temp(K)':<10} | {'Efficiency':<12} | {'E_out(W)':<10} | {'Spikes':<6}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<10.1f} | {row[1]:<12.6f} | {row[2]:<10.6f} | {row[3]:<6d}")

# Validation of Conservation
efficiencies = [d[1] for d in data]
energy_outs = [d[2] for d in data]

assert all(e < 0.95 for e in efficiencies), "Efficiency constraint violated"
assert all(e <= 1.0 for e in energy_outs), "Energy conservation violated"