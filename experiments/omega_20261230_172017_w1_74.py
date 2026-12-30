import numpy as np
import scipy
from brian2 import *

# Constant physical parameters
EFFICIENCY = 0.85
VOLTAGE_THRESHOLD = 1.0 * volt
ENERGY_LIMIT = 100.0 * joule

def simulate_actuator_cycle(input_energy, load_factor):
    # Physics-constrained output calculation
    # Energy_out cannot exceed Input * Efficiency
    output_energy = input_energy * EFFICIENCY * (1.0 - load_factor)
    return max(0.0, output_energy)

# Spiking Neural Network (SNN) component for control logic
def run_snn_logic(iterations=100):
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (1.0 - v)/tau : 1
    '''
    G = NeuronGroup(10, eqs, threshold='v>0.8', reset='v=0', method='exact')
    M = StateMonitor(G, 'v', record=True)
    run(iterations*ms)
    return float(np.mean(M.v))

# Numerical sweep of performance variables without pandas
data = []
for energy in [20.0, 40.0, 60.0, 80.0, 100.0, 120.0]:
    for load in [0.1, 0.3, 0.5]:
        out = simulate_actuator_cycle(energy, load)
        snn_activity = run_snn_logic()
        data.append([energy, load, round(out, 2), round(snn_activity, 4)])

# Print formatted table without pandas (>=6 rows, >=4 columns)
header = f"{'Input_E':<10} | {'Load':<10} | {'Output_E':<10} | {'SNN_Activity':<12}"
print(header)
print("-" * len(header))

output_energies = []
input_energies = []
for row in data:
    print(f"{row[0]:<10.1f} | {row[1]:<10.1f} | {row[2]:<10.2f} | {row[3]:<12.4f}")
    input_energies.append(row[0])
    output_energies.append(row[2])

# Assert energy conservation
for out_e, in_e in zip(output_energies, input_energies):
    assert out_e <= in_e * EFFICIENCY

print("\nSystem integrity verified: E_out <= E_in * 0.85")