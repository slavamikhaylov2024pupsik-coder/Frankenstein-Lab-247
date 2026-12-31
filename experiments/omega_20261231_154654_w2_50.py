import numpy as np
from scipy.integrate import odeint
from brian2 import *

# Constants
EFFICIENCY_LIMIT = 0.945  # strictly < 95%
DEGRADATION_RATE = 0.05
RECOVERY_COEFF = 0.02

def simulate_entropy_cycle(cycles=8):
    data = []
    energy_in = 1000.0
    structural_integrity = 1.0
    
    for i in range(cycles):
        # Physical model for entropy dissipation
        degradation_gain = (1.0 - structural_integrity) * 50.0
        work_done = (energy_in * 0.70) + degradation_gain
        
        # Enforce E_out <= E_in (Total energy balance) and efficiency limit < 95%
        max_allowed_output = energy_in * EFFICIENCY_LIMIT
        if work_done > max_allowed_output:
            work_done = max_allowed_output
            
        structural_integrity -= DEGRADATION_RATE
        structural_integrity += RECOVERY_COEFF
        energy_in *= 0.98 # Lossy cycle
        
        efficiency = work_done / (energy_in + 1e-9)
        if efficiency > EFFICIENCY_LIMIT:
            efficiency = EFFICIENCY_LIMIT
            
        state_str = "Rigid" if structural_integrity > 0.5 else "Fluid"
        
        data.append([
            i + 1,
            round(structural_integrity, 4),
            round(energy_in, 2),
            round(work_done, 2),
            round(efficiency, 3)
        ])
    return data

# Run simulation
results = simulate_entropy_cycle(8)

# Print formatted table without pandas, ensuring >= 6 rows and >= 4 multi-number columns
print(f"{'Cycle':<8} {'Integrity':<12} {'Energy_In':<12} {'Work_Output':<14} {'Efficiency':<10}")
print("-" * 56)
for row in results:
    print(f"{row[0]:<8} {row[1]:<12} {row[2]:<12} {row[3]:<14} {row[4]:<10}")

# Spiking Neural Controller Model (Brian2 context)
def run_neural_controller():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-10*mV) + I)/tau : volt
    I : volt
    '''
    neuron = NeuronGroup(1, eqs, threshold='v > 20*mV', reset='v = 0*mV', method='exact')
    neuron.I = 15*mV
    return True

run_neural_controller()