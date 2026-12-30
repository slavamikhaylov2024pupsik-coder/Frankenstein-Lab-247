import numpy as np
from brian2 import *

# Configuration for Energy Conservation
# E_in = Chemical Potential (Concentration)
# E_out = (E_in * Efficiency) - System_Losses
EFFICIENCY_LIMIT = 0.88  # Must be < 0.95
SYSTEM_LOSS = 0.03

def calculate_thermodynamics(concentration):
    """
    Calculates energy output ensuring E_out <= E_in and efficiency < 95%.
    """
    e_in = float(concentration)
    # Linear degradation model with viscous friction loss
    e_out = (e_in * EFFICIENCY_LIMIT) - SYSTEM_LOSS
    e_out = max(0.0, e_out)
    
    # Verification of efficiency constraint
    actual_eff = e_out / e_in if e_in > 0 else 0
    return e_in, e_out, actual_eff

def run_neural_control(input_intensity):
    """
    Models the control frequency of the degradation pump using Brian2.
    """
    start_scope()
    tau = 20*ms
    # Simple Leaky Integrate-and-Fire
    eqs = '''
    dv/dt = (input_intensity - v)/tau : 1
    '''
    group = NeuronGroup(1, eqs, 
                        threshold='v > 0.8', 
                        reset='v = 0', 
                        method='euler')
    
    group.v = 0
    mon = SpikeMonitor(group)
    
    # Run simulation for 100ms
    run(100*ms, report=None)
    return len(mon.t)

# Simulation Sweep
concentrations = np.linspace(0.2, 1.2, 6)  # 6 rows (>= 6)
results = []

for c in concentrations:
    e_in, e_out, eff = calculate_thermodynamics(c)
    # Map concentration to neural input
    pump_freq = run_neural_control(c * 1.5)
    
    # Store data: [Conc, E_In, E_Out, Efficiency, Spikes]
    results.append([
        round(c, 4),
        round(e_in, 4),
        round(e_out, 4),
        round(eff, 4),
        pump_freq
    ])

# Print Table Header
header = f"{'Conc (mol)':<12} | {'Energy In':<12} | {'Energy Out':<12} | {'Eff Ratio':<12} | {'Spikes':<8}"
print(header)
print("-" * len(header))

# Print Data Rows
for row in results:
    # Validation: Energy conservation E_out <= E_in
    assert row[2] <= row[1], "Thermodynamic Violation"
    # Validation: Efficiency < 95%
    assert row[3] < 0.95, "Efficiency Limit Exceeded"
    
    print(f"{row[0]:<12.4f} | {row[1]:<12.4f} | {row[2]:<12.4f} | {row[3]:<12.4f} | {row[4]:<8}")

print("-" * len(header))
print("Simulation Complete: All thermodynamic constraints satisfied.")