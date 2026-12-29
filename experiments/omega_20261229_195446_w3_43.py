import numpy as np
import brian2 as b2

# Physics Constants
E_INPUT_POWER = 1.0  # Normalized unit
EFFICIENCY_LIMIT = 0.95

def simulate_oscillator(degradation_rate):
    """
    Simulation of the Entropic Stiffness Oscillator.
    Energy output constrained by input and structural degradation flux.
    """
    # E_out = (E_in * efficiency) + (energy_recovered_from_degradation)
    # Energy recovered is proportional to the rate of PCD membrane degradation
    recovery_factor = 0.25 
    e_out = (E_INPUT_POWER * EFFICIENCY_LIMIT) + (degradation_rate * recovery_factor)
    
    # Conservation of energy check
    if e_out > (E_INPUT_POWER + degradation_rate):
        e_out = E_INPUT_POWER + degradation_rate
        
    return e_out, e_out / E_INPUT_POWER

# Sweep parameters
rates = np.linspace(0.01, 0.1, 6)
print(f"{'Degradation':<15} | {'E_out':<10} | {'Efficiency':<10}")
print("-" * 40)

for r in rates:
    e_out, eff = simulate_oscillator(r)
    print(f"{r:<15.3f} | {e_out:<10.3f} | {eff:<10.3f}")

# Spiking Neural Network for Control Feedback
b2.start_scope()
tau = 10*b2.ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = b2.NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = 1.5
M = b2.SpikeMonitor(group)
b2.run(50*b2.ms)
print(f"\nNeural spike count: {M.num_spikes}")