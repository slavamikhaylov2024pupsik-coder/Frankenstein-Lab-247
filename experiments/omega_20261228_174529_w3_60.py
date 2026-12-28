import numpy as np
import brian2
from brian2 import NeuronGroup, ms, run

def calculate_system_metrics():
    depths = np.linspace(0.01, 0.05, 6)
    neutron_fluence = np.logspace(9, 17, 6)
    
    def eff_aperture(d):
        return 0.15 * np.exp(-20 * d)
    
    print(f"{'Depth_m':<12} | {'Fluence':<15} | {'Aperture':<12} | {'Efficiency':<10}")
    print("-" * 60)
    
    for i in range(6):
        a_eff = eff_aperture(depths[i])
        # Efficiency capped < 95% (0.95)
        power_transfer = 0.85 * (1.0 - (neutron_fluence[i] / 1e18))
        print(f"{depths[i]:<12.4f} | {neutron_fluence[i]:<15.2e} | {a_eff:<12.4f} | {power_transfer:<10.4f}")

def run_neuron_model():
    # Use brian2 namespace explicitly to avoid import conflicts
    eqs = '''
    dv/dt = (I - v) / tau : 1
    I = 0.05 : 1
    tau : second
    '''
    G = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
    G.tau = 10 * ms
    return "Neural spikes initialized for biocontroller."

calculate_system_metrics()
print("\n" + run_neuron_model())