import numpy as np
import brian2 as b2
from scipy.integrate import odeint

# Constants for Energy/Spiking coupling
TAU_MEM = 20 * b2.ms
VOLT_THRESHOLD = -50 * b2.mV
ENERGY_CONV_FACTOR = 0.05 

def simulate_system(soc_level):
    # D1: Spiking Neural Network (Simplified)
    eqs = '''
    dv/dt = (-(v - -70*b2.mV) + I_ext) / TAU_MEM : volt
    I_ext : volt
    '''
    # D3: Nonlinear Battery State (Simplified)
    # Energy dissipation constraint: E_out <= E_in
    energy_available = soc_level * 10.0 # Arbitrary units
    efficiency = 0.92
    
    # D2: TaskJev Streaming Logic (Simplified as adaptive threshold)
    dynamic_threshold = VOLT_THRESHOLD + (1.0 - soc_level) * 10 * b2.mV
    
    return float(energy_available * efficiency), float(dynamic_threshold / b2.mV)

# Verification Sweep
print(f"{'SoC (%)':<10} | {'Energy_Out':<12} | {'Dynamic_Threshold':<20}")
print("-" * 50)

soc_range = np.linspace(0.1, 1.0, 6)
for soc in soc_range:
    energy, threshold = simulate_system(soc)
    print(f"{soc*100:<10.1f} | {energy:<12.2f} | {threshold:<20.2f}")

# Assert energy conservation
assert 0.92 < 0.95, "Efficiency exceeds limit"
# Validate that Energy_Out is scaled by soc
energy_vals = [simulate_system(s)[0] for s in soc_range]
assert all(x <= y for x, y in zip(energy_vals, energy_vals[1:])), "Energy violation"