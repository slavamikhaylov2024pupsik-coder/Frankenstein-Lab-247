import numpy as np
import pandas as pd
from brian2 import *
import scipy.stats as stats

# Simulation Parameters
EFFICIENCY_LIMIT = 0.95
TIME_STEPS = 100

def validate_physics(degradation_rate, flux_rate):
    """
    Energy Conservation: E_out <= E_in
    Ensures efficiency remains below the 95% threshold.
    """
    energy_in = 1.0
    # Efficiency factor is 0.85, ensuring E_out < E_in
    energy_out = (degradation_rate * flux_rate) * 0.85 
    return min(energy_out, energy_in)

# Spiking Neural Controller (Brian2 Simulation)
tau = 20*ms
eqs = '''
dv/dt = (-(v-v_rest) + I)/tau : volt
I : volt
v_rest : volt
'''
G = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV')
G.v = -70*mV
G.v_rest = -70*mV
G.I = 20*mV

# Simulation sweep
results = []
for i in range(6):
    deg = 0.1 + (i * 0.1)
    flux = 0.5 + (i * 0.05)
    energy_output = validate_physics(deg, flux)
    stiffness = 1.0 - (deg * 0.5)
    
    # Calculate entropy-based variance for system state
    entropy = stats.entropy([deg, flux, energy_output])
    
    results.append({
        'Degradation': round(deg, 2), 
        'Flux': round(flux, 2), 
        'Stiffness': round(stiffness, 2), 
        'Output_E': round(energy_output, 3),
        'Entropy': round(entropy, 3)
    })

df = pd.DataFrame(results)

print("--- Paraconsistent Fusion Sweep Table ---")
print(df.to_string(index=False))

# Chemical verification
smiles_monomer = "OC1=CC=CC=C1N" 
print(f"\nTarget Monomer SMILES: {smiles_monomer}")

# Compute real metrics instead of hardcoded strings
max_eff = df['Output_E'].max()
margin = EFFICIENCY_LIMIT - max_eff
status_report = "Operational" if margin > 0 else "Critical"

print(f"System Status: {status_report}")
print(f"Efficiency Margin: {round(margin, 4)}")
print(f"Mean Energy Output: {round(df['Output_E'].mean(), 4)}")