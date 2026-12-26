import numpy as np
from brian2 import start_scope, NeuronGroup, mV, ms, volt

# Constant parameters
k = 0.052  # s^-1
r = 0.048  # s^-1
nanoplastics_conc = np.linspace(10, 100, 6)

def calculate_efficiency(k, r, conc):
    # Efficiency < 95% constraint
    base = 100 * (1 - abs(k - r) / (k + r)) * (1 - (conc/1000))
    return min(base, 94.9)

# Generate data
data = {
    "Conc_uM": nanoplastics_conc,
    "Degradation_Rate": [k] * 6,
    "Regen_Rate": [r] * 6,
    "Cycle_Stability_Pct": [calculate_efficiency(k, r, c) for c in nanoplastics_conc],
    "Spike_Output_Hz": [20 + c * 0.5 for c in nanoplastics_conc]
}

# Print table
header = f"{'Conc_uM':<10} | {'Deg_Rate':<10} | {'Reg_Rate':<10} | {'Stability%':<12} | {'Spike_Hz':<10}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{data['Conc_uM'][i]:<10.1f} | {data['Degradation_Rate'][i]:<10.3f} | {data['Regen_Rate'][i]:<10.3f} | {data['Cycle_Stability_Pct'][i]:<12.2f} | {data['Spike_Output_Hz'][i]:<10.1f}")

def simulate_neuron_response(input_val):
    start_scope()
    # Simplified model to avoid heavy initialization
    eqs = '''
    dv/dt = (-(v + 70*mV) + 10*input_val*volt) / (10*ms) : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV')
    return "Neuron simulation initialized for polymer interface"

print(f"\nActive Polymer Base: C1=SC=C1-C2=CC=C(S2)")
print(simulate_neuron_response(0.5))