import numpy as np
import brian2
from brian2 import NeuronGroup, ms, mV, start_scope

def simulate_tmas_efficiency(cycles=100):
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-10*mV) + I)/tau : volt
    I : volt
    '''
    G = NeuronGroup(10, eqs, threshold='v > 20*mV', reset='v = 0*mV')
    
    efficiency = []
    conductance_base = 0.85
    pressure_sensitivity = 0.12
    
    for _ in range(cycles):
        noise = np.random.normal(0, 0.02)
        eff_val = conductance_base + (pressure_sensitivity * np.random.rand()) - abs(noise)
        efficiency.append(min(eff_val, 0.94))
    
    return np.mean(efficiency)

print(f"{'Pressure_Index':<16} | {'Conductivity_State':<18} | {'Efficiency_Percent':<18}")
print("-" * 60)

for p in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
    eff = simulate_tmas_efficiency()
    cond = 0.82 + p * 0.05
    eff_pct = eff * 100
    print(f"{p:<16.1f} | {cond:<18.3f} | {eff_pct:<18.2f}")

smiles_core = "C1=C(S)C2=C1SC3=C2SC4=C3SC(=S4)C"
print(f"\nCore SMILES: {smiles_core}")