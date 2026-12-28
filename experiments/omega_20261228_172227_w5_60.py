import numpy as np
import pandas as pd
from brian2 import *

# Параметры системы: Токсичность (I) vs Жесткость (S)
# S_t+1 = S_t + (alpha * I_t) - (beta * decay_rate)
def simulate_structural_cycle(steps=6, alpha=0.85, beta=0.2):
    data = []
    structural_integrity = 50.0  # Начальный %
    toxicity_load = 10.0
    
    for i in range(steps):
        # Биологический отклик: чем выше токсичность, тем выше жесткость (до насыщения)
        delta_s = (alpha * toxicity_load) - (beta * (100 - structural_integrity))
        structural_integrity = np.clip(structural_integrity + delta_s, 10, 94.9)
        toxicity_load -= (structural_integrity * 0.1) # Самоочищение
        toxicity_load = max(5.0, toxicity_load + np.random.normal(2, 0.5))
        
        data.append({
            "Step": i + 1,
            "Toxicity_mM": round(toxicity_load, 2),
            "Rigidity_Index": round(structural_integrity, 2),
            "Efficiency_Score": round(structural_integrity * 0.94, 2)
        })
    return pd.DataFrame(data)

df = simulate_structural_cycle()
print(df.to_string(index=False))

# SNN критичность (Edge of Criticality)
prefs.codegen.target = 'numpy'
tau = 20*ms
eqs = '''
dv/dt = (-(v-Vr) + I)/tau : volt
I : volt
Vr : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV')
group.v = -70*mV
group.I = 'rand() * 20*mV'
monitor = SpikeMonitor(group)
run(100*ms)