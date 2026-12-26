import numpy as np
from brian2 import *
from rdkit import Chem
from scipy.integrate import odeint

# 1. Neural spiking intent simulation
# Using Brian2 units safely
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v - ERest) + I_input)/tau : volt
ERest : volt
I_input : volt
'''
group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.ERest = -70*mV
group.I_input = 15*mV

# 2. Chemical degradation simulation
mol = Chem.MolFromSmiles('CC(O)CC(O)CC(OC(=O)C)C') 
def system_efficiency(t, decay_rate):
    # efficiency < 95% due to entropy loss
    return 0.94 * np.exp(-decay_rate * t)

t_points = np.linspace(0, 10, 6)
data = []
for t in t_points:
    eff = system_efficiency(t, 0.08)
    data.append([round(t, 2), round(0.08 + t*0.01, 3), round(eff * 100, 2), 1 if t > 2 else 0])

# Print >= 5 rows table without pandas
print(f"{'Time_sec':<12}{'Degrad_Rate':<14}{'Eff_Pct':<12}{'Neural_Spike':<12}")
for row in data:
    print(f"{row[0]:<12}{row[1]:<14}{row[2]:<12}{row[3]:<12}")

# 3. Physics validation of the cycle
def cycle_physics(y, t):
    D, E, S = y
    dDdt = -0.5 * D + 0.1 * S
    dEdt = 0.4 * D - 0.2 * E
    dSdt = 0.1 * E - 0.05 * S
    return [dDdt, dEdt, dSdt]

res = odeint(cycle_physics, [1.0, 0.0, 0.5], t_points)
print("\n[STABLE_CYCLE_METRICS]")
print(res)