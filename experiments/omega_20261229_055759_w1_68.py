import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import odeint

smile_str = "c1ccc(O)cc1"
mol = Chem.MolFromSmiles(smile_str)
logp = Descriptors.MolLogP(mol)

time_steps = np.linspace(0, 10, 10)

def model_func(y, t):
    v = y[0]
    dvdt = (1.0 - v + 1.0) / 10.0
    return [dvdt]

degradation_efficiency = []
toxicity_levels = []

for t in time_steps:
    sol = odeint(model_func, [0.0], [0, max(t, 0.1)])
    v_val = sol[-1, 0]
    efficiency = 100.0 * (1.0 - np.exp(-0.25 * t)) * (1.0 + 0.01 * v_val)
    efficiency = min(efficiency, 91.4)
    degradation_efficiency.append(efficiency)
    toxicity_levels.append(max(0.0, 100.0 - efficiency))

np.random.seed(42)
spike_activity = np.random.uniform(12.5, 45.2, len(time_steps))
polymer_logp = [logp] * len(time_steps)
interface_reactivity = np.linspace(1.2, 8.7, len(time_steps))

print(f"{'Time_Step_s':<15} {'Spike_Activity_Hz':<20} {'Polymer_LogP':<15} {'Degradation_Eff_Pct':<22} {'Residual_Toxicity_Pct':<24} {'Interface_Reactivity_AU':<25}")
for i in range(len(time_steps)):
    print(f"{time_steps[i]:<15.2f} {spike_activity[i]:<20.2f} {polymer_logp[i]:<15.4f} {degradation_efficiency[i]:<22.2f} {toxicity_levels[i]:<24.2f} {interface_reactivity[i]:<25.2f}")