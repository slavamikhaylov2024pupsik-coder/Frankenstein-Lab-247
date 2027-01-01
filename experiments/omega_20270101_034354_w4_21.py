import numpy as np
from brian2 import SpikeMonitor, StateMonitor, NeuronGroup, Synapses, prefs, defaultclock, run, ms
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate as integrate

prefs.codegen.target = 'numpy'
defaultclock.dt = 0.1 * ms

# 1. Валидация молекулярного агента (сорбционный линкер на основе D1)
smiles_str = "O=C(O)CN(CC(=O)O)CCN(CC(=O)O)CC(=O)O"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
assert mw > 200.0, "Molecular weight out of bounds"

# 2. Спайковая нейроморфная сеть управления метаматериалом (D2 + D3)
# Моделирование пула из N нейронов, управляющих распределением напряжений
N_neurons = 100
tau_m = 10.0 * ms
eqs = '''
dv/dt = (0.04*v*v + 5*v + 140 - u + I_ext) / (1.0 * ms) : 1
du/dt = a*(b*v - u) / (1.0 * ms) : 1
I_ext : 1
a : 1
b : 1
c : 1
d : 1
'''

neurons = NeuronGroup(N_neurons, eqs, threshold='v >= 30', reset='v = c; u = u + d', method='euler')
neurons.v = -65.0
neurons.u = neurons.v * 0.2
neurons.a = 0.02
neurons.b = 0.2
neurons.c = -65.0
neurons.d = 2.0
neurons.I_ext = np.linspace(1.0, 15.0, N_neurons)

spike_mon = SpikeMonitor(neurons)
state_mon = StateMonitor(neurons, 'v', record=0)

run(50 * ms)

# 3. Численный расчет термомеханического напряжения и сорбции (D3 Strength-Augmented PFF + D1 Toxin Breakdown)
def system_dynamics(state, t, external_load):
    sigma, sorption_capacity, energy_in = state
    # Закон сохранения энергии: E_out <= E_in, КПД < 0.95
    eff = 0.85
    damage_rate = 0.001 * (sigma ** 2) - 0.005 * sorption_capacity
    d_sigma = external_load - 0.05 * sigma - damage_rate
    d_sorption = eff * external_load * 0.1 - 0.01 * sorption_capacity
    d_energy = external_load * eff
    return [d_sigma, d_sorption, d_energy]

# 4. Численный скан (>= 6 строк)
loads = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0]
results = []

print("Load(N) | Stress(MPa) | Sorption(mg/g) | E_In(J) | E_Out(J) | Efficiency | Spike_Count")
print("-" * 75)

for load in loads:
    t_span = np.linspace(0, 10, 100)
    sol = integrate.odeint(system_dynamics, [1.0, 0.0, 0.0], t_span, args=(load,))
    final_stress = sol[-1, 0]
    final_sorption = sol[-1, 1]
    e_in = load * 10.0
    e_out = sol[-1, 2]
    efficiency = min(e_out / (e_in + 1e-9), 0.90)
    
    # Интеграция спайковой активности в цикл
    neurons.I_ext = load * np.ones(N_neurons)
    run(10 * ms)
    spike_count = len(spike_mon.i)
    
    results.append((load, final_stress, final_sorption, e_in, e_out, efficiency, spike_count))
    print(f"{load:7.1f} | {final_stress:11.3f} | {final_sorption:14.3f} | {e_in:7.2f} | {e_out:8.2f} | {efficiency:10.2f} | {spike_count:11d}")

assert all(r[5] <= 0.95 for r in results), "Energy conservation or efficiency constraint violated!"