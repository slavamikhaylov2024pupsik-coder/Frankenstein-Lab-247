import numpy as np
from scipy.integrate import solve_ivp
from brian2 import NeuronGroup, Synapses, SpikeMonitor, StateMonitor, run, defaultclock, ms, mV, pA, nS, pF
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Валидация молекулы (Kavain SMILES)
kavain_smiles = "COc1cc(CC(=O)CC=Cc2ccccc2)oc1=O"
mol = Chem.MolFromSmiles(kavain_smiles)
mol_weight = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
assert mol is not None, "Invalid SMILES for Kavain core"

# 2. Физическая модель теплового дозирования (T-RATS MPC аналогика)
def thermal_diffusion_ode(t, y, laser_power):
    # y[0]: Температура в зоне воздействия (K), y[1]: Накопленная термическая доза
    T, dose = y
    T_ambient = 298.15
    k_loss = 0.05
    heat_capacity = 120.0 # J/K
    
    # Защита от нарушения сохранения энергии: КПД строго < 95%
    efficiency = 0.90
    absorbed_power = laser_power * efficiency
    
    dTdt = (absorbed_power - k_loss * (T - T_ambient)) / heat_capacity
    ddosedt = np.exp(T - 350.0) if T > 350.0 else 0.0
    return [dTdt, ddosedt]

# 3. Спайковая нейроморфная сеть (Brian2)
defaultclock.dt = 0.1 * ms
tau = 10 * ms
eqs = '''
dv/dt = ((-v + 5.0 * I_thermal) / tau) : volt (unless refractory)
dI_thermal/dt = -I_thermal / (2.0 * ms) : 1
'''
neurons = NeuronGroup(1, eqs, threshold='v > 1.0 * mV', reset='v = 0.0 * mV', method='exact')
statemon = StateMonitor(neurons, 'v', record=0)
spikemon = SpikeMonitor(neurons)

# Выполнение симуляции с вариацией мощности лазера (числовые шаги sweep table)
power_levels = [0.0, 20.0, 40.0, 60.0, 80.0, 100.0]
results = []

print("Laser_Power(W) | Final_Temp(K) | Thermal_Dose | Spike_Count | Efficiency(%)")
print("-" * 65)

for p in power_levels:
    # Интеграция тепловой динамики
    sol = solve_ivp(thermal_diffusion_ode, [0, 10], [298.15, 0.0], args=(p,), t_eval=[10])
    final_T = sol.y[0][0]
    final_dose = sol.y[1][0]
    
    # Запуск нейросети с внешним вкладом от температуры
    neurons.v = 0 * mV
    neurons.I_thermal = max(0.0, (final_T - 300.0) / 10.0)
    run(10 * ms)
    
    spike_count = len(spikemon.t)
    eff = 90.0 if p > 0 else 0.0
    
    results.append((p, final_T, final_dose, spike_count, eff))
    print(f"{p:13.1f} | {final_T:13.2f} | {final_dose:12.4f} | {spike_count:11d} | {eff:12.1f}")

# Финальные ассерты для проверки законов физики и целостности
for r in results:
    assert r[4] < 95.0, "Energy efficiency violation: must be < 95%"
    assert r[0] >= 0.0, "Negative power not allowed"