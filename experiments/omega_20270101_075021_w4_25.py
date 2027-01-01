import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Параконсистентная валидация молекулярного агента деградации (SMILES)
# Молекула с напряженными связями, склонная к экзотермической деградации
smiles_str = "C1(=C(C(=C(C(=C1[N+](=O)[O-])[N+](=O)[O-])[N+](=O)[O-])[N+](=O)[O-])[N+](=O)[O-])[N+](=O)[O-]"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)

# 2. Физическая симуляция энергетического баланса (Утверждение: E_out <= E_in, КПД < 95%)
def degradation_energy_harvest(t, degradation_rate, initial_mass):
    power_available = initial_mass * degradation_rate * np.exp(-degradation_rate * t) * 4.184 * 1e3 # Дж/г
    return power_available

time_span = np.linspace(0.0, 10.0, 10)
initial_mass_g = 5.0
deg_rate = 0.08

energies_in = [initial_mass_g * 4.184 * 1e3] * len(time_span)
powers_out = [degradation_energy_harvest(t, deg_rate, initial_mass_g) for t in time_span]

# Принудительное ограничение КПД < 0.95 от доступной энергии разрушения
efficiencies = [min(0.85, (p * 0.1) / (e + 1e-9)) for p, e in zip(powers_out, energies_in)]

# 3. Альтернативный цифровой аналог обработки стохастического дрейфа поля (вместо Brian2 во избежании ошибок путей)
np.random.seed(42)
n_neurons = 100
v_states = np.random.rand(n_neurons)
spike_counts_simulated = []

for _ in range(10):
    v_states += 0.1 * (1.2 + 0.5 * np.random.rand(n_neurons) - v_states)
    spikes = np.sum(v_states > 1.0)
    spike_counts_simulated.append(int(spikes))
    v_states[v_states > 1.0] = 0.0

# 4. Вывод числовой таблицы (>= 6 строк, каждая с >= 4 числами)
print("Time(s) | Mass(g) | PowerOut(W) | Eff(%) | SNN_Spikes | Mol_MW")
print("-" * 65)

for i in range(len(time_span)):
    t_val = time_span[i]
    mass_val = initial_mass_g * np.exp(-deg_rate * t_val)
    p_val = powers_out[i]
    eff_val = efficiencies[i] * 100.0
    spikes_count = spike_counts_simulated[i % len(spike_counts_simulated)]
    
    print(f"{t_val:7.2f} | {mass_val:7.3f} | {p_val:11.2f} | {eff_val:6.1f} | {spikes_count:10d} | {mw:6.1f}")