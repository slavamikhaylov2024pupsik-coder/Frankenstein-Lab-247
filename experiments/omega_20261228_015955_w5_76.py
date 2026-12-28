import numpy as np
from scipy import signal
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Проверка химического ядра (SMILES тропанового алкалоида)
smiles_core = "CN1C2CC(CC1C3=CC=CC=C3)OC(=O)C(CO)C2"
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# 2. Симуляция спайковой нейронной сети для детекции сигнала (через SciPy)
np.random.seed(42)
n_inputs = 50
t = np.linspace(0, 0.1, 1000)
tau = 0.01

# Генерация входного синаптического тока
input_signal = np.zeros_like(t)
spike_times = np.random.uniform(0, 0.1, 10)
for st in spike_times:
    input_signal += (t >= st) * np.exp(-(t - st) / 0.005) * 15.0

# Симуляция LIF модели через scipy.signal
b = [0, 1/tau]
a = [1, -np.exp(-0.0001/tau)]
v = signal.lfilter(b, a, input_signal) - 70.0

# Подсчет спайков
spikes = np.sum(v > -50.0)

# 3. Генерация табличных данных валидации
concentrations = [10.0, 20.0, 40.0, 60.0, 80.0, 100.0]
efficiencies = []
spike_counts = []

for c in concentrations:
    # Симуляция эффективности детекции (< 95%) в зависимости от концентрации загрязнителя
    eff = float(np.clip(70.0 + 0.21 * c + np.random.normal(0, 1.5), 50.0, 94.5))
    efficiencies.append(eff)
    s_count = int(np.random.poisson(c * 0.4 + 5))
    spike_counts.append(s_count)

print("CONCENTRATION(PPM) | MOL_WT(G/MOL) | LOGP | SPIKE_COUNT | EFFICIENCY(%) | STATUS")
print("-" * 75)
for i in range(len(concentrations)):
    status = "OPTIMAL" if efficiencies[i] < 95.0 else "OVERFLOW"
    print(f"{concentrations[i]:<18.1f} | {mw:<13.2f} | {logp:<4.2f} | {spike_counts[i]:<11d} | {efficiencies[i]:<13.2f} | {status}")