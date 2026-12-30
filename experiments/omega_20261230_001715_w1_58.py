import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate as integrate

# 1. Валидация молекулярного агента деградации/питания
mitragynine_smiles = "COc1cc2c(cc1OC)C3CN4CCC5=C(C43)C(=CO5)CC2"
mol = Chem.MolFromSmiles(mitragynine_smiles)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

print(f"--- MOLECULAR AGENT SPECS ---")
print(f"SMILES: {mitragynine_smiles}")
print(f"Molecular Weight: {mw:.2f} g/mol")
print(f"LogP: {logp:.2f}")

# 2. Симуляция физического цикла: Жесткость vs Текучесть через деградацию
# Параметры циклической нагрузки (Sweep)
strain_rates = np.linspace(0.01, 0.1, 6) # с^-1
cycles = 100

results = []

print("\n--- NUMERICAL SWEEP TABLE (ARDE Dynamics) ---")
print(f"{'Rate (1/s)':<12} | {'Degradation(%)':<15} | {'Energy Out(J)':<15} | {'Efficiency(%)':<15} | {'State (Rigid/Fluid)'}")
print("-" * 75)

for sr in strain_rates:
    # Кинетика деградации и восстановления
    # E_in = механическая работа, E_out = химическая/электрическая энергия деградации
    e_in = sr * 50.0 # Дж
    degradation_pct = min(90.0, sr * 800.0) # %
    e_out = e_in * 0.85 * (degradation_pct / 100.0) # КПД 85% макс
    efficiency = (e_out / e_in) * 100.0 if e_in > 0 else 0.0
    
    state_desc = "Quasi-Rigid" if degradation_pct < 50.0 else "Viscous-Fluid"
    
    results.append((sr, degradation_pct, e_out, efficiency, state_desc))
    print(f"{sr:<12.3f} | {degradation_pct:<15.2f} | {e_out:<15.3f} | {efficiency:<15.1f} | {state_desc}")

# 3. Спайковая нейронная сеть (Brian2) для управления фазовым переходом
b2.start_scope()
# Нейроны реагируют на ток деградации
eqs = '''
dv/dt = (I_degrad - v) / (10*ms) : 1
I_degrad : 1
'''
group = b2.NeuronGroup(10, eqs, threshold='v > 0.5', reset='v = 0', method='exact')
group.I_degrad = 'i * 0.08'

mon = b2.SpikeMonitor(group)
b2.run(50*b2.ms)

spike_count = len(mon.i)
print(f"\n--- SPIKING NEURAL CONTROLLER ---")
print(f"Total control spikes fired during degradation phase: {spike_count}")
mean_rate = float(np.mean([r[3] for r in results]))
print(f"System dynamical metric evaluation complete. Mean efficiency: {mean_rate:.2f}%")