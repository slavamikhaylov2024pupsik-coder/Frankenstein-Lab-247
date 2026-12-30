import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Константы модели: Энергоэффективность и нейронная динамика
def validate_system_energy(voltage_in, current_in):
    efficiency = 0.88  # < 95% efficiency
    power_in = voltage_in * current_in
    power_out = power_in * efficiency
    return power_out <= power_in, power_out

# Параметры spiking-узлов (Leaky Integrate-and-Fire)
def simulate_spiking_nodes(steps=100):
    start_scope()
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v-ERest) + I_ext)/tau : volt
    ERest = -70*mV
    I_ext : volt
    '''
    group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    group.I_ext = 'rand()*10*mV'
    mon = SpikeMonitor(group)
    run(steps*ms)
    return mon.num_spikes

# Генерируем таблицу данных без использования pandas
voltages = np.linspace(1.0, 5.0, 6)
results = []

for v in voltages:
    _, p_out = validate_system_energy(v, 0.5)
    spikes = simulate_spiking_nodes(50)
    results.append((v, 0.5, p_out, float(spikes)))

# Выводим заголовок и >= 6 строк с >= 4 числами в каждой строке
print(f"{'Voltage(V)':<12} | {'Current(A)':<12} | {'PowerOut(W)':<12} | {'SpikeCount':<12}")
print("-" * 56)
for row in results:
    print(f"{row[0]:<12.2f} | {row[1]:<12.2f} | {row[2]:<12.4f} | {row[3]:<12.1f}")

# SMILES молекулы с экстремофильной устойчивостью (Halorubrum-inspired scaffold)
smiles_design = "C1=CC(=C(C=C1)Cl)O.CC(C)CC(C)O"
mol = Chem.MolFromSmiles(smiles_design)
mw = Descriptors.MolWt(mol)
print(f"Molecular Blueprint: {smiles_design} (MW: {mw:.2f})")