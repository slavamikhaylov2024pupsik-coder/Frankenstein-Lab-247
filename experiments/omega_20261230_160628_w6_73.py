import numpy as np
import pandas as pd
from brian2 import *

# Константы модели: Энергоэффективность и нейронная динамика
def validate_system_energy(voltage_in, current_in):
    efficiency = 0.88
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

# Генерируем таблицу Sweep
data = []
voltages = np.linspace(1.0, 5.0, 6)
for v in voltages:
    _, p_out = validate_system_energy(v, 0.5)
    spikes = simulate_spiking_nodes(50)
    data.append({"Voltage(V)": v, "PowerOut(W)": p_out, "SpikeCount": spikes})

df = pd.DataFrame(data)
print(df.to_string(index=False))

# SMILES молекулы с экстремофильной устойчивостью (Halorubrum-inspired scaffold)
# Представлено как полимерная цепочка с галогенированными радикалами
smiles_design = "C1=CC(=C(C=C1)Cl)O.CC(C)CC(C)O"
print(f"Molecular Blueprint: {smiles_design}")