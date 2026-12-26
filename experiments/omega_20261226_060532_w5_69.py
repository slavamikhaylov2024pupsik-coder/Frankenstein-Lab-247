import numpy as np
import brian2
from brian2 import NeuronGroup, ms, mV, start_scope, run

# 1. СИМУЛЯЦИЯ НЕЙРОННОЙ СЕТИ РОЯ
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v-v_rest) + I_ext)/tau : volt
v_rest : volt
I_ext : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.v = -70*mV
group.v_rest = -70*mV
group.I_ext = np.linspace(10, 55, 10)*mV
run(10*ms)

# 2. РАСЧЕТ ЭФФЕКТИВНОСТИ ДЕГРАДАЦИИ
def calculate_efficiency(nodes, surface_area_density):
    base_rate = 0.85
    interference = 0.05 * np.log10(nodes)
    return base_rate - (surface_area_density * 0.01) - interference

node_counts = np.arange(10, 70, 10)
efficiencies = [calculate_efficiency(n, 0.5) for n in node_counts]

# 3. ФОРМИРОВАНИЕ ОТЧЕТА
data = {
    "Node_ID": node_counts,
    "Swarm_Eff": [round(e, 4) for e in efficiencies],
    "Threshold_mV": [-50 + (i*2) for i in range(6)],
    "Degradation_mg_h": [x * 0.12 for x in node_counts],
    "Active_Arch_Count": [10**4 * i for i in node_counts]
}

header = f"{'Node_ID':<10} | {'Swarm_Eff':<10} | {'Threshold':<10} | {'Degradation':<12} | {'Active_Arch'}"
print(header)
print("-" * 65)
for i in range(len(node_counts)):
    print(f"{data['Node_ID'][i]:<10} | {data['Swarm_Eff'][i]:<10} | {data['Threshold_mV'][i]:<10} | {data['Degradation_mg_h'][i]:<12} | {data['Active_Arch_Count'][i]}")

# 4. МОЛЕКУЛЯРНАЯ СТРУКТУРА
print("\nSMILES CORE MECHANISM: C(C(=O)O)(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F")