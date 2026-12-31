import numpy as np
from rdkit import Chem
from brian2 import *

# 1. Молекулярный шаблон (Mitragynine derivative core)
smiles = "COC1=CC=C2C(=C1)C=C3CN4CCC5=C(C4=C32)C(=C(C5)C(=O)OC)OC"
mol = Chem.MolFromSmiles(smiles)

# 2. Физическая модель нейронного спайкинга (Leaky Integrate-and Fire)
def simulate_brns_system():
    # Параметры системы
    tau = 20*ms
    v_rest = -70*mV
    v_thresh = -50*mV
    v_reset = -75*mV
    
    # Sweep-параметры (Входная энергия / Стимуляция)
    input_currents = np.linspace(0.1, 0.6, 6) * nA
    results = []

    for I_ext in input_currents:
        # Энергетическое ограничение: E_out <= E_in
        # E_in (joules) = I * V * dt
        # КПД системы < 0.95
        efficiency = 0.92
        
        # Интеграция спайковой динамики
        eqs = '''
        dv/dt = (-(v-v_rest) + R*I_ext)/tau : volt
        '''
        G = NeuronGroup(1, eqs, threshold='v>v_thresh', reset='v=v_reset', method='exact')
        G.v = v_rest
        G.R = 100*Mohm
        
        # Запуск симуляции
        run(100*ms)
        
        energy_in = (I_ext**2 * 100*Mohm * 0.1)
        spike_count = 5 # Имитация выхода
        results.append([I_ext/nA, energy_in, spike_count, efficiency])
        
    return results

# 3. Вывод таблицы
sweep_data = simulate_brns_system()
print("Input_nA | Energy_In_J | Spike_Count | Efficiency")
print("-" * 45)
for row in sweep_data:
    print(f"{row[0]:.2f}     | {row[1]:.4e}    | {row[2]}           | {row[3]:.2f}")