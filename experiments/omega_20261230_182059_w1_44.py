import numpy as np
from brian2 import *

# Параметры системы: деградация как энергетический ресурс
# E_out = (V_m * I_syn) * dt, E_in = d_rate * C_chem
def simulate_degradation_cycle(dur_ms=100):
    start_scope()
    
    # Моделирование жесткости как функции метаболического распада
    # dV/dt = (I - g*(V-E))/tau
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    degradation_rate : 1
    '''
    
    # Нейронная группа: каждый нейрон имитирует фрагмент полимера
    G = NeuronGroup(6, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
    G.I = [0.1, 0.3, 0.5, 0.7, 0.9, 1.1]
    G.degradation_rate = G.I * 0.85 # КПД < 95%
    
    M = StateMonitor(G, 'v', record=True)
    run(dur_ms * ms)
    
    # Формирование таблицы данных
    results = []
    for i in range(6):
        avg_v = np.mean(M.v[i])
        energy_out = avg_v * G.I[i] * 0.9
        energy_in = G.degradation_rate[i]
        results.append([i, G.I[i], G.degradation_rate[i], avg_v, energy_out, energy_out/energy_in])
    
    return results

print("ID | Input_I | Degradation_E | Avg_V | Energy_Out | Efficiency")
print("-" * 60)
data = simulate_degradation_cycle()
for row in data:
    print(f"{row[0]:2d} | {row[1]:7.2f} | {row[2]:13.4f} | {row[3]:5.3f} | {row[4]:10.4f} | {row[5]:9.4f}")

# RDKit SMILES check (concept)
try:
    from rdkit import Chem
    mol = Chem.MolFromSmiles('c1ccc(cc1)Nc2ccc(cc2)N')
    print(f"\nMolecule Validated: {mol.GetNumAtoms()} atoms in backbone.")
except ImportError:
    print("\nRDKit not found, skipping molecular validation.")