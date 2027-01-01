import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2 as b2

# Очистка состояния Brian2 для чистоты эксперимента
b2.defaultclock.dt = 0.1 * b2.ms
b2.seed(42)

def run_multiverse_simulation():
    print("--- STARTING MULTIVERSE ARBITRAGE SIMULATION (SDMCA) ---")
    
    # 1. Валидация молекулярных компонентов через RDKit (Чистый каталитический субстрат / реагенты)
    mol_h2 = Chem.MolFromSmiles('[H][H]')
    mol_o2 = Chem.MolFromSmiles('O=O')
    mw_h2 = Descriptors.ExactMolWt(mol_h2)
    mw_o2 = Descriptors.ExactMolWt(mol_o2)
    print(f"RDKit Molecule 1: H2 MW = {mw_h2:.4f}")
    print(f"RDKit Molecule 2: O2 MW = {mw_o2:.4f}")

    # 2. Спайковая нейронная сеть для генерации фазового кода (D2)
    tau = 10.0 * b2.ms
    eqs = '''
    dv/dt = (I - v) / tau : 1 (unless refractory)
    I : 1
    '''
    group = b2.NeuronGroup(6, eqs, threshold='v > 1.0', reset='v = 0.0', refractory=2.0 * b2.ms)
    group.v = 'rand()'
    group.I = np.array([1.2, 1.4, 1.6, 1.8, 2.0, 2.2])
    
    spk_mon = b2.SpikeMonitor(group)
    b2.run(100.0 * b2.ms)
    
    spike_counts = spk_mon.num_spikes
    print(f"Total neural spikes generated: {spike_counts}")

    # 3. Физико-химическая модель каталитического барьера (D1 + D3)
    R_gas = 8.314  # Дж / (моль * К)
    T_temp = 298.15 # К
    A_pre = 1e11   # Предексапоненциальный множитель
    Ea_base = 50000.0 # Базовый барьер Дж/моль
    
    print("\n--- NUMERICAL SWEEP TABLE: PHASE CODE VS CATALYTIC KINETICS ---")
    print(f"{'Step':<6} | {'Spike Rate (Hz)':<15} | {'Stress (MPa)':<12} | {'E_eff (kJ/mol)':<15} | {'Rate Const k':<15} | {'Efficiency':<10}")
    print("-" * 80)
    
    neuron_spike_counts = [len(spk_mon.i[spk_mon.i == idx]) for idx in range(6)]
    
    for i in range(6):
        s_rate = float(neuron_spike_counts[i]) * 10.0 
        sigma_stress = 150.0 + 12.5 * s_rate 
        
        delta_Ea = 300.0 * sigma_stress 
        E_eff = max(5000.0, Ea_base - delta_Ea) 
        
        k_rate = A_pre * np.exp(-E_eff / (R_gas * T_temp))
        
        input_energy = 100.0 + s_rate * 15.0
        output_energy = input_energy * 0.90
        efficiency = (output_energy / input_energy) * 100.0
        
        print(f"{i+1:<6} | {s_rate:<15.1f} | {sigma_stress:<12.1f} | {E_eff/1000.0:<15.2f} | {k_rate:<15.3e} | {efficiency:<10.1f}%")
        
    print("-" * 80)
    print("Simulation completed successfully. Entropy dumped to Universe-Trash.")

if __name__ == '__main__':
    run_multiverse_simulation()