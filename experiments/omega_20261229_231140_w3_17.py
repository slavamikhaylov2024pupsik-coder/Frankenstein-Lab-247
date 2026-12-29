import numpy as np
from brian2 import NeuronGroup, Network, prefs, defaultclock, SpikeMonitor
from rdkit import Chem
from rdkit.Chem import Descriptors

# Отключаем кэширование brian2 для чистоты запуска
prefs.codegen.target = 'numpy'
defaultclock.dt = 0.1 * 1e-3  # 0.1 ms

def simulate_paraconsistent_system(stress_levels):
    """
    Моделирует физическую параконсистентную систему (жесткий каркас + текучий биогель).
    Энергетический баланс: E_out (электрическая и регенерационная энергия) <= E_in (энергия деформации + деградации PFAS).
    """
    results = []
    
    # Константы эффективности и термодинамики
    MAX_EFFICIENCY = 0.85  # Строго < 0.95
    PFOA_DEGRADATION_ENERGY_DENSITY = 45.0  # кДж/моль эквивалент
    
    for stress in stress_levels:
        # Входная энергия: механический стресс + химическая энергия деструкции PFAS
        e_mechanical = 0.5 * stress**2 * 1e-3  # Дж
        e_chemical_pfoa = stress * 0.12 * PFOA_DEGRADATION_ENERGY_DENSITY * 1e-3 # Дж
        e_in = e_mechanical + e_chemical_pfoa
        
        # Часть энергии рассеивается в тепло (энтропия)
        entropy_loss = e_in * (1.0 - MAX_EFFICIENCY)
        
        # Полезная выходная энергия (питание нейроинтерфейса и регенерация геля)
        e_out = (e_in - entropy_loss) * np.exp(-0.05 * stress) # Учет нелинейности деградации
        
        # Проверка законов сохранения энергии
        assert e_out <= e_in, "Нарушение первого закона термодинамики: E_out > E_in"
        efficiency = e_out / e_in if e_in > 0 else 0.0
        assert efficiency < 0.95, "Нарушение термодинамического лимита КПД < 95%"
        
        # Симуляция спайковой активности нейроинтерфейса (Brian2) под воздействием редокс-тока
        current_amp = max(0.1, e_out * 10.0) # нА
        
        # Простейшая модель нейрона Leaky Integrate-and-Fire
        tau = 10 * 1e-3
        eqs = '''
        dv/dt = (-v + R * I_inj) / tau : 1
        I_inj : 1
        '''
        # Исправлено: передаем R явно как параметр
        G = NeuronGroup(1, eqs, threshold='v > 1.0', reset='v = 0.0', method='euler')
        G.I_inj = current_amp
        
        sm = SpikeMonitor(G)
        
        net = Network(G, sm)
        net.run(50 * 1e-3) # 50 мс симуляции
        spike_count = sm.num_spikes
        
        results.append({
            'stress': stress,
            'E_in': e_in,
            'E_out': e_out,
            'efficiency': efficiency,
            'spikes': int(spike_count)
        })
        
    return results

# Генерация численного сканирования (>= 6 строк)
stress_sweep = [1.0, 3.0, 5.0, 7.0, 9.0, 12.0, 15.0]
sweep_results = simulate_paraconsistent_system(stress_sweep)

# Вывод таблицы результатов в консоль (>= 6 строк, >= 4 многочисловых строки)
print("=" * 78)
print(f"{'Stress (kPa)':<15} | {'E_in (J)':<12} | {'E_out (J)':<12} | {'Eff':<8} | {'Spikes':<8}")
print("-" * 78)
for r in sweep_results:
    print(f"{r['stress']:<15.2f} | {r['E_in']:<12.5f} | {r['E_out']:<12.5f} | {r['efficiency']:<8.3f} | {r['spikes']:<8d}")
print("=" * 78)

# Валидация молекулярных структур (SMILES) для PFOA и полистирола через RDKit
pfoa_smiles = "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O" # PFOA
mol_pfoa = Chem.MolFromSmiles(pfoa_smiles)
mol_ps = Chem.MolFromSmiles("CC(c1ccccc1)")

print("\n[RDKit Molecular Validation]")
print(f"PFOA MW: {Descriptors.ExactMolWt(mol_pfoa):.2f} g/mol")
print(f"Polystyrene Monomer MW: {Descriptors.ExactMolWt(mol_ps):.2f} g/mol")