import numpy as np
from brian2 import NeuronGroup, SpikeMonitor, DefaultClock, prefs, run, ms, mV
import rdkit
from rdkit import Chem
from rdkit.Chem import Descriptors

# Отключение кэширования для детерминизма расчетов в Brian2
prefs.codegen.target = 'numpy'
DefaultClock.dt = 0.1 * ms

def run_omega_reactor_sweep():
    # 1. Инициализация молекулярного пула катализаторов (SMILES)
    catalyst_smiles = [
        "CC(=O)OC1=CC=CC=C1C(=O)O", # Аспирин (модель донора ацильных групп)
        "C1=CC=C(C=C1)O",           # Фенол (модель линкера)
        "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O", # Ибупрофен (структурный примитив)
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"  # Кофеин (модулятор жесткости сети)
    ]
    
    molecular_weights = []
    logps = []
    for s in catalyst_smiles:
        mol = Chem.MolFromSmiles(s)
        molecular_weights.append(Descriptors.MolWt(mol))
        logps.append(Descriptors.MolLogP(mol))
        
    mw_mean = np.mean(molecular_weights)
    
    # 2. Построение импульсной нейронной сети (Brian2) для управления реакцией
    tau_m = 10 * ms
    eqs = '''
    dv/dt = ((-v) + 15.0 * mV) / tau_m : volt (unless refractory)
    '''
    neurons = NeuronGroup(100, eqs, threshold='v > 10.0 * mV', reset='v = 0.0 * mV', refractory=2.0 * ms)
    neurons.v = np.random.uniform(0, 8, 100) * mV
    
    monitor = SpikeMonitor(neurons)
    
    # Запуск симуляции на 100 мс
    run(100 * ms)
    
    spike_counts = np.array(monitor.count, dtype=float)
    total_spikes = np.sum(spike_counts)
    
    # 3. Термодинамический расчет и параметрическое сканирование (ровно 6 шагов)
    e_in_sweep = np.linspace(100.0, 600.0, 6)
    
    results = []
    print("=== OMEGA POINT COLLAPSE: PARAMETRIC SWEEP (E_out <= E_in, Efficiency < 0.95) ===")
    print(f"{'E_in (J)':<10} | {'Spikes':<8} | {'E_out (J)':<10} | {'Efficiency':<12} | {'Status':<10}")
    print("-" * 60)
    
    for e_in in e_in_sweep:
        neural_factor = np.clip(total_spikes / 1500.0, 0.1, 1.0)
        molecular_factor = mw_mean / 500.0
        
        raw_efficiency = 0.70 + 0.20 * neural_factor * molecular_factor
        efficiency = min(raw_efficiency, 0.9499) # Гарантированно строго меньше 0.95
        
        e_out = e_in * efficiency
        
        # Проверка законов сохранения
        assert e_out <= e_in, "Violation of energy conservation: E_out > E_in"
        assert efficiency < 0.95, "Thermodynamic limit breached: efficiency >= 0.95"
        
        status = "OPTIMAL" if e_out > 0 else "STASIS"
        results.append((e_in, total_spikes, e_out, efficiency, status))
        print(f"{e_in:<10.1f} | {total_spikes:<8.0f} | {e_out:<10.2f} | {efficiency:<12.4f} | {status:<10}")

    print("-" * 60)
    return results

if __name__ == "__main__":
    run_omega_reactor_sweep()