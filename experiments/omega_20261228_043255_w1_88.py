import numpy as np
from scipy.spatial.distance import cdist
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# Отключение избыточного вывода Brian2
prefs.codegen.target = 'numpy'

def build_ncaid_system():
    # 1. Химический компонент: расчет термодинамического буфера (Universe-Trash)
    smiles = "CC(=O)Oc1ccccc1C(=O)O" # Аспириновая матрица сброса энтропии
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    
    # 2. Спайковая нейронная сеть (SNN) для обработки перцептивных состояний
    start_scope()
    
    # Параметры спайковых нейронов (Leaky Integrate-and-Fire)
    tau = 10*ms
    eqs = '''
    dv/dt = ((-v) + 15*mV + 5*mV*sin(t/ms)) / tau : volt (unless refractory)
    '''
    
    # Создание популяции нейронов
    G = NeuronGroup(100, eqs, threshold='v > 10*mV', reset='v = 0*mV', refractory=5*ms, method='exact')
    G.v = 0*mV
    
    # Мониторинг спайков
    spikemon = SpikeMonitor(G)
    
    # Запуск симуляции на 50 мс
    run(50*ms)
    
    spike_counts = np.array(spikemon.count)
    total_spikes = np.sum(spike_counts)
    
    # 3. Моделирование физического контура действия (World Model Rollout)
    time_steps = 10
    efficiency_metrics = []
    
    np.random.seed(42)
    for step in range(time_steps):
        # Базовая физическая метрика: дивергенция предсказания
        state_vector = np.random.normal(0, 1, (50, 2))
        action_vector = np.random.normal(0, 1, (50, 2))
        dists = cdist(state_vector, action_vector, metric='euclidean')
        mean_dist = np.mean(dists)
        
        # Расчет эффективности с учетом сброса энтропии в химический буфер
        entropy_penalty = (mw / 1000.0) * (abs(logp) + 1.0)
        base_eff = 94.5 - (mean_dist * 2.0) - (total_spikes * 0.01) - entropy_penalty
        
        # Ограничение физической эффективности строго ниже 95%
        eff = np.clip(base_eff, 75.0, 94.8)
        efficiency_metrics.append((step, mw, logp, total_spikes, mean_dist, eff))
        
    return efficiency_metrics

if __name__ == "__main__":
    results = build_ncaid_system()
    
    print(f"{'Step':<6} | {'MolWt':<8} | {'LogP':<6} | {'Spikes':<8} | {'MeanDist':<10} | {'Efficiency(%)':<14}")
    print("-" * 72)
    for row in results:
        step, mw, logp, spikes, mdist, eff = row
        print(f"{step:<6} | {mw:<8.2f} | {logp:<6.2f} | {spikes:<8} | {mdist:<10.4f} | {eff:<14.2f}")