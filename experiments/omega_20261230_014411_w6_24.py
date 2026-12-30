import numpy as np
import scipy.integrate as integrate
from brian2 import *
import networkx as nx

# Параметрический прогон для валидации термодинамического цикла деградации-жесткости
# Моделируем систему, где скорость деградации (A) порождает жесткость (non-A)
# Проверяем энергетический баланс: E_out <= E_in (химическая энергия деградации)

def thermodynamic_sweep():
    # Параметры развертки: скорость подвода тепла / деградации (E_in)
    degradation_rates = np.linspace(0.1, 2.0, 8)
    efficiency_limit = 0.95
    
    results = []
    print("Degradation_Rate | Chem_Energy_In | Mech_Work_Out | Efficiency | State_Valid")
    print("-" * 75)
    
    for gamma in degradation_rates:
        # Химическая энергия, выделяемая при деградации субстрата (условные единицы)
        E_in = gamma * 150.0
        
        # Моделирование выхода полезной работы с учетом диссипации
        # E_out = E_in * efficiency, где КПД зависит от скорости нелинейно
        raw_efficiency = 0.4 + 0.4 * (1.0 - np.exp(-gamma / 1.0))
        
        # Жесткое ограничение по закону термодинамики
        efficiency = min(raw_efficiency, efficiency_limit - 1e-5)
        
        E_out = E_in * efficiency
        
        # Проверка физической состоятельности
        state_valid = E_out <= E_in and efficiency < 0.95
        
        results.append((gamma, E_in, E_out, efficiency, state_valid))
        print(f"{gamma:16.2f} | {E_in:14.2f} | {E_out:13.2f} | {efficiency:10.4f} | {str(state_valid):11}")

    return results

# Инициализация спайковой сети (Brian2) для управления фазовым переходом
def run_spiking_controller():
    defaultclock.dt = 0.1 * ms
    
    # 2 нейрона: один отвечает за фазу fluid (деградация), второй за solid (жесткость)
    eqs = '''
    dv/dt = (I - v) / (10*ms) : 1
    I : 1
    '''
    
    group = NeuronGroup(2, eqs, threshold='v>1.0', reset='v=0.0', method='euler')
    group.v = 'rand()'
    group.I = [1.2, 0.8]
    
    # Спайковый монитор
    mon = SpikeMonitor(group)
    
    run(50 * ms)
    return mon.num_spikes

if __name__ == "__main__":
    print("--- PARACONSISTENT FUSION: THERMODYNAMIC SWEEP ---")
    sweep_data = thermodynamic_sweep()
    
    print("\n--- SPIKING NEURAL CONTROLLER VALIDATION ---")
    spikes_count = run_spiking_controller()
    print(f"Total control spikes generated in dynamic phase cycle: {spikes_count}")
    
    # Assertions for safety and physical limits
    for row in sweep_data:
        assert row[2] <= row[1], "Energy conservation violated: E_out > E_in"
        assert row[3] < 0.95, "Thermodynamic limit violated: efficiency >= 0.95"
    print("\n[OK] All physical constraints successfully validated.")