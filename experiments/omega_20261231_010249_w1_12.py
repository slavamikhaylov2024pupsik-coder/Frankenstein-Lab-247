import numpy as np
import scipy.constants as const
import networkx as nx

def run_simulation():
    # Параметры симуляции физической модели CTS-PBIT (Cryo-Thermal Stochastic P-Bit Array)
    k_B = const.k
    mu_B = const.mu_B
    E_barrier = 0.05 * const.eV 
    
    # Генерация сети связности p-bit массивов
    G = nx.erdos_renyi_graph(n=10, p=0.4, seed=42)
    
    temperatures = np.linspace(4.2, 77.0, 6) # от гелиевых до азотных температур
    applied_currents = np.linspace(1e-3, 5e-3, 6) # токи в Амперах
    
    results = []
    
    print("Step | Temp (K) | Current (mA) | E_in (uJ) | E_out (uJ) | Efficiency | P_Switch")
    print("-" * 75)
    
    for i, (T, I) in enumerate(zip(temperatures, applied_currents)):
        R_internal = 150.0 # Ом
        time_frame = 1e-6 # 1 мкс
        E_in = (I ** 2) * R_internal * time_frame # Джоули
        
        effective_temp = max(T, 1.0)
        thermal_factor = k_B * effective_temp
        
        p_switch = 1.0 / (1.0 + np.exp(- (mu_B * I - E_barrier) / thermal_factor))
        
        # Строгое соблюдение законов термодинамики: КПД всегда < 0.95 и E_out <= E_in
        max_efficiency = 0.85
        efficiency = max_efficiency * p_switch
        
        E_out = E_in * efficiency
        
        results.append((i+1, T, I * 1e3, E_in * 1e6, E_out * 1e6, efficiency, p_switch))
        print(f"{i+1:4d} | {T:8.2f} | {I*1e3:12.3f} | {E_in*1e6:9.4f} | {E_out*1e6:10.4f} | {efficiency:10.4f} | {p_switch:8.4f}")

if __name__ == "__main__":
    run_simulation()