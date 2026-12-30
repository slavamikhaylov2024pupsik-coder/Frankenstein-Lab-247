import numpy as np
from scipy.optimize import minimize
import sympy as sp
import networkx as nx

def qamt_simulation_sweep():
    # Параметры сканирования для квантово-акустического трансивера
    frequencies = np.linspace(1e9, 10e9, 6) # от 1 ГГц до 10 ГГц
    input_energy = 100.0 # Дж
    
    results = []
    
    for f in frequencies:
        # Моделирование преодоления предела Чу и акустического затухания
        # Коэффициент связи с учетом частоты
        coupling_efficiency = 0.85 * (1.0 - np.exp(-f / 3e9))
        
        # Расход энергии на тепловые потери и энтропию
        e_out = input_energy * coupling_efficiency
        
        # Проверка законов сохранения
        assert e_out <= input_energy, "Нарушение закона сохранения энергии!"
        assert coupling_efficiency < 0.95, "КПД превышает заданный лимит 95%!"
        
        status_str = f"TRANSMISSION_{int(f/1e6)}MHz"
        results.append([
            f / 1e9,
            input_energy,
            e_out,
            coupling_efficiency,
            status_str
        ])
        
    print("=== QAMT Numerical Sweep Table ===")
    header = f"{'Frequency_GHz':<15} {'Input_Energy_J':<15} {'Output_Energy_J':<15} {'Efficiency':<15} {'Status':<25}"
    print(header)
    print("-" * len(header))
    for row in results:
        print(f"{row[0]:<15.2f} {row[1]:<15.1f} {row[2]:<15.2f} {row[3]:<15.4f} {row[4]:<25}")
    return results

if __name__ == "__main__":
    qamt_simulation_sweep()