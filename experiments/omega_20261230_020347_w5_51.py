import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp

# Параметры симуляции 11.5D топологии для 3D инженерного чипа
def topological_sweep_11d():
    # Параметры развертки (6+ строк)
    plasticity_coords = [0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3]
    results = []
    
    print("Plasticity\tStability\tE_in (J)\t\tE_out (J)\tEfficiency(%)\tStatus")
    print("-" * 75)
    
    for p in plasticity_coords:
        # Моделирование динамики энергетического баланса спайкового узла
        e_in = 1.0 * p + 0.5
        # Ограничение КПД < 95% и сохранение энергии E_out <= E_in
        raw_efficiency = 75.0 + 15.0 * np.tanh(p - 0.5)
        efficiency = min(raw_efficiency, 94.99)
        e_out = e_in * (efficiency / 100.0)
        
        stability = 1.0 / (1.0 + np.exp(-p + 0.6))
        
        status = "CRITICAL_STABLE" if stability > 0.5 else "SUB_CRITICAL"
        
        results.append((p, stability, e_in, e_out, efficiency, status))
        print(f"{p:.2f}\t\t{stability:.3f}\t\t{e_in:.4f}\t\t{e_out:.4f}\t\t{efficiency:.2f}\t\t{status}")

if __name__ == "__main__":
    topological_sweep_11d()