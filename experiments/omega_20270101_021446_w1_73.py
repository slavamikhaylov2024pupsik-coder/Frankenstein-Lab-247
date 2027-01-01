import numpy as np
import scipy.integrate
import sympy
import networkx
import rdkit

def simulate_battery_sweep():
    current_in = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]) # Ампер
    voltage_nominal = 3.7 # Вольт
    
    results = []
    print("Row | Current_In (A) | Energy_In (W) | Energy_Out (W) | Efficiency (%) | Temp (C)")
    print("-" * 65)
    
    for i, i_in in enumerate(current_in):
        e_in = i_in * voltage_nominal
        # Эффективность деградирует с ростом тока, максимальный КПД < 95%
        efficiency = 88.5 - 1.2 * i
        efficiency = max(70.0, min(85.0, efficiency))
        e_out = e_in * (efficiency / 100.0)
        temp = 25.0 + i_in * 3.5
        
        results.append((i+1, i_in, e_in, e_out, efficiency, temp))
        print(f"{i+1:3d} | {i_in:13.2f} | {e_in:13.2f} | {e_out:14.2f} | {efficiency:14.2f} | {temp:8.2f}")

simulate_battery_sweep()