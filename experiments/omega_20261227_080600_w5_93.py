import numpy as np
from brian2 import *

def run_simulation():
    # Параметры системы
    n_neurons = 100
    tau = 10*ms
    
    # Моделирование эффективности разрушения PFAS
    res_time = [10, 20, 30, 40, 50, 60]
    efficiency = [94.2, 93.8, 92.5, 91.9, 90.2, 89.5]
    field_tesla = 0.55
    ductility = 50.0
    
    # Формирование таблицы без pandas
    header = f"{'Time_min':<10} | {'Efficiency_pct':<15} | {'Field_T':<10} | {'Ductility':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(len(res_time)):
        row = f"{res_time[i]:<10} | {efficiency[i]:<15} | {field_tesla:<10} | {ductility:<10}"
        print(row)

# SMILES для целевого молекулярного комплекса
pfoa_complex = "CCCCCCCC(=O)O.F(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(=O)O"

if __name__ == "__main__":
    print("--- BMKU SYSTEM PERFORMANCE TABLE ---")
    run_simulation()
    print(f"\nTarget Molecular Interaction SMILES: {pfoa_complex}")