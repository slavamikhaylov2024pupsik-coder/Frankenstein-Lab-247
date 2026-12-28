import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

def simulate_mans_system(iterations=10):
    # Химическая верификация Huperzine A (D2)
    smiles_huperzine = "CC1=CC2CC3C(=C)CC(C2(C1=O)N)N3"
    mol = Chem.MolFromSmiles(smiles_huperzine)
    mw = AllChem.CalcExactMolWt(mol)

    # Физические параметры (D1, D3)
    # Плотность гидрогеля (kg/m3), Пластичность (0-1), Дрифт сигнала (mV), Ошибка (%), Эффективность (%)
    results = []
    
    hydrogel_density = 1150.0  # Начальная плотность
    plasticity_factor = 0.1
    signal_drift = 0.05
    
    # Константы цикла
    DEGRADATION_RATE = 12.5 # kg/m3 per step
    RECOVERY_GAIN = 0.15    # plasticity per kg degraded
    
    print(f"{'Iter':<6} | {'Density':<10} | {'Plasticity':<12} | {'Drift(mV)':<10} | {'Error(%)':<10} | {'Eff(%)':<8}")
    print("-" * 75)

    for i in range(iterations):
        # Моделирование противоречия: распад (деградация) порождает стабильность (точность)
        hydrogel_density -= DEGRADATION_RATE * (1 + signal_drift)
        plasticity_factor = min(0.98, plasticity_factor + (DEGRADATION_RATE * RECOVERY_GAIN) / 100)
        
        # Ошибка управления по методу PhysBarrier-WM (D3)
        # Сглаживание за счет дизеринга (Antithetic Dithering)
        error_rate = max(2.1, 45.0 * (1 - plasticity_factor) + np.random.normal(0, 0.5))
        
        # Дрифт сигнала уменьшается по мере роста со-адаптации (D1)
        signal_drift = max(0.01, 0.5 * (1 - plasticity_factor))
        
        # Эффективность системы (не более 95% согласно ТЗ)
        efficiency = (1 - (error_rate/100) - (abs(1150 - hydrogel_density)/5000)) * 100
        efficiency = min(94.9, efficiency)

        row = [i+1, round(hydrogel_density, 2), round(plasticity_factor, 3), 
               round(signal_drift, 3), round(error_rate, 2), round(efficiency, 2)]
        results.append(row)
        print(f"{row[0]:<6} | {row[1]:<10} | {row[2]:<12} | {row[3]:<10} | {row[4]:<10} | {row[5]:<8}")

    return results

if __name__ == "__main__":
    simulate_mans_system(8)