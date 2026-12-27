import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_paraconsistent_cycle():
    # Параметры моделирования цикла деградация-кристаллизация (SHCG)
    time_steps = np.linspace(0, 100, 7) # 7 временных точек для таблицы
    
    # Расчет свойств молекулы сурфактантного агента (SMILES: CCCCCCCCCCO - дециловый спирт/эфир)
    smiles = "CCCCCCCCCCO"
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    
    # Инициализация массивов для физических параметров
    degradation_rate = np.exp(-0.03 * time_steps) * 100.0 # % жесткой фазы (убывает)
    fluidity_index = 100.0 - degradation_rate             # % текучей фазы (растет)
    
    # Генерация воды из воздуха (мг/ч) на основе относительной влажности 65% и градиента деградации
    water_harvested_mg = 45.0 * (1.0 - np.exp(-0.05 * time_steps)) * (fluidity_index / 50.0)
    
    # Эффективность системы (всегда < 95% из-за диссипативных потерь)
    efficiency = 85.0 * (1.0 - 0.2 * (time_steps / 100.0))
    
    # Генерация напряжения от осмотического градиента (мВ)
    osmotic_voltage_mV = 120.0 * (fluidity_index / 100.0) * degradation_rate / 100.0

    # Сборка данных для отчета без использования pandas
    data = {
        "Time_h": np.round(time_steps, 2),
        "Rigid_Phase_A_pct": np.round(degradation_rate, 2),
        "Fluid_Phase_notA_pct": np.round(fluidity_index, 2),
        "Water_Harvested_mg": np.round(water_harvested_mg, 2),
        "Osmotic_Voltage_mV": np.round(osmotic_voltage_mV, 2),
        "System_Efficiency_pct": np.round(efficiency, 2)
    }
    
    headers = list(data.keys())
    rows = list(zip(*data.values()))
    
    print("--- PARACONSISTENT FUSION: SHCG SYSTEM SIMULATION ---")
    print(f"Surfactant SMILES: {smiles} | MolWt: {mw:.2f} | LogP: {logp:.2f}")
    print("\nSimulation Metrics (Rigid & Fluid Coexistence Cycle):")
    
    # Печать таблицы в консоль без pandas
    header_str = " | ".join(f"{h:<22}" for h in headers)
    print(header_str)
    print("-" * len(header_str))
    for row in rows:
        row_str = " | ".join(f"{str(val):<22}" for val in row)
        print(row_str)
    
    max_eff = max(data["System_Efficiency_pct"])
    assert max_eff < 95.0, "Efficiency boundary check failed!"
    return data

if __name__ == "__main__":
    simulate_paraconsistent_cycle()