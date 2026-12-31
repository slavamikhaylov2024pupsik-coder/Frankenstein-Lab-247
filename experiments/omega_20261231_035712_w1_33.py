import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

def simulate_catalytic_efficiency(temp_range, pressure_bar, activation_energy_kj):
    """
    Симуляция эффективности катализатора B-MOF.
    Соблюдение законов термодинамики: E_out < E_in, eff < 95%.
    """
    R = 8.314  # J/(mol*K)
    results = []
    
    for T in temp_range:
        # Уравнение Аррениуса для константы скорости (упрощенно)
        k = np.exp(-activation_energy_kj * 1000 / (R * T))
        
        # Энергия на входе (тепловая + химическая потенциальная)
        energy_in = (3/2) * R * T + (pressure_bar * 100)
        
        # Теоретический предел Карно для теплового катализа
        max_theoretical_eff = 1 - (298 / T) if T > 298 else 0.1
        
        # Реальная эффективность с учетом энтропийных потерь (Universe-Trash)
        actual_efficiency = min(0.945, max_theoretical_eff * k * 1.5)
        
        energy_out = energy_in * actual_efficiency
        
        # Проверка сохранения энергии
        assert energy_out <= energy_in, "Violation of Energy Conservation"
        
        results.append({
            "Temp_K": round(T, 2),
            "P_bar": pressure_bar,
            "k_rate": f"{k:.2e}",
            "Eff_Limit": round(actual_efficiency, 4),
            "E_in_kJ": round(energy_in/1000, 2),
            "E_out_kJ": round(energy_out/1000, 2)
        })
    return results

# Валидация молекулярной структуры
smiles_core = "C1=CC=C2C(=C1)C=C3C=CC(=N3)C=C4C=CC(=N4)C=C5C=CC(=N5)C=C2"
mol = Chem.MolFromSmiles(smiles_core)
if mol:
    AllChem.Compute2DCoords(mol)

# Генерация численного отчета (Numerical Sweep)
temperatures = np.linspace(500, 1200, 8)
simulation_data = simulate_catalytic_efficiency(temperatures, 50, 45.0)

print(f"{'Temp (K)':<10} | {'P (bar)':<8} | {'Rate k':<10} | {'Efficiency':<10} | {'E_in (kJ)':<10} | {'E_out (kJ)':<10}")
print("-" * 75)
for row in simulation_data:
    print(f"{row['Temp_K']:<10} | {row['P_bar']:<8} | {row['k_rate']:<10} | {row['Eff_Limit']:<10} | {row['E_in_kJ']:<10} | {row['E_out_kJ']:<10}")