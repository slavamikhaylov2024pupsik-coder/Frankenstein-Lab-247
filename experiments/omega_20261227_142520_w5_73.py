import numpy as np
from rdkit import Chem

def simulate_entropic_stability(cycles=10):
    # Параметры: k_deg (деградация), k_rec (регенерация через фазовый переход)
    # Эффективность (efficiency) = 1 - (структурные_повреждения / входная_энергия)
    data = []
    damage = 0.5
    
    # Заголовок таблицы
    header = ["Cycle", "Deg_Rate", "Rec_Rate", "Accumulated_Damage", "Efficiency_%"]
    print(f"{header[0]:<8} | {header[1]:<10} | {header[2]:<10} | {header[3]:<20} | {header[4]:<12}")
    print("-" * 75)
    
    for i in range(cycles):
        k_deg = 0.12 * (1 + i * 0.05)
        k_rec = 0.08 * (1 + i * 0.02)
        efficiency = 1.0 - (damage / (1.0 + k_rec))
        damage += (k_deg - k_rec)
        
        # Ограничение эффективности < 95%
        eff_val = min(round(efficiency * 100, 2), 94.99)
        
        row = [i, round(k_deg, 3), round(k_rec, 3), round(damage, 3), eff_val]
        data.append(row)
        print(f"{row[0]:<8} | {row[1]:<10} | {row[2]:<10} | {row[3]:<20} | {row[4]:<12}")

# Молекулярная репрезентация (SMILES для CuInSe2)
smiles = "[Cu].[In].[Se].[Se]"
mol = Chem.MolFromSmiles(smiles)

if __name__ == "__main__":
    simulate_entropic_stability()