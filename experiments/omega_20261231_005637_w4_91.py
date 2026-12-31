import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
import scipy.constants as const

def simulate_system():
    # 1. Молекулярное моделирование (Conductive Heat-Resistant Polymer)
    smiles = "C1=CC=C(C=C1)NC2=CC=C(C=C2)S(=O)(=O)O"
    mol = Chem.MolFromSmiles(smiles)
    mol_weight = AllChem.CalcExactMolWt(mol)

    # 2. Физика сбора энергии (RF Energy Harvesting - D2)
    # Частоты из статьи: 927 kHz и 864 kHz
    frequencies = np.array([864e3, 927e3]) 
    angles = np.linspace(0, 90, 6) # Углы падения
    
    # Эффективность зависит от угла (пик на 45 градусах для углов зданий)
    def calculate_efficiency(angle):
        base_eff = 0.15 * np.sin(np.radians(angle * 2)) # Пик на 45
        return min(base_eff, 0.94) # Ограничение 94%

    # 3. Спайковая нейронная архитектура (Упрощенная модель LIF)
    # Энергия активации нейрона зависит от собранного RF
    threshold = 0.5 # Volts
    membrane_v = 0.0
    
    results = []
    
    for ang in angles:
        eff = calculate_efficiency(ang)
        p_in = 1.0 # Условная входная мощность (W)
        p_out = p_in * eff # E_out <= E_in
        
        # Эмуляция спайка: если напряжение выше порога
        spike = 1 if p_out > threshold else 0
        
        # Эффект Маллинза (анизотропная деградация):
        # Прочность падает с каждым циклом нагрузки (упрощенно от угла)
        degradation = 1.0 - (0.05 * (ang/90)) 
        
        results.append({
            "Angle_deg": ang,
            "RF_Freq_kHz": frequencies[1]/1e3,
            "Efficiency": round(eff, 4),
            "P_out_W": round(p_out, 4),
            "Spike_Event": spike,
            "Material_Health": round(degradation, 4)
        })

    # Вывод таблицы
    print(f"{'Angle':<10} | {'Freq(kHz)':<10} | {'Eff':<10} | {'P_out(W)':<10} | {'Spike':<8} | {'Health':<10}")
    print("-" * 75)
    for res in results:
        print(f"{res['Angle_deg']:<10.1f} | {res['RF_Freq_kHz']:<10.1f} | {res['Efficiency']:<10.4f} | {res['P_out_W']:<10.4f} | {res['Spike_Event']:<8} | {res['Material_Health']:<10.4f}")

    # Валидация RDKit
    if mol:
        print(f"\nMolecular Validation: {smiles} is valid. MW: {mol_weight:.2f}")

if __name__ == "__main__":
    simulate_system()