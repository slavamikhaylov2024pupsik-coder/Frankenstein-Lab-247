import numpy as np
from rdkit import Chem
from scipy.constants import h, c, k

def simulate_breakdown():
    # Исходные данные
    pfoa_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
    mol = Chem.MolFromSmiles(pfoa_smiles)
    num_cf_bonds = pfoa_smiles.count('F')
    
    # Энергия связи C-F (примерно 485 кДж/моль)
    E_cf_bond = 485000 / 6.022e23 # Джоули на одну связь
    
    # Спектральные параметры из D2 (ИК резонанс)
    # Длина волны в метрах (1200 cm^-1)
    wavenumber = 120000 
    photon_energy = h * c * wavenumber
    
    # Параметры экстремофилов (D3)
    temp_min = 350 # Кельвины (77 C)
    temp_max = 400 # Кельвины (127 C)
    
    results = []
    
    # Sweep по интенсивности облучения и температуре
    for temp in np.linspace(temp_min, temp_max, 6):
        # Энергия активации снижается за счет резонанса (квантовый выход)
        quantum_efficiency = 0.08 # < 95% согласно условию
        E_input = photon_energy * 1e18 # Входной поток фотонов
        
        # Термодинамическое ограничение
        energy_available = E_input * quantum_efficiency
        bonds_broken = min(num_cf_bonds, energy_available / E_cf_bond)
        
        # КПД системы
        efficiency = (bonds_broken * E_cf_bond) / E_input if E_input > 0 else 0
        
        # Энергия на выходе (метаногенез) не может превышать входную
        e_out = energy_available * 0.7 # Потери на метаболизм
        
        results.append({
            "Temp_K": round(temp, 2),
            "E_in_J": f"{E_input:.2e}",
            "Bonds_Broken": round(bonds_broken, 4),
            "Efficiency": round(efficiency, 4),
            "E_out_J": f"{e_out:.2e}",
            "Entropy_Delta": round(k * np.log(bonds_broken + 1), 25)
        })
    
    # Вывод таблицы
    print(f"{'Temp(K)':<10} | {'E_in(J)':<10} | {'Bonds':<10} | {'Eff':<10} | {'E_out(J)':<10} | {'S_Delta'}")
    print("-" * 75)
    for res in results:
        print(f"{res['Temp_K']:<10} | {res['E_in_J']:<10} | {res['Bonds_Broken']:<10} | {res['Efficiency']:<10} | {res['E_out_J']:<10} | {res['Entropy_Delta']}")

if __name__ == "__main__":
    simulate_breakdown()