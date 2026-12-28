import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_system():
    # 1. Молекулярный анализ топлива (PFOA - типичный ПФАС из D1)
    pfoa_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
    mol = Chem.MolFromSmiles(pfoa_smiles)
    mol_weight = Descriptors.MolWt(mol)
    
    # Энергия связи C-F ~ 485 кДж/моль. В PFOA 15 таких связей.
    bond_energy_kj_mol = 485 * 15 
    
    # 2. Модель параконсистентного цикла: Распад (D) vs Регенерация (R)
    # Состояние x = [Масса структуры, Запас энергии, Жесткость]
    def system_dynamics(x, t, efficiency, feed_rate):
        M, E, S = x
        # Скорость деградации (питания) зависит от нагрузки (S)
        dM_dt = -0.05 * S * M + feed_rate * (1 - M/100)
        # Генерация энергии из распада связей
        dE_dt = 0.01 * (0.05 * S * M) * bond_energy_kj_mol * efficiency - 0.1 * S
        # Жесткость (S) растет при наличии энергии (джемминг) и падает при износе
        dS_dt = 0.2 * E * (1 - S) - 0.1 * S
        return [dM_dt, dE_dt, dS_dt]

    t = np.linspace(0, 100, 100)
    # Начальные условия: масса 100%, энергия 10 ед, жесткость 0.1
    x0 = [100, 10.0, 0.1]
    
    # Параметры (эффективность < 95% согласно ТЗ)
    eff = 0.64  # 64% эффективность конверсии C-F в АТФ/механику
    feed = 2.5  # Поток микропластика из среды
    
    sol = odeint(system_dynamics, x0, t, args=(eff, feed))
    
    # Формирование итоговой таблицы
    print(f"{'Time':<10} | {'Mass (%)':<12} | {'Energy (kJ)':<12} | {'Stiffness':<10} | {'Degrad. Rate':<12} | {'Stability'}")
    print("-" * 80)
    
    indices = [0, 20, 40, 60, 80, 99]
    for i in indices:
        m, e, s = sol[i]
        deg_rate = 0.05 * s * m
        stability = "STABLE" if (m > 20 and e > 0) else "FAIL"
        print(f"{t[i]:<10.1f} | {m:<12.2f} | {e:<12.2f} | {s:<10.2f} | {deg_rate:<12.3f} | {stability}")

if __name__ == "__main__":
    print("Simulating Paraconsistent Fusion: Rigid/Fluid Degradation Engine\n")
    simulate_system()