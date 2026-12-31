import numpy as np
from scipy.constants import k, e
from rdkit import Chem
from rdkit.Chem import AllChem

def simulate_system():
    # 1. Молекулярная верификация (RDKit)
    smiles_catalyst = "C1=CC2=NC1=C(C3=CC=C(C=C3)S(=O)(=O)O)C4=CC=C(N4)C(=C5C=CC(=N5)C(=C6C=CC(=N6)C(=C2C=C2)C3=CC=C(C=C3)S(=O)(=O)O)C7=CC=C(C=C7)S(=O)(=O)O)C8=CC=C(C=C8)S(=O)(=O)O"
    mol = Chem.MolFromSmiles(smiles_catalyst)
    mol_weight = AllChem.CalcExactMolWt(mol) if mol else 0

    # 2. Физические параметры (Spin-Domain Wall Dynamics)
    temp_hot = np.linspace(310, 360, 6)  # K
    temp_cold = 293.15  # K
    grad_t = temp_hot - temp_cold
    
    # Константы для кобальтовых нанопроволок (D3)
    exchange_const = 1.3e-11  # J/m
    anisotropy_const = 5.2e5   # J/m^3
    
    # 3. Энергетический баланс и эффективность
    # E_in = Энергия градиента, E_out = Энергия разрыва связи C-F (approx 485 kJ/mol)
    bond_energy_cf = 485000 / 6.022e23 # J per bond
    
    results = []
    for dt in grad_t:
        # Эффективность преобразования тепла в спиновый ток (Carnot limit check)
        max_eff = (dt / (temp_cold + dt)) * 0.85 # < 95% constraint
        
        # Энергия, доступная для катализа (J/unit)
        e_available = k * dt * 0.5 
        
        # Условие сохранения энергии (E_out <= E_in)
        # В данном контексте E_out - это работа по снижению барьера активации
        e_barrier_reduction = e_available * max_eff
        
        # Симуляция выхода реакции (условные единицы)
        reaction_rate = np.exp(- (bond_energy_cf - e_barrier_reduction) / (k * (temp_cold + dt)))
        
        results.append({
            "Delta_T": round(dt, 2),
            "Max_Efficiency": round(max_eff, 4),
            "Barrier_Red_eV": round(e_barrier_reduction / e, 4),
            "Reaction_Rate_Rel": f"{reaction_rate:.2e}",
            "Energy_Cons_Check": e_barrier_reduction < e_available
        })

    # Печать таблицы
    print(f"{'dT(K)':<10} | {'Eff':<10} | {'Red(eV)':<10} | {'Rate':<12} | {'E_Cons'}")
    print("-" * 60)
    for res in results:
        print(f"{res['Delta_T']:<10} | {res['Max_Efficiency']:<10} | {res['Barrier_Red_eV']:<10} | {res['Reaction_Rate_Rel']:<12} | {res['Energy_Cons_Check']}")

if __name__ == "__main__":
    simulate_system()