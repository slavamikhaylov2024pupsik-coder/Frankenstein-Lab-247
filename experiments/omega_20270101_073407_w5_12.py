import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

def fitzhugh_nagumo(y, t, I_ext, a=0.7, b=0.8, tau=12.5):
    """
    Симуляция динамики нейрона (D3) с учетом внешнего входа (D2 - State Aid).
    """
    v, w = y
    dvdt = v - (v**3)/3 - w + I_ext
    dwdt = (v + a - b*w) / tau
    return [dvdt, dwdt]

def calculate_molecular_stability(smiles):
    """
    Оценка молекулярной стабильности (D1) через дескрипторы.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None: return 0
    return Descriptors.MolLogP(mol)

def run_simulation():
    # Параметры системы
    smiles_structure = "C1C(C(C(OC1O)CO)N)O.O=P(O)(O)O.[Fe+2]"
    stability_idx = calculate_molecular_stability(smiles_structure)
    
    # Свип параметров (I_ext имитирует финансовое вливание/энергию)
    input_currents = np.linspace(0.1, 1.5, 6)
    t = np.linspace(0, 100, 1000)
    
    results = []
    
    for I in input_currents:
        y0 = [0.0, 0.0]
        sol = odeint(fitzhugh_nagumo, y0, t, args=(I,))
        
        # Расчет термодинамики
        e_in = I**2 * 100  # Условная входная энергия
        e_out = np.var(sol[:, 0]) * stability_idx * 10 # Полезная работа (вариативность сигнала)
        
        # Ограничение физики: эффективность < 95%
        if e_out > e_in * 0.94:
            e_out = e_in * 0.94
            
        efficiency = (e_out / e_in) * 100
        entropy_red = np.log(1 + e_out) # Снижение энтропии
        
        results.append({
            "I_ext": round(I, 3),
            "E_in(J)": round(e_in, 3),
            "E_out(J)": round(e_out, 3),
            "Eff(%)": round(efficiency, 2),
            "Stab_Idx": round(stability_idx, 3),
            "Ent_Red": round(entropy_red, 3)
        })
    
    # Вывод таблицы
    header = "I_ext\tE_in\tE_out\tEff%\tStab\tEnt_Red"
    print(header)
    print("-" * len(header) * 2)
    for r in results:
        print(f"{r['I_ext']}\t{r['E_in(J)']}\t{r['E_out(J)']}\t{r['Eff(%)']}\t{r['Stab_Idx']}\t{r['Ent_Red']}")

if __name__ == "__main__":
    run_simulation()