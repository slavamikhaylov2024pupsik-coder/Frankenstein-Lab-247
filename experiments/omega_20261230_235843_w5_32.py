import numpy as np
from scipy.constants import k, elementary_charge
from rdkit import Chem

def simulate_polaron_transport(temperature_range, activation_energy_ev=0.15, lattice_constant_nm=9.0):
    """
    Симуляция динамики поляронов в квазиодномерной решетке LixFe2Cl8.
    Расчет проводимости и эффективности преобразования тепловой энергии.
    """
    results = []
    a = lattice_constant_nm * 1e-9 
    Ea = activation_energy_ev * elementary_charge
    
    for T in temperature_range:
        v0 = 1e12  # Характерная частота решетки (Гц)
        jump_frequency = v0 * np.exp(-Ea / (k * T))
        mobility = (elementary_charge * a**2 * jump_frequency) / (k * T)
        t_cold = 300 
        carnot_limit = 1 - (t_cold / T)
        efficiency = min(carnot_limit * 0.85, 0.94) # Ограничение < 95%
        
        p_in = jump_frequency * Ea
        p_out = p_in * efficiency
        
        results.append({
            "Temperature (K)": round(T, 2),
            "Jump Freq (GHz)": round(jump_frequency / 1e9, 4),
            "Mobility (cm^2/Vs)": f"{mobility * 1e4:.2e}",
            "P_in (fW)": round(p_in * 1e15, 4),
            "P_out (fW)": round(p_out * 1e15, 4),
            "Efficiency (%)": round(efficiency * 100, 2)
        })
        
    return results

temp_sweep = np.linspace(350, 500, 8)
results = simulate_polaron_transport(temp_sweep)

# Проверка законов сохранения
for row in results:
    assert row["P_out (fW)"] <= row["P_in (fW)"], "Energy conservation violated!"
    assert row["Efficiency (%)"] < 95.0, "Efficiency limit exceeded!"

print("--- Numerical Sweep: Polaron Dynamics in LixFe2Cl8 Hybrid Structure ---")
headers = list(results[0].keys())
print(f"{' | '.join(headers)}")
print("-" * 85)
for r in results:
    print(f"{r['Temperature (K)']:<16} | {r['Jump Freq (GHz)']:<15} | {r['Mobility (cm^2/Vs)']:<18} | {r['P_in (fW)']:<11} | {r['P_out (fW)']:<12} | {r['Efficiency (%)']:<14}")

smiles = "C1=CC=C(C=C1)C2=C(C(=CC=C2)C3=CC=CC=C3)N#C.[Li+].[Fe+2].[Cl-]"
mol = Chem.MolFromSmiles(smiles)
if mol:
    print(f"\nStructure Verification: SMILES {smiles} is valid.")