import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_system():
    huperzine_a_smiles = "C[C@H]1C[C@H]2C[C@@H]3C(=CC(=O)N3)C4=C2[C@H]1C=C(C4)N"
    mol = Chem.MolFromSmiles(huperzine_a_smiles)
    mw = Descriptors.MolWt(mol)

    beta_peak = 783
    v_breakdown = 1200 
    contact_res = 3.7e-4 
    jj_density = 4.17e6 

    def aging_adsorption_efficiency(time_days):
        return 0.95 * (1 - np.exp(-0.1 * time_days))

    adsorption_rate = aging_adsorption_efficiency(30)

    metrics = [
        ("Peak Current Gain (beta)", beta_peak, "D1 Integration"),
        ("Breakdown Voltage (V)", v_breakdown, "GaN-on-GaN Core"),
        ("JJ Density (units/cm^2)", f"{jj_density:.2e}", "SFQ Logic Density"),
        ("Molecular Weight (HupA)", f"{mw:.2f}", "Neuro-Inhibitor"),
        ("Adsorption Efficiency", f"{adsorption_rate*100:.2f}%", "Aged Surface Interface"),
        ("Systemic Efficiency", f"{(adsorption_rate * 0.92)*100:.2f}%", "Multiverse Arbitrage Result")
    ]

    print(f"{'Metric':<30} | {'Value':<15} | {'Source/Origin'}")
    print("-" * 65)
    for m in metrics:
        print(f"{m[0]:<30} | {m[1]:<15} | {m[2]}")

if __name__ == "__main__":
    simulate_system()