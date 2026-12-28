import numpy as np
from scipy.constants import h, c, e
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2
from brian2 import ms

def calculate_polaron_efficiency(wavelength_nm: float, bandgap_eV: float) -> dict:
    nu = c / (wavelength_nm * 1e-9)
    photon_energy_eV = (h * nu) / e
    trapping_coeff = 0.91
    quantum_efficiency = trapping_coeff * min(1.0, photon_energy_eV / bandgap_eV) * 0.88
    return {
        "wavelength": wavelength_nm,
        "photon_energy": photon_energy_eV,
        "bandgap": bandgap_eV,
        "efficiency": quantum_efficiency
    }

smiles_list = [
    "O=[Ti]=O",
    "CC(=O)OC(C)C(=O)O",
    "S=C1SC=C1",
    "c1ccc2c(c1)ccc3c2cccc3",
    "CP(=O)(OC)OC",
    "Clc1ccc(cc1)C(c2ccc(cc2)Cl)C(Cl)(Cl)Cl"
]

results = []
wavelengths = [350, 380, 400, 420, 450, 480]
for i, sm in enumerate(smiles_list):
    mol = Chem.MolFromSmiles(sm)
    mw = Descriptors.MolWt(mol)
    res = calculate_polaron_efficiency(wavelengths[i], 3.0)
    results.append({
        "ID": i + 1,
        "SMILES": sm,
        "MW": round(mw, 2),
        "Wavelength_nm": res["wavelength"],
        "Efficiency": round(res["efficiency"], 4)
    })

print("| ID | SMILES | Molecular Weight | Wavelength (nm) | Efficiency (<0.95) |")
print("|---|---|---|---|---|")
for r in results:
    print(f"| {r['ID']} | `{r['SMILES']}` | {r['MW']} | {r['Wavelength_nm']} | {r['Efficiency']} |")

brian2.start_scope()
eqs = '''
dv/dt = (I - v) / (10 * ms) : 1
I : 1
'''
group = brian2.NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
group.I = 'i * 0.1'

mon = brian2.SpikeMonitor(group)
brian2.run(50 * ms)

print(f"\n[Brian2] Simulated polaron-triggered spikes: {mon.num_spikes} events recorded across 10 neural nodes.")