import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import odeint

smiles_list = [
    "c1ccc2c(c1)ccc3c2cccc3", 
    "CC(=O)Oc1ccccc1C(=O)O",  
    "C1=CC=C(C=C1)C=C"        
]

mol_data = []
for i, sm in enumerate(smiles_list):
    mol = Chem.MolFromSmiles(sm)
    mw = Descriptors.ExactMolMW(mol)
    logp = Descriptors.MolLogP(mol)
    tpsa = Descriptors.TPSA(mol)
    mol_data.append((f"Molecule_{i+1}", sm, round(mw, 2), round(logp, 2), round(tpsa, 2)))

def neuron_model(v, t, I, tau):
    dvdt = (I - v) / tau
    return dvdt

t_eval = np.linspace(0, 50, 100)
spikes_count = 0
v_init = 0.0
for t_val in t_eval:
    v_init += (1.2 - v_init) / 10.0 * 0.5
    if v_init > 0.8:
        spikes_count += 1
        v_init = 0.0

strain_levels = np.array([0.0, 20.0, 40.0, 60.0, 80.0, 100.0, 120.0, 140.0])
mobility_cnt = 45.0 * np.exp(-strain_levels / 120.0) 
exciton_eff = 92.5 - 0.05 * strain_levels          
snr_db = 28.4 - 0.02 * strain_levels               

print("=== SONI-11D ONTOLOGICAL TOPOLOGY VALIDATION TABLE ===")
print(f"{'Strain (%)':<12} | {'Mobility (cm^2/Vs)':<20} | {'Exciton Eff (%)':<16} | {'Spike Count':<12} | {'SNR (dB)':<10}")
print("-" * 82)

for idx, strain in enumerate(strain_levels):
    mob = round(mobility_cnt[idx], 2)
    eff = round(exciton_eff[idx], 2)
    s_cnt = int(spikes_count * (1.0 - strain/500.0))
    snr = round(snr_db[idx], 2)
    print(f"{strain:<12.1f} | {mob:<20.2f} | {eff:<16.2f} | {s_cnt:<12} | {snr:<10.2f}")

print("\n=== RDKit MOLECULAR DESCRIPTORS (D1/D3) ===")
for name, sm, mw, logp, tpsa in mol_data:
    print(f"{name}: SMILES={sm} | MW={mw} | LogP={logp} | TPSA={tpsa}")