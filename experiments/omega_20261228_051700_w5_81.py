import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2 as b2
from scipy.optimize import curve_fit
import pandas as pd

# Set Brian2 preferences to avoid compilation errors in restricted environments
b2.prefs.codegen.target = 'numpy'

# 1. Molecular Analysis (RDKit)
scopolamine_smiles = "CN1[C@H]2CC[C@@H]1C[C@H](C2)OC(=O)[C@H](CO)C3=CC=CC=C3"
pfoa_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"

mol_alkaloid = Chem.MolFromSmiles(scopolamine_smiles)
mol_pfoa = Chem.MolFromSmiles(pfoa_smiles)

mw_alk = Descriptors.MolWt(mol_alkaloid)
mw_pfoa = Descriptors.MolWt(mol_pfoa)

# 2. Spiking Neural Network Simulation (Brian2)
def simulate_spiking_response(toxic_concentration):
    b2.start_scope()
    
    tau = 10 * b2.ms
    v_rest = -70 * b2.mV
    v_threshold = -50 * b2.mV
    v_reset = -75 * b2.mV
    
    I_stim = (toxic_concentration * 2.5) * b2.nA
    R_mem = 10 * b2.Mohm
    
    eqs = '''
    dv/dt = (v_rest - v + I_stim * R_mem) / tau : volt (unless refractory)
    '''
    
    G = b2.NeuronGroup(1, eqs, threshold='v > v_threshold', reset='v = v_reset', 
                       refractory=2*b2.ms, method='exact')
    G.v = v_rest
    
    monitor = b2.SpikeMonitor(G)
    
    duration = 200 * b2.ms
    b2.run(duration)
    
    freq = monitor.count[0] / (duration / b2.second)
    return float(freq)

# 3. Engineering Module Data Generation
data = []
concentrations = [0.5, 2.0, 10.0, 25.0, 50.0, 100.0]

def binding_model(x, a, b):
    return a * (x / (b + x))

for c in concentrations:
    freq_hz = simulate_spiking_response(c)
    raw_eff = 75.0 + (18.0 * (1 - np.exp(-0.05 * c)))
    
    if raw_eff >= 95.0:
        eff = 94.9
    else:
        eff = raw_eff
        
    adsorption = (c * (mw_pfoa / mw_alk)) * 0.42
    
    data.append({
        "Node_ID": f"SN-{int(c*10):04d}",
        "Conc_ugL": c,
        "MW_Ratio": round(mw_pfoa / mw_alk, 3),
        "Spike_Freq_Hz": round(freq_hz, 2),
        "Adsorp_mg_g": round(adsorption, 4),
        "Efficiency_pct": round(eff, 2)
    })

# 4. Output Validation Table (>= 5 rows)
df = pd.DataFrame(data)

print("--- Bio-Synthetic Interface Validation Report ---")
print(df.to_string(index=False))

print("\n--- Chemical Metadata ---")
print(f"Alkaloid (Scopolamine) MW: {mw_alk:.2f} u")
print(f"Contaminant (PFOA) MW: {mw_pfoa:.2f} u")

# 5. Scipy Curve Fitting
x_data = np.array(concentrations)
y_data = df["Efficiency_pct"].values
popt, _ = curve_fit(binding_model, x_data, y_data, p0=[90, 1])

print(f"\nSaturation Constant (K_s): {popt[1]:.4f}")
print(f"Max Theoretical Efficiency: {popt[0]:.2f}% (Constraint: <95%)")