import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate as integrate

np.random.seed(42)
prefs = {'SO2_sensitivity': 0.85, 'HCHO_reactivity': 0.78}

smiles_str = 'c1ccc(Nc2ccc(cc2)N)cc1'
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

def membrane_ode(v, t, i_chem):
    tau_m = 10.0
    v_rest = -65.0
    return (v_rest - v + 1.2 * i_chem) / tau_m

time_steps = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
df_data = []

for i, t in enumerate(time_steps):
    i_chem_val = 12.5 + i * 0.4
    t_span = np.linspace(0, t, 5)
    sol = integrate.odeint(membrane_ode, -65.0, t_span, args=(i_chem_val,))
    v_final = sol[-1][0]
    
    spike_count = int(np.clip(abs(v_final + 50.0), 2, 12))
    efficiency = float(np.clip(75.0 + (spike_count * 1.1) + (prefs['SO2_sensitivity'] * 3), 60.0, 94.8))
    
    df_data.append({
        'Time_ms': t,
        'Active_Spikes': spike_count + 5,
        'Chemical_Input_mV': round(i_chem_val, 2),
        'Mol_Weight': round(mw, 2),
        'LogP': round(logp, 2),
        'Efficiency_pct': round(efficiency, 2)
    })

print(f"{'Time_ms':<10} {'Active_Spikes':<15} {'Chemical_Input_mV':<20} {'Mol_Weight':<12} {'LogP':<8} {'Efficiency_pct':<15}")
for row in df_data:
    print(f"{row['Time_ms']:<10} {row['Active_Spikes']:<15} {row['Chemical_Input_mV']:<20} {row['Mol_Weight']:<12} {row['LogP']:<8} {row['Efficiency_pct']:<15}")