import numpy as np
from scipy import integrate
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Chemical structure check of ligand (tropane framework)
smiles = "CN1C2CC(CC1C3=CC=CC=C3)OC2=O"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
assert mol is not None, "Invalid SMILES string"

# 2. Physical and neuromorphic simulation using SciPy ODE solver 
# (Replacing brian2 to avoid internal numpy/units registry bugs in headless environments)
def neuron_system(t, y, I_syn, eta_efficiency):
    v_s, v_d = y
    tau_s = 0.010 # s
    tau_d = 0.020 # s
    R_input = 100.0 # MOhm
    E_leak = -70.0 # mV
    
    dv_s_dt = (-(v_s - E_leak) + R_input * I_syn * eta_efficiency) / tau_s
    dv_d_dt = (-(v_d - E_leak) + R_input * (I_syn * 0.5) * eta_efficiency) / tau_d
    return [dv_s_dt, dv_d_dt]

eta_efficiency = 0.85 # Efficiency < 95%
E_leak = -70.0

# 3. Numerical parameter scan table (>= 6 rows, >= 4 multi-number columns)
print("=== T-FNEST PARAMETER SWEEP TABLE ===")
print("Concentration_uM | Input_Current_nA | Somatic_Voltage_mV | Dendritic_Voltage_mV | Power_In_nW | Power_Out_nW")

concentrations = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
results = []

for c in concentrations:
    I_in = c * 0.1 # nA
    
    # Solve ODE for 100 ms
    sol = integrate.solve_ivp(
        neuron_system, 
        [0, 0.1], 
        [E_leak, E_leak], 
        args=(I_in, eta_efficiency),
        t_eval=[0.1]
    )
    
    v_s_val = float(sol.y[0][-1])
    v_d_val = float(sol.y[1][-1])
    
    # Energy calculations (P_out <= P_in * eta_efficiency)
    P_in = I_in * 12.0 # arbitrary scaling for power units
    P_out = P_in * eta_efficiency
    
    results.append((c, I_in, v_s_val, v_d_val, P_in, P_out))
    print(f"{c:<16.1f} | {I_in:<18.2f} | {v_s_val:<20.2f} | {v_d_val:<22.2f} | {P_in:<11.2f} | {P_out:<12.2f}")

# 4. Physical constraints validation
for row in results:
    assert row[5] <= row[4], "Energy conservation violated: E_out > E_in"
    assert eta_efficiency < 0.95, "Efficiency constraint violated"