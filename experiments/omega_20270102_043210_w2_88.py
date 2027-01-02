import numpy as np
from scipy import optimize
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Chemical/Molecular Validation (RDKit)
smiles_str = "CC12CC3CC(C1)(CC(C3)(C2)O)O"
molecule = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(molecule)
logp = Descriptors.MolLogP(molecule)

# 2. Mathematical/Scientific Simulation (SciPy / NumPy)
def system_ode(t, y, w_val):
    v, i_syn = y
    v_rest = -65.0
    tau_m = 20.0
    dv_dt = (v_rest - v + i_syn + 5.0 * np.sin(2.0 * np.pi * t / 100.0)) / tau_m
    di_syn_dt = -i_syn / 5.0
    return [dv_dt, di_syn_dt]

sol = solve_ivp(system_ode, [0, 500], [-65.0, 0.0], args=(1.2,), t_eval=np.linspace(0, 500, 50))
mean_voltage = float(np.mean(sol.y[0]))

# 3. Energy Conservation & Parameter Sweep (NumPy native formatting)
def evaluate_otnm_system(input_energy_joules: float, granularity_factor: float) -> tuple:
    max_efficiency = 0.93
    base_loss = 0.05
    
    effective_efficiency = max_efficiency - (0.02 * granularity_factor)
    output_energy = input_energy_joules * effective_efficiency - base_loss
    if output_energy < 0.0:
        output_energy = 0.0
        
    firing_rate = max(1.0, float(np.abs(mean_voltage)) / 10.0)
    
    return round(input_energy_joules, 4), round(granularity_factor, 2), round(output_energy, 4), round(effective_efficiency, 3), round(firing_rate, 2)

sweep_inputs = np.linspace(1.0, 6.0, 6)
sweep_granularity = np.linspace(0.1, 1.0, 6)

results = []
for e_in, gran in zip(sweep_inputs, sweep_granularity):
    res = evaluate_otnm_system(e_in, gran)
    results.append(res)

print("--- OTNM SYSTEM NUMERICAL SWEEP ---")
print(f"{'E_In_J':<10} {'Granularity':<12} {'E_Out_J':<10} {'Efficiency':<12} {'FiringRate_Hz':<15}")
for row in results:
    print(f"{row[0]:<10.4f} {row[1]:<12.2f} {row[2]:<10.4f} {row[3]:<12.3f} {row[4]:<15.2f}")

print(f"Validated SMILES: {smiles_str} | MolWt: {mw:.2f} | LogP: {logp:.2f}")