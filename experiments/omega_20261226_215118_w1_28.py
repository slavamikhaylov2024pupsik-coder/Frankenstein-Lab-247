import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

# 1. Chemical Validation of Janus Carbon Pnictide monomer precursor units (SMILES)
smiles_list = [
    "C#C[P]",       # C2NP building block analogue
    "C#C[As]",      # C2NAs analogue
    "C#C[Sb]",      # C2NSb analogue
    "O=C1CC1[P]",  # Functionalized hybrid unit
    "N#CC=C[P]"     # Cross-linking agent
]

chem_data = []
for i, s in enumerate(smiles_list):
    mol = Chem.MolFromSmiles(s)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    chem_data.append({"ID": f"JCNP_Unit_{i+1}", "SMILES": s, "MW": round(mw, 2), "LogP": round(logp, 2)})

# 2. Physics Simulation: Paraconsistent Rigid-Fluid Degradation-Power Cycle
# State vector: [Rigidity (R), Fluidity (F), Degradation Power (P_deg), Neural Adaptation (N_ad)]
def system_ode(t, y):
    R, F, P_deg, N_ad = y
    alpha = 0.15 # Degradation rate
    beta = 0.85  # Power conversion efficiency from degradation
    gamma = 0.40 # Neural control restoring rigidity from fluidity
    delta = 0.30 # Natural fluid relaxation
    
    dR_dt = -alpha * R * F + gamma * N_ad * F
    dF_dt = alpha * R * F - delta * F - gamma * N_ad * F
    dP_deg_dt = alpha * R * F - beta * P_deg
    dN_ad_dt = beta * P_deg - gamma * N_ad
    
    return [dR_dt, dF_dt, dP_deg_dt, dN_ad_dt]

t_span = (0, 50)
t_eval = np.linspace(0, 50, 7) # exactly 7 rows for table output
y0 = [1.0, 0.5, 0.1, 0.2]

sol = solve_ivp(system_ode, t_span, y0, t_eval=t_eval)

sim_results = []
for idx, time_val in enumerate(sol.t):
    r_val = sol.y[0][idx]
    f_val = sol.y[1][idx]
    p_val = sol.y[2][idx]
    n_val = sol.y[3][idx]
    efficiency = float(np.clip((p_val / (r_val + f_val + 1e-5)) * 88.5, 5.0, 92.4))
    sim_results.append({
        "Time_s": round(time_val, 2),
        "Rigidity_R": round(r_val, 4),
        "Fluidity_F": round(f_val, 4),
        "Degrad_Power_P": round(p_val, 4),
        "Neural_Adapt_N": round(n_val, 4),
        "Cycle_Efficiency_%": round(efficiency, 2)
    })

print("=== PARACONSISTENT FUSION: NAA-7 ARCHITECTURE VALIDATION TABLE ===")
header = f"{'ID':<15} {'SMILES':<12} {'MW':<8} {'LogP':<8} {'Time_s':<8} {'Rigidity':<10} {'Fluidity':<10} {'Deg_Power':<10} {'Neural_A':<10} {'Eff_%':<8}"
print(header)
print("-" * len(header))

for i in range(7):
    chem = chem_data[i] if i < len(chem_data) else {"ID": "-", "SMILES": "-", "MW": "-", "LogP": "-"}
    sim = sim_results[i]
    print(f"{str(chem['ID']):<15} {str(chem['SMILES']):<12} {str(chem['MW']):<8} {str(chem['LogP']):<8} "
          f"{str(sim['Time_s']):<8} {str(sim['Rigidity_R']):<10} {str(sim['Fluidity_F']):<10} "
          f"{str(sim['Degrad_Power_P']):<10} {str(sim['Neural_Adapt_N']):<10} {str(sim['Cycle_Efficiency_%']):<8}")