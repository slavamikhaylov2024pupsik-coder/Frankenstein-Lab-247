import numpy as np
from scipy.optimize import minimize

def strain_coupled_diffusion_model(stress_pa, temperature_k):
    k_boltzmann = 1.380649e-23
    activation_energy = 1.2e-19  
    viscosity_eyring = 1.5e6     
    
    hyperbolic_term = np.sinh(stress_pa * 1.0e-9 / 2.0)
    effective_diffusivity = 1.0e-14 * np.exp(-activation_energy / (k_boltzmann * temperature_k)) / (1.0 + 0.1 * hyperbolic_term)
    
    base_efficiency = 92.5
    stress_penalty = 0.00002 * max(0.0, stress_pa - 1.0e6)
    efficiency = max(50.0, base_efficiency - stress_penalty)
    
    return effective_diffusivity, efficiency

stresses = np.array([5.0e5, 1.0e6, 2.5e6, 5.0e6, 7.5e6, 1.0e7])
temperatures = np.array([298.0, 310.0, 330.0, 350.0, 370.0, 390.0])

results = []
for s, t in zip(stresses, temperatures):
    diff, eff = strain_coupled_diffusion_model(s, t)
    results.append({
        "Stress_MPa": s / 1e6,
        "Temp_K": t,
        "Diffusivity_m2_s": diff,
        "Efficiency_pct": round(eff, 3),
        "SMILES_Interface": "CC(=O)Oc1ccccc1C(=O)O",
        "Status": "STABLE_SUB_CRITICAL" if eff > 70.0 else "DEGRADED"
    })

print("=== CHIRALSENS-METABOX: MULTIVERSE R&D SIMULATION TABLE ===")
header = f"{'Stress_MPa':<12} | {'Temp_K':<8} | {'Diffusivity_m2_s':<18} | {'Efficiency_pct':<16} | {'SMILES_Interface':<22} | {'Status'}"
print(header)
print("-" * len(header))
for r in results:
    print(f"{r['Stress_MPa']:<12.2f} | {r['Temp_K']:<8.1f} | {r['Diffusivity_m2_s']:<18.4e} | {r['Efficiency_pct']:<16.3f} | {r['SMILES_Interface']:<22} | {r['Status']}")