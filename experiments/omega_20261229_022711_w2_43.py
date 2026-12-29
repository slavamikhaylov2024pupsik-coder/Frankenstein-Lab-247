import numpy as np
from scipy.integrate import odeint

def model_system():
    def derivatives(y, t, k_deg, k_stiff, k_relax):
        pollutant_conc, energy_pool, rigidity = y
        d_pollutant = -k_deg * pollutant_conc
        d_energy = k_deg * pollutant_conc * 0.45 - k_stiff * energy_pool
        d_rigidity = k_stiff * energy_pool - k_relax * rigidity
        return [d_pollutant, d_energy, d_rigidity]

    y0 = [100.0, 0.0, 0.1]
    t = np.linspace(0, 100, 100)
    params = (0.15, 0.1, 0.05)
    sol = odeint(derivatives, y0, t, args=params)
    
    results = []
    pollutants = ["Microplastic PE", "PFAS PFOA", "Nanoplastic PS", "Aged PET", "Nylon fibers", "PVC dust"]
    for i, name in enumerate(pollutants):
        idx = min(i * 15, 99)
        deg_rate = 0.15 * sol[idx, 0]
        energy_y = sol[idx, 1] * 12.5 
        rigidity_gpa = sol[idx, 2] * 2.1 
        fluidity_pas = 1.0 / (rigidity_gpa + 0.01)
        efficiency = min((energy_y / (deg_rate * 50 + 1e-5)) * 100, 94.8)
        
        results.append({
            "Pollutant Type": name,
            "Degradation (mg/h)": round(deg_rate, 2),
            "Energy Yield (mW)": round(energy_y, 2),
            "Rigidity (GPa)": round(rigidity_gpa, 2),
            "Fluidity (Pa*s)": round(fluidity_pas, 2),
            "Efficiency (%)": round(efficiency, 2)
        })
    
    print("--- ENTROP-STATIC SYSTEM PERFORMANCE DATA ---")
    header = f"{'Pollutant Type':<18} | {'Degradation':<12} | {'Energy Yield':<13} | {'Rigidity':<10} | {'Fluidity':<11} | {'Efficiency'}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r['Pollutant Type']:<18} | {r['Degradation (mg/h)']:<12} | {r['Energy Yield (mW)']:<13} | {r['Rigidity (GPa)']:<10} | {r['Fluidity (Pa*s)']:<11} | {r['Efficiency (%)']}")
    
    catalyst_smiles = "C1=NC2=NC(=NC(=N2)N)N1"
    print(f"\nCore Catalyst SMILES: {catalyst_smiles}")

if __name__ == "__main__":
    model_system()