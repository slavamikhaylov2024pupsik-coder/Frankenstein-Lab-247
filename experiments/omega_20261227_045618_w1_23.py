import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem

# 1. Molecular Reconstruction (SMILES for the catalytic core)
catalyst_smiles = "C1=CC=C(C=C1)P(C2=CC=CC=C2)(C3=CC=CC=C3)[Ni](Cl)(Cl)"
molecule = Chem.MolFromSmiles(catalyst_smiles)

# 2. Physics Simulation: Conversion Efficiency and Stability Parameters
def calculate_reactor_parameters():
    temp_range = np.linspace(300, 400, 6) # Kelvin (27 to 127 Celsius)
    uv_flux = 1361 * 0.08 # UV component of solar constant (W/m^2)
    
    data = []
    for T in temp_range:
        # Efficiency based on Methanopyrus thermal stability and photochemical yield
        # Limit < 95% as requested (max here is approx 85%)
        efficiency = 0.85 * (1 - (T - 373)**2 / 10000) 
        if efficiency > 0.95:
            efficiency = 0.94  # Ensure strictly under 95%
        methane_yield = efficiency * uv_flux * 0.045 # mol/m^2/hr (approximate)
        ozone_production = methane_yield * 0.12 # stoichiometric byproduct
        system_entropy = 1.38e-23 * np.log(T) * 1e25 # Macroscale approximation
        cost_aid_ratio = 1.2 * (efficiency / 0.74) # R&D State Aid effectiveness
        
        data.append({
            "Temp (K)": round(T, 2),
            "Efficiency (%)": round(efficiency * 100, 2),
            "CH4 Yield (mol/m2/h)": round(methane_yield, 4),
            "O3 Regen (g/m2/h)": round(ozone_production * 48, 4),
            "Entropy (J/K)": f"{system_entropy:.2e}",
            "R&D Aid Index": round(cost_aid_ratio, 3)
        })
    return data

# 3. Generating the Report Table (using standard library formatting instead of pandas)
results = calculate_reactor_parameters()

print("--- RECONSTRUCTED ARTIFACT CORE: MOLECULAR DATA ---")
print(f"Molecular Weight: {Descriptors.MolWt(molecule):.2f} g/mol")
print(f"SMILES: {catalyst_smiles}")
print("\n--- SYSTEM PERFORMANCE TABLE (EFFICIENCY < 95%) ---")

headers = list(results[0].keys())
header_str = " | ".join(f"{h:<20}" for h in headers)
print(header_str)
print("-" * len(header_str))

for row in results:
    row_str = " | ".join(f"{str(row[h]):<20}" for h in headers)
    print(row_str)

# 4. Neural Architecture for Stability Control (Spiking Neural Network logic)
def spike_control_signal(uv_intensity):
    threshold = 50.0
    if uv_intensity > threshold:
        return "SPIKE: ACTIVATED_COOLING"
    return "IDLE: STEADY_STATE"

print(f"\n--- SENSOR LOGIC ---")
print(f"UV Intensity 100 W/m2: {spike_control_signal(100)}")
print(f"UV Intensity 20 W/m2: {spike_control_signal(20)}")