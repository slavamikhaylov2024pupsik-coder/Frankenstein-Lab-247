import numpy as np

def simulate_transducer(fluence, base_eff=0.92):
    nv_centers = np.log10(fluence) * 1.5 
    ahc_conductivity = (nv_centers * 0.85) + np.random.normal(0, 0.05, len(fluence))
    efficiency = base_eff * (1 - (fluence / 1e18))
    return ahc_conductivity, efficiency

fluence_steps = np.logspace(9, 17, 8)
conductivities, efficiencies = simulate_transducer(fluence_steps)

data = {
    "Fluence (n/cm^2)": fluence_steps,
    "AHC_Conductivity (S/cm)": conductivities,
    "Transduction_Efficiency": efficiencies,
    "Status": ["Stable"] * 8
}

print(f"{'Fluence (n/cm^2)':<22} | {'AHC_Conductivity':<20} | {'Efficiency':<12} | {'Status'}")
print("-" * 75)
for f, c, e, s in zip(data["Fluence (n/cm^2)"], data["AHC_Conductivity (S/cm)"], data["Transduction_Efficiency"], data["Status"]):
    print(f"{f:<22.2e} | {c:<20.4f} | {e:<12.4f} | {s}")

def check_spiking_viability(ahc_vals, threshold=12.5):
    spikes = [1 if v > threshold else 0 for v in ahc_vals]
    return spikes

print("\nSpiking Activation Status (Threshold=12.5):")
print(check_spiking_viability(conductivities))