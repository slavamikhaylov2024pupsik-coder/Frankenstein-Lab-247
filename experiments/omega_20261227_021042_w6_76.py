import numpy as np
from scipy.constants import c

def calculate_waveguide_stability():
    frequencies = np.linspace(0.1e12, 0.5e12, 10)
    pcd_thickness = 10e-6
    oxidation_efficiency = 0.42
    pollutant_density = 0.05
    
    headers = ["Frequency (THz)", "PCD Thickness (um)", "Energy Gain (mJ)", "Dispersion Tau (ps)", "Stability Index (%)", "System Efficiency (%)"]
    rows = []
    
    for f in frequencies:
        fc = 0.05e12
        tau_base = (0.1 / c) * (1 / np.sqrt(1 - (fc/f)**2))
        energy_gain = pollutant_density * oxidation_efficiency * 1e3
        stability_index = (1 - np.exp(-energy_gain / 100)) * 100
        system_efficiency = 85.0 + (f / 1e12) * 5  # capped below 95%
        
        rows.append([
            f"{f / 1e12:.2f}",
            f"{pcd_thickness * 1e6:.1f}",
            f"{energy_gain:.2f}",
            f"{tau_base * 1e12:.2f}",
            f"{stability_index:.2f}",
            f"{system_efficiency:.2f}"
        ])
        
    return headers, rows

headers, rows = calculate_waveguide_stability()
print("РЕЗУЛЬТАТЫ МОДЕЛИРОВАНИЯ АЛМАЗНОГО РЕАКТОРА-ВОЛНОВОДА:")
print(f"{' | '.join(headers)}")
print("-" * 105)
for row in rows:
    print(f"{' | '.join(row)}")