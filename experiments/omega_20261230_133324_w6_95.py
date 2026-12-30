import numpy as np
import pandas as pd

def calculate_energy_harvesting(defect_density, temp):
    """
    Simulates the efficiency of the topological resonator.
    Efficiency is bounded by the NH-skin effect localization factor.
    """
    # Energy conservation constraint: E_out <= E_in
    # Efficiency < 0.95
    base_efficiency = 0.92
    
    # Physics: Localization factor increases with defect density up to a point
    localization_factor = np.tanh(defect_density * 2.0)
    
    # Tc modulation simulation (Tc shifts with temp)
    tc_shift = np.exp(-(temp - 273.15)**2 / 1000)
    
    efficiency = base_efficiency * localization_factor * tc_shift
    
    # Enforce global limit
    return min(efficiency, 0.949)

def run_simulation():
    data = []
    defect_densities = np.linspace(0.1, 1.0, 6)
    temperatures = [270, 280, 290, 300, 310, 320]
    
    for d in defect_densities:
        for t in temperatures:
            eff = calculate_energy_harvesting(d, t)
            data.append({
                "Defect_Density": round(d, 2),
                "Temp_K": t,
                "Efficiency": round(eff, 4),
                "Energy_Out": round(eff * 100, 2)
            })
    
    df = pd.DataFrame(data)
    # Filter for table representation (6 rows subset)
    pivot_table = df.pivot(index="Defect_Density", columns="Temp_K", values="Efficiency")
    print(pivot_table.iloc[:6, :])

if __name__ == "__main__":
    run_simulation()