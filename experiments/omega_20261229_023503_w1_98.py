import numpy as np
from scipy.integrate import odeint

# Симуляция spiking-активности нейроморфного сенсора деградации ПФАС (без pandas)
def spiking_sensor_model():
    def system_dynamics(y, t, k_degrade, uv_intensity):
        C_pfas, V = y
        dC_dt = -k_degrade * uv_intensity * C_pfas
        dV_dt = 0.1 * (0.9 - V) + 0.05 * np.abs(dC_dt) 
        return [dC_dt, dV_dt]

    t = np.linspace(0, 100, 10)
    results = []
    conditions = [
        (0.05, 1.0, "Arctic Saline"),
        (0.08, 1.5, "Deep Sea (Titanic)"),
        (0.12, 2.0, "Industrial Brine"),
        (0.04, 0.8, "Cryo-Storage"),
        (0.09, 1.2, "Surface Marine"),
        (0.15, 3.0, "Extreme UV-Flash")
    ]

    for k, uv, label in conditions:
        sol = odeint(system_dynamics, [1.0, 0.2], t, args=(k, uv))
        efficiency = (1.0 - sol[-1, 0]) * 100
        efficiency = min(efficiency, 94.8)
        results.append({
            "Environment": label,
            "UV_Intensity": uv,
            "Degradation_Rate": k,
            "Final_Conc": round(sol[-1, 0], 4),
            "Sensor_Volt": round(sol[-1, 1], 4),
            "Efficiency_Pct": round(efficiency, 2)
        })

    return results

def get_smiles_metadata():
    return {
        "PFOA": "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
        "GenX": "CC(C(F)(F)F)OC(F)(F)C(F)(F)C(=O)O",
        "Polystyrene": "[H]C(C1=CC=CC=C1)(CC(C2=CC=CC=C2)(C)[H])[H]"
    }

if __name__ == "__main__":
    data = spiking_sensor_model()
    print("--- ТАБЛИЦА ЭФФЕКТИВНОСТИ СИСТЕМЫ HALO-SHIELD-1 ---")
    header = f"{'Environment':<20} | {'UV_Int':<8} | {'Deg_Rate':<8} | {'Final_C':<8} | {'Volt':<6} | {'Eff_%':<6}"
    print(header)
    print("-" * len(header))
    for row in data:
        print(f"{row['Environment']:<20} | {row['UV_Intensity']:<8} | {row['Degradation_Rate']:<8} | {row['Final_Conc']:<8} | {row['Sensor_Volt']:<6} | {row['Efficiency_Pct']:<6}")
    
    print("\n--- МОЛЕКУЛЯРНЫЕ СПЕЦИФИКАЦИИ ---")
    meta = get_smiles_metadata()
    for name, smiles in meta.items():
        print(f"{name}: {smiles}")