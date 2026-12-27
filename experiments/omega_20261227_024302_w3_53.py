import numpy as np
import scipy.optimize as opt

# 1. Physics & Thermodynamics Model (LiNiPO4 substitute tuning & Actuation efficiency)
def actuator_efficiency_model(x_doping, temp_K):
    # x_doping: fraction of Fe/Sc substitution in LiNi1-xMxPO4
    # temp_K: operating temperature in Kelvin (extremophile adaptation)
    # Voltage plateau model based on redox couple shift
    voltage = 5.1 - 1.2 * x_doping - 0.0005 * (temp_K - 298.15)
    # Spin glass disorder factor
    disorder_entropy = -x_doping * np.log(x_doping + 1e-9) - (1-x_doping) * np.log(1 - x_doping + 1e-9)
    # Mechanical stability index (0 to 1)
    stability = np.exp(-0.01 * abs(temp_K - 350.0)) * (1.0 - 0.2 * abs(x_doping - 0.5))
    # Efficiency calculation (bounded < 95%)
    eff = 85.0 * stability * (voltage / 5.1) * (1.0 / (1.0 + 0.1 * disorder_entropy))
    return min(eff, 94.5), voltage, disorder_entropy, stability

# Generate data for table across 6 operating points
dopings = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
temperatures = [300.0, 320.0, 340.0, 360.0, 380.0, 400.0]

results = []
for d, t in zip(dopings, temperatures):
    eff, volt, ent, stab = actuator_efficiency_model(d, t)
    results.append((d, t, volt, ent, stab, eff))

# Print 6-row table with concrete numbers
print("Doping_x | Temp_K | Voltage_V | Entropy_S | Stability | Efficiency_%")
print("-" * 65)
for row in results:
    print(f"{row[0]:8.2f} | {row[1]:6.1f} | {row[2]:9.3f} | {row[3]:9.3f} | {row[4]:9.3f} | {row[5]:12.2f}")