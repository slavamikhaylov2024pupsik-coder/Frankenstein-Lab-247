import numpy as np
from scipy.optimize import minimize
import time

JJ_DENSITY = 4.17e6  
TOTAL_JJ = 363168
CHIP_AREA_CM2 = TOTAL_JJ / JJ_DENSITY

def effective_aperture_model(params, depth):
    k, alpha = params
    return (1.0 / (1.0 + alpha * depth)) * (k * np.exp(-depth / 10.0))

depths = np.linspace(0.1, 5.0, 10)
synthetic_data = 1.0 / (1.0 + 0.5 * depths) + np.random.normal(0, 0.02, 10)

def loss(params):
    pred = effective_aperture_model(params, depths)
    return np.sum((pred - synthetic_data)**2)

res = minimize(loss, [1.0, 0.1], method='Nelder-Mead')
opt_k, opt_alpha = res.x

results = []
for d in np.linspace(1.0, 5.0, 5):
    aperture = effective_aperture_model((opt_k, opt_alpha), d)
    results.append((d, aperture, CHIP_AREA_CM2))

print("Depth (um) | Effective Aperture | Chip Area (cm^2)")
print("-" * 50)
for r in results:
    print(f"{r[0]:10.2f} | {r[1]:18.4f} | {r[2]:16.4f}")