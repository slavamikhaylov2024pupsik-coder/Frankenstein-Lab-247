import numpy as np

def simulate_material_integrity(cycles, base_efficiency=0.98):
    integrity = [base_efficiency]
    for i in range(1, cycles):
        degradation = np.random.normal(0.001, 0.0005)
        recovery = 0.0008 if i % 10 == 0 else 0
        new_val = integrity[-1] - degradation + recovery
        integrity.append(max(0.70, min(0.99, new_val)))
    return integrity

cycles = 6
stress = [500 + i*50 for i in range(cycles)]
phases = ["Rigid", "Hybrid", "Fluid_Flow", "Rigid", "Hybrid", "Fluid_Flow"]
integrity = simulate_material_integrity(cycles)

print(f"{'Cycle_ID':<10} | {'Stress_MPa':<12} | {'Phase_State':<12} | {'Integrity_Ratio':<15}")
print("-" * 60)
for i in range(cycles):
    print(f"{i+1:<10} | {stress[i]:<12} | {phases[i]:<12} | {integrity[i]:.4f}")

def hashin_shtrikman_bound(k1, k2, f1):
    f2 = 1 - f1
    return k1 + f2 / ((1 / (k2 - k1)) + (f1 / (k1 + 4/3 * 80)))

k_eff = hashin_shtrikman_bound(160, 200, 0.7)
print(f"\nEffective Bulk Modulus (GPa): {k_eff:.2f}")