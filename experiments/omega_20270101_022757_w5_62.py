import numpy as np
import scipy as sp
from sympy import symbols, Eq, solve

# --- 1. ПАРАМЕТРЫ СИСТЕМЫ И ПРОВЕРКА ЭНЕРГОБАЛАНСА ---
# Моделирование биогибридного генератора (замена brian2 на