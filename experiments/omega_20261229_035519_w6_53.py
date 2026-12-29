import numpy as np
import scipy as sp
from scipy.signal import lfilter

# Параметры симуляции нейроморфной SFQ-сети под криогенными условиями
np.random.seed(42)
duration_ms = 100
dt = 0.1