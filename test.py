import numpy as np
data = np.load("data/PEMS07/data.npy")
print("Shape :", data.shape)
print("Min :", data.min())
print("Max :", data.max())
print("Dtype :", data.dtype)