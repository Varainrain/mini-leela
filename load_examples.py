import numpy as np
data = np.load("examples.npz")
print(data["boards"].shape, data["moves"].shape, data["results"].shape)
print(data["boards"][0])