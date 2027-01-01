import numpy as np
data = np.load("model_one/examples.npz")
print(data["boards"].shape, data["moves"].shape, data["results"].shape)
print(data["boards"][0])