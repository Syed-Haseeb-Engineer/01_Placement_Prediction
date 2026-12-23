#this program is to check the Learned Weights of CGPA and IQ features

import pickle
import numpy as np

with open("placement_pipeline.pkl", "rb") as f:
    pipe = pickle.load(f)

scaler = pipe.named_steps["scaler"]
clf = pipe.named_steps["clf"]

print("Means (cgpa, iq):", scaler.mean_)
print("Stds  (cgpa, iq):", scaler.scale_)
print("Coefs (cgpa, iq):", clf.coef_[0])
print("Intercept:", clf.intercept_[0])