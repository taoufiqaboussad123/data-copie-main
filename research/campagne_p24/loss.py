"""Smooth absolute loss derivatives in prediction-minus-target convention."""
import numpy as np

def loss(r,delta):
    return np.hypot(r,delta)-delta

def derivatives(r,delta):
    s=np.hypot(r,delta)
    return r/s, (delta/s)**2/s

def objective(delta):
    def smooth_absolute(y_true,y_pred):
        return derivatives(y_pred-y_true,delta)
    return smooth_absolute
