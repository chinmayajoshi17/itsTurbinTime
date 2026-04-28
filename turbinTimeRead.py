import os
import re
import h5py
import numpy as np


#Load flow properties data

def loadGrid(gridPath):

    with h5py.File(gridPath, 'r') as f:
        grid = {
            'x': f['x'][:].astype(np.float64),
            'y': f['y'][:].astype(np.float64),
            'z': f['z'][:].astype(np.float64),
        }

        for k, v in f.attrs.items():
            grid[k] = v

    # calculated parameters
    grid['deltaNu'] = grid['viscosity'] / grid['uTau']
    grid['delta'] = 1.0  # channel half-height
    grid['dWall'] = grid['y'] + 1.0  # half-channel: wall at y=-1
    grid['yPlus'] = grid['dWall'] / grid['deltaNu']

    return grid


def loadField(path):

    with h5py.File(path, 'r') as f:
        return {
            'u': f['u'][:],
            'v': f['v'][:],
            'w': f['w'][:],
            'p': f['p'][:],
            't': float(f.attrs['time']),
        }



def energySpectraTX():
    with h5py.File(r'C:\Users\water\Desktop\Turbulence Project\Data\1000ReTau\LM_Channel_1000_1d_energy_spectra.h5.txt',"r") as f:

        print(list(f.keys()))

        # Step 3: Read a specific dataset
        txEuuX = f["Euu_kx"][:]  # [:] loads it into a NumPy array
        txEuuZ = f["Euu_kz"][:]

        txEvvX = f["Evv_kx"][:]
        txEvvZ = f["Evv_kz"][:]

        txEwwX = f["Eww_kx"][:]
        txEwwZ = f["Eww_kz"][:]

        txKx = f["kx"][:]
        txKz = f["kz"][:]

        return txEuuX, txEuuZ, txEvvX, txEvvZ, txEwwX, txEwwZ, txKx, txKz



