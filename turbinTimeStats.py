import os
import numpy as np
import pandas as pd
import scipy as sp
from scipy.signal import welch
from statsmodels.tsa.stattools import acf

def timeAverage(data):

    timeAveragedData = np.mean(data, axis=0)

    return timeAveragedData


def spatialTimeAverage(data):

    spatialTimeAveragedData = np.mean(data, axis=(0, 1, 3)) #if shape is (nt, nx, ny, nz) then average over nt, nx, and nz

    return spatialTimeAveragedData


def calculateFluctuation(data, spAvgData):

    fluctuation = data - spAvgData[np.newaxis, np.newaxis, :, np.newaxis]

    return fluctuation


def calculateVariance(data1, data2):

    d1d2 = data1 * data2
    variance = spatialTimeAverage(d1d2)

    return variance


def calculateMoments(data, order):

    dataOrder = data**order
    moment = spatialTimeAverage(dataOrder)

    return moment


def momentSets(data):

    m1 = calculateMoments(data, 1) #close to 0
    m2 = calculateMoments(data, 2) #variance
    m3 = calculateMoments(data, 3) #skewness
    m4 = calculateMoments(data, 4) #kurtosis/flatness
    stDev = np.sqrt(m2) #standard deviation

    momentSet = {'meanFluctuation': m1, 'variance': m2, 'skewness': m3/stDev**3, 'kurtosis': m4/stDev**4, 'stDev': stDev}

    return momentSet


def pdfAtLocation(fluc, yIdx, nBins, rangeStd):

    sample = fluc[:, :, yIdx, :].ravel()

    rms = np.sqrt((sample**2).mean())

    normalized = sample / rms

    hist, edges = np.histogram(normalized, bins=nBins, range=(-rangeStd, rangeStd), density=True)

    centers = 0.5 * (edges[:-1] + edges[1:])

    return hist

def setPDF(fluc,yIdx, nBins, rangeStd):

    pdf = np.zeros((nBins, 4))
    for i in range(len(yIdx)):
        pdf[:, i] = pdfAtLocation(fluc, yIdx[i], nBins, rangeStd)

    return pdf


def calculateReynoldsStressesTKE(uPrime, vPrime, wPrime):

    uu = calculateVariance(uPrime, uPrime)
    vv = calculateVariance(vPrime, vPrime)
    ww = calculateVariance(wPrime, wPrime)

    uv = calculateVariance(uPrime, vPrime)
    uw = calculateVariance(uPrime, wPrime)
    vw = calculateVariance(vPrime, wPrime)

    TKE = 0.5 * (uu + vv + ww)

    ReStressTKE = np.zeros((len(TKE),7))

    ReStressTKE[:, 0] = uu
    ReStressTKE[:, 1] = vv
    ReStressTKE[:, 2] = ww
    ReStressTKE[:, 3] = uv
    ReStressTKE[:, 4] = uw
    ReStressTKE[:, 5] = vw
    ReStressTKE[:, 6] = TKE

    return ReStressTKE


def calculatePressureCorrelations(uPrime, vPrime, wPrime, pPrime):

    up = calculateVariance(uPrime, pPrime)
    vp = calculateVariance(vPrime, pPrime)
    wp = calculateVariance(wPrime, pPrime)
    pp = calculateVariance(pPrime, pPrime)

    pressureCorrelations = np.zeros((len(pp), 4))

    pressureCorrelations[:, 0] = up
    pressureCorrelations[:, 1] = vp
    pressureCorrelations[:, 2] = wp
    pressureCorrelations[:, 3] = pp

    return pressureCorrelations


def calculateEnergySpectrumX(data, Lx):

    nt, nx, ny, nz = data.shape
    #FFT -> time to freq, then space to wavenumber
    dataKspace = np.fft.rfft(data, axis=1) #axis = 1 means FFT across x axis
    powerSpectrumNormalised = (np.abs(dataKspace) ** 2) / (nx**2) #Real Magnitude of the Amplitude(Complex) normalised
    dK = 2 * np.pi / Lx # 2 pi
    E = powerSpectrumNormalised / dK
    E[:, 1:-1, :, :] = 2 * E[:, 1:-1, :, :]
    EAvg = np.mean(E, axis=(0, 3)) #avg over time and z

    return EAvg

def calculateEnergySpectrumZ(data, Lz):

    nt, nx, ny, nz = data.shape
    #FFT -> time to freq, then space to wavenumber
    dataKspace = np.fft.rfft(data, axis=3) #axis = 3 means FFT across z axis
    powerSpectrumNormalised = (np.abs(dataKspace) ** 2) / (nz**2) #Real Magnitude of the Amplitude(Complex) normalised
    dK = 2 * np.pi / Lz # 2 pi
    E = powerSpectrumNormalised / dK
    E[:, :, :, 1:-1] = 2 * E[:, :, :, 1:-1]
    EAvg = np.mean(E, axis=(0, 1)) #avg over time and x

    return EAvg.T




