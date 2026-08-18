## Dataset generation using transmitters_n2.py
# Modified from mod_RML22_data_gen.py
# Changes:
#   1. Import from transmitters_n2 instead of transmitters
#   2. make_mod() helper handles all new modulation types (2FSK, 4FSK, APSK, PAM, ASK, etc.)
#   3. AM-SSB added to continuous modulation check
#   4. tb reuse bug fixed for AWGNClock2 (separate tb2)

import sys
from transmitters_n2 import transmitters          # ← CHANGED
from source_alphabet import source_alphabet
from clockArtifacts import *
from gnuradio import channels, gr, blocks, analog
import numpy as np
import random
import scipy.interpolate as interpolate
import matplotlib.pyplot as plt
import time
from itertools import product
import pickle
import datetime
import math


######### INPUT PARAMETERS #####################

## General signal parameters
f_c        = 1e9
clockrate  = 100e6
audio_rate = 44.1e3
samples_per_symbol = 8
Tsym_LTE   = 66.67e-6
samp_rate  = samples_per_symbol / Tsym_LTE
Ts         = 1 / samp_rate

## Modulation parameters
excess_bandwidth        = 0.35
modulation_index_CPFSK  = 0.5
bandwidth_time_product  = 0.3
sensitivity_GFSK        = 1.57
sensitivity_FSK         = 0.35         # ← NEW: for 2FSK / 4FSK
output_stream_rate_WBFM = math.ceil(samp_rate / audio_rate) * audio_rate
max_freq_dev_WBFM       = 75e3
tau                     = 75e-6

## Dataset simulation parameters
dataset              = {}
dataset_clean        = {}
dataset_meta         = {}
numFrames_permodsnr  = 2000
transients           = 1000
samples_incrementscale = 0.05
analog_transients    = int(audio_rate * 5)
num_IF_perstream     = 50

""""
# Possible datasets: 'clean','AWGNOnly','ClockOnly','AWGNClock2','FadingOnly','All'
"""
datasettype_list  = ['AWGNClock2']
frame_length      = 512
digitalsample_len = frame_length * num_IF_perstream + transients

## SNR / fading parameters
snr_levels = range(-20, 21, 4)
print("snr_levels:", snr_levels)

delays  = [v * (1e-9) * samp_rate for v in [0, 50, 120, 200, 230, 500, 1600, 2300, 5000]]
mags_dB = [-1, -1, -1, 0, 0, 0, -3, -5, -7]
mags    = [10 ** (v / 20.0) for v in mags_dB]
fD      = 70
ntaps   = 8
numSinusoids = 8
LOS     = False
Kfactor = 4

## Clock effects
clockeffects_dict = {}
clockeffects_dict['XOFreq']                = 10e6
clockeffects_dict['XO_standardDeviation']  = 1e-4
clockeffects_dict['XO_maxdeviation']       = 5
clockeffects_dict['LOScalingFactor']       = f_c / clockeffects_dict['XOFreq']
clockeffects_dict['TimetickScalingFactor'] = clockrate / clockeffects_dict['XOFreq']
clockeffects_dict['CFO_standardDeviation'] = clockeffects_dict['XO_standardDeviation'] * clockeffects_dict['LOScalingFactor']
clockeffects_dict['SRO_standardDeviation'] = clockeffects_dict['XO_standardDeviation'] * clockeffects_dict['TimetickScalingFactor']
clockeffects_dict['CFO_maxdeviation']      = clockeffects_dict['XO_maxdeviation'] * clockeffects_dict['LOScalingFactor']
clockeffects_dict['SRO_maxdeviation']      = clockeffects_dict['XO_maxdeviation'] * clockeffects_dict['TimetickScalingFactor']


## Load analog samples once
print("Loading analog samples as a one-time operation. Please be patient.")
tb = gr.top_block()
src_cont = source_alphabet("continuous")
snk_cont = blocks.vector_sink_f()
tb.connect(src_cont, snk_cont)
tb.run()

analogdata     = np.array(snk_cont.data(), dtype=np.complex64)
len_analogdata = analogdata.shape[0]
print("Finished loading analog samples.")

seed = 1680000


# ── helper: instantiate correct modulator ──────────────────────────────────
def make_mod(modulation_type):
    """
    Route modulation_type to the correct constructor signature.
    Handles all transmitters in transmitters_n2.py.
    """
    mn = modulation_type.modname
    if mn == 'GFSK':
        return modulation_type(samples_per_symbol, sensitivity_GFSK, bandwidth_time_product)
    elif mn == 'CPFSK':
        return modulation_type(modulation_index_CPFSK, samples_per_symbol)
    elif mn in ('2FSK', '4FSK'):                    # ← NEW
        return modulation_type(samples_per_symbol, sensitivity_FSK)
    elif mn == 'WBFM':
        return modulation_type(audio_rate, output_stream_rate_WBFM, tau, max_freq_dev_WBFM)
    elif mn in ('AM-DSB', 'AM-SSB'):                # ← FIXED: added AM-SSB
        return modulation_type(audio_rate, samp_rate)
    else:
        # BPSK, QPSK, xPSK, xAPSK, PAMx, QAMx, xASK — all use (sps, excess_bw)
        return modulation_type(samples_per_symbol, excess_bandwidth)
# ──────────────────────────────────────────────────────────────────────────


print("Starting dataset generation with transmitters_n2")
print("Discrete mods :", [t.modname for t in transmitters['discrete']])
print("Continuous mods:", [t.modname for t in transmitters['continuous']])

for datasettype in datasettype_list:
    print("Datasettype is:", datasettype)
    for modulation_flavour in list(transmitters.keys()):
        for modulation_type, snr in product(list(transmitters[modulation_flavour]), snr_levels):

            dataset[(modulation_type.modname, snr)]       = np.zeros([numFrames_permodsnr, 2, frame_length], dtype=np.float32)
            dataset_clean[(modulation_type.modname, snr)] = np.zeros([numFrames_permodsnr, 2, frame_length], dtype=np.float32)
            dataset_meta[(modulation_type.modname, snr)]  = [None] * numFrames_permodsnr

            ct = datetime.datetime.now()
            print(f"Generating: {modulation_type.modname}, SNR={snr} dB at {ct}")
            frame_idx = 0
            noise_amp = 10 ** (-snr / 20.0)

            while frame_idx < numFrames_permodsnr:

                np.random.seed(seed)

                # ── instantiate modulator ──────────────────────────────
                mod = make_mod(modulation_type)              # ← CHANGED

                add_block    = blocks.add_vcc(1)
                noise_block  = analog.noise_source_c(analog.GR_GAUSSIAN, noise_amp, seed)
                snk          = blocks.vector_sink_c()
                fading_block = channels.selective_fading_model(
                    numSinusoids, fD / samp_rate, LOS, Kfactor,
                    seed, delays, mags, ntaps)
                tb = gr.top_block()

                # ── source ────────────────────────────────────────────
                if modulation_flavour == "discrete":
                    np.random.seed(seed)
                    src = source_alphabet("discrete", digitalsample_len, seed)
                elif modulation_flavour == "continuous":
                    np.random.seed(seed)
                    idx_analogdata = np.random.randint(
                        analog_transients, len_analogdata - int(audio_rate * 60))
                    analogdata_sample = np.real(
                        analogdata[idx_analogdata:idx_analogdata + digitalsample_len])
                    src = blocks.vector_source_f(analogdata_sample, False, 1, [])

                ## XO value generation
                ferr_bias_XO = np.random.uniform(
                    -clockeffects_dict['XO_maxdeviation'] + clockeffects_dict['XO_standardDeviation'],
                     clockeffects_dict['XO_maxdeviation'] - clockeffects_dict['XO_standardDeviation'])
                rng          = np.random.default_rng(seed)
                np.random.seed(seed)
                XO_val_len   = digitalsample_len * samples_per_symbol + 10
                XO_val       = np.zeros((XO_val_len,))
                phaseOffsetVal = np.random.uniform(0, 2 * np.pi)
                cfo          = ferr_bias_XO * clockeffects_dict['LOScalingFactor']

                XO_val[0] = clockeffects_dict['XO_standardDeviation'] * rng.standard_normal() + ferr_bias_XO
                while (XO_val[0] > clockeffects_dict['XO_maxdeviation']) or \
                      (XO_val[0] < -clockeffects_dict['XO_maxdeviation']):
                    XO_val[0] = clockeffects_dict['XO_standardDeviation'] * rng.standard_normal() + ferr_bias_XO

                for i in range(1, XO_val_len):
                    XO_val[i] = clockeffects_dict['XO_standardDeviation'] * rng.standard_normal() + XO_val[i - 1]
                    while (XO_val[i] > clockeffects_dict['XO_maxdeviation']) or \
                          (XO_val[i] < -clockeffects_dict['XO_maxdeviation']):
                        XO_val[i] = clockeffects_dict['XO_standardDeviation'] * rng.standard_normal() + XO_val[i - 1]

                # ── flowgraph by datasettype ──────────────────────────
                if datasettype == 'clean':
                    tb.connect(src, mod, snk)
                    tb.run()
                    samples       = np.array(snk.data(), dtype=np.complex64)
                    samples_clean = samples.copy()

                elif datasettype == 'AWGNOnly':
                    tb.connect(src, mod)
                    tb.connect(noise_block, (add_block, 1))
                    tb.connect(mod, (add_block, 0))
                    tb.connect(add_block, snk)
                    tb.run()
                    samples       = np.array(snk.data(), dtype=np.complex64)
                    samples_clean = samples.copy()

                elif datasettype == 'ClockOnly':
                    tb.connect(src, mod, snk)
                    tb.run()
                    samples_clean   = np.array(snk.data(), dtype=np.complex64)
                    samples_SRO     = SROArtifact(samples_clean, XO_val, clockeffects_dict, samp_rate)
                    samples_SRO_CFO = CFOArtifact(samples_SRO, XO_val, clockeffects_dict, samp_rate)
                    samples         = det_phaseOffset(samples_SRO_CFO, phaseOffsetVal)

                elif datasettype == 'FadingOnly':
                    tb.connect(src, mod, fading_block, snk)
                    tb.run()
                    samples       = np.array(snk.data(), dtype=np.complex64)
                    samples_clean = samples.copy()

                elif datasettype == 'AWGNClock':
                    tb.connect(src, mod, snk)
                    tb.run()
                    samples_clean   = np.array(snk.data(), dtype=np.complex64)
                    samples_SRO     = SROArtifact(samples_clean, XO_val, clockeffects_dict, samp_rate)
                    samples_SRO_CFO = CFOArtifact(samples_SRO, XO_val, clockeffects_dict, samp_rate)
                    samples_clock   = det_phaseOffset(samples_SRO_CFO, phaseOffsetVal)

                    # AWGN in separate tb2  ← FIXED (tb reuse bug)
                    tb2  = gr.top_block()
                    add2 = blocks.add_vcc(1)
                    nse2 = analog.noise_source_c(analog.GR_GAUSSIAN, noise_amp, seed)
                    clk_src = blocks.vector_source_c(samples_clock.tolist(), False, 1, [])
                    snk2 = blocks.vector_sink_c()
                    tb2.connect(nse2,    (add2, 1))
                    tb2.connect(clk_src, (add2, 0))
                    tb2.connect(add2, snk2)
                    tb2.run()
                    samples = np.array(snk2.data(), dtype=np.complex64)

                elif datasettype == 'AWGNClock2':
                    # 1) Clean modulation
                    tb.connect(src, mod, snk)
                    tb.run()
                    samples_clean = np.array(snk.data(), dtype=np.complex64)

                    # 2) Clock impairments
                    samples_SRO     = SROArtifact(samples_clean, XO_val, clockeffects_dict, samp_rate)
                    samples_SRO_CFO = CFOArtifact(samples_SRO, XO_val, clockeffects_dict, samp_rate)
                    samples_clock   = det_phaseOffset(samples_SRO_CFO, phaseOffsetVal)

                    # 3) AWGN in separate tb2  ← FIXED (tb reuse bug)
                    tb2      = gr.top_block()
                    add2     = blocks.add_vcc(1)
                    nse2     = analog.noise_source_c(analog.GR_GAUSSIAN, noise_amp, seed)
                    clk_src  = blocks.vector_source_c(samples_clock.tolist(), False, 1, [])
                    snk2     = blocks.vector_sink_c()
                    tb2.connect(nse2,    (add2, 1))
                    tb2.connect(clk_src, (add2, 0))
                    tb2.connect(add2, snk2)
                    tb2.run()
                    samples = np.array(snk2.data(), dtype=np.complex64)

                elif datasettype == 'All':
                    # 1) Clean modulation
                    tb.connect(src, mod, snk)
                    tb.run()
                    samples_clean = np.array(snk.data(), dtype=np.complex64)

                    # 2) SRO
                    samples_SRO   = SROArtifact(samples_clean, XO_val, clockeffects_dict, samp_rate)

                    # 3) Fading
                    tb2  = gr.top_block()
                    snk2 = blocks.vector_sink_c()
                    sro_src = blocks.vector_source_c(samples_SRO.tolist(), False, 1, [])
                    tb2.connect(sro_src, fading_block, snk2)
                    tb2.run()
                    samples_SRO_Fading = np.array(snk2.data(), dtype=np.complex64)

                    # 4) CFO + phase offset
                    samples_SRO_Fading_CFO = CFOArtifact(samples_SRO_Fading, XO_val, clockeffects_dict, samp_rate)
                    samples_SRO_Fading_CFO_PO = det_phaseOffset(samples_SRO_Fading_CFO, phaseOffsetVal)

                    # 5) AWGN
                    tb3  = gr.top_block()
                    add3 = blocks.add_vcc(1)
                    nse3 = analog.noise_source_c(analog.GR_GAUSSIAN, noise_amp, seed)
                    snk3 = blocks.vector_sink_c()
                    all_src = blocks.vector_source_c(samples_SRO_Fading_CFO_PO.tolist(), False, 1, [])
                    tb3.connect(nse3,    (add3, 1))
                    tb3.connect(all_src, (add3, 0))
                    tb3.connect(add3, snk3)
                    tb3.run()
                    samples = np.array(snk3.data(), dtype=np.complex64)

                # ── remove transients ─────────────────────────────────
                samples       = samples[transients:]
                samples_clean = samples_clean[transients:]
                len_sampAlleffects = samples.shape[0]

                np.random.seed(seed)
                incr_idx  = np.random.randint(0, int(len_sampAlleffects * samples_incrementscale))
                start_idx = incr_idx

                metadata = {
                    "phaseOffsetVal": phaseOffsetVal,
                    "cfo":            cfo,
                }

                while (start_idx + frame_length < len_sampAlleffects) and \
                      (frame_idx < numFrames_permodsnr):

                    frame_allEffects = samples[start_idx:start_idx + frame_length]
                    frame_clean      = samples_clean[start_idx:start_idx + frame_length]

                    # normalize
                    energy_all   = np.sum(np.abs(frame_allEffects))
                    frame_allEffects = frame_allEffects / energy_all

                    energy_clean = np.sum(np.abs(frame_clean))
                    frame_clean  = frame_clean / energy_clean

                    # save impaired
                    dataset[(modulation_type.modname, snr)][frame_idx, 0, :] = np.real(frame_allEffects)
                    dataset[(modulation_type.modname, snr)][frame_idx, 1, :] = np.imag(frame_allEffects)

                    # save clean
                    dataset_clean[(modulation_type.modname, snr)][frame_idx, 0, :] = np.real(frame_clean)
                    dataset_clean[(modulation_type.modname, snr)][frame_idx, 1, :] = np.imag(frame_clean)

                    # save metadata
                    dataset_meta[(modulation_type.modname, snr)][frame_idx] = metadata

                    seed += 1
                    np.random.seed(seed)
                    incr_idx  = np.random.randint(0, int(len_sampAlleffects * samples_incrementscale))
                    start_idx = start_idx + incr_idx + frame_length
                    frame_idx += 1

    # ── save datasets ────────────────────────────────────────────────────
    import pickle
    import datetime

    filelocation = ""
    print("Saving datasets to disk...")
    print("File location:", filelocation)
    print("Dataset type :", datasettype)

    savefilename_imp = filelocation + "RML22_n2_impaired.pkl"
    with open(savefilename_imp, "wb") as f:
        pickle.dump(dataset, f)

    savefilename_clean = filelocation + "RML22_n2_clean.pkl"
    with open(savefilename_clean, "wb") as f:
        pickle.dump(dataset_clean, f)

    savefilename_meta = filelocation + "RML22_n2_metadata.pkl"
    with open(savefilename_meta, "wb") as f:
        pickle.dump(dataset_meta, f)

    ct = datetime.datetime.now()
    print(f"Datasets saved at {ct}")
    print(f"  Impaired : {savefilename_imp}")
    print(f"  Clean    : {savefilename_clean}")
    print(f"  Metadata : {savefilename_meta}")
