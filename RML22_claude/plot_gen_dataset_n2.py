## Dataset generation using transmitters_n2.py
# Modified from plot_gen_dataset.py to use transmitters_n2 instead of transmitters.py
# Handles all new modulation types: PSK, APSK, PAM, QAM, ASK, FSK families

import sys
from transmitters_n2 import transmitters          # ← CHANGED from transmitters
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
f_c = 1e9
clockrate = 100e6
audio_rate = 44.1e3
samples_per_symbol = 8
Tsym_LTE = 66.67e-6
samp_rate = samples_per_symbol / Tsym_LTE
Ts = 1 / samp_rate

## Modulation parameters
excess_bandwidth       = 0.35
modulation_index_CPFSK = 0.5
bandwidth_time_product = 0.3
sensitivity_GFSK       = 1.57
sensitivity_FSK        = 0.35        # ← NEW: for 2FSK / 4FSK
output_stream_rate_WBFM = math.ceil(samp_rate / audio_rate) * audio_rate
max_freq_dev_WBFM      = 75e3
tau                    = 75e-6

## Dataset simulation parameters
dataset               = {}
numFrames_permodsnr   = 2000
frame_length          = 512
transients            = 1000
samples_incrementscale = 0.05
analog_transients     = int(audio_rate * 5)
num_IF_perstream      = 50
digitalsample_len     = frame_length * num_IF_perstream + transients

## Dataset types: 'clean','AWGNOnly','ClockOnly','FadingOnly','AWGNClock','AWGNClock2','All'
datasettype_list = ['AWGNClock2']

## SNR and fading parameters
snr_levels = range(-20, 21, 10)
print("snr_levels:", snr_levels)

delays   = [val_temp * (1e-9) * samp_rate for val_temp in [0, 50, 120, 200, 230, 500, 1600, 2300, 5000]]
mags_dB  = [-1, -1, -1, 0, 0, 0, -3, -5, -7]
mags     = [10 ** (mags_val / 20.0) for mags_val in mags_dB]
fD       = 70
ntaps    = 8
numSinusoids = 8
LOS      = False
Kfactor  = 4

## Clock effects
clockeffects_dict = {}
clockeffects_dict['XOFreq']                = 10e6
clockeffects_dict['XO_standardDeviation']  = 1e-5
clockeffects_dict['XO_maxdeviation']       = 1
clockeffects_dict['LOScalingFactor']       = f_c / clockeffects_dict['XOFreq']
clockeffects_dict['TimetickScalingFactor'] = clockrate / clockeffects_dict['XOFreq']
clockeffects_dict['CFO_standardDeviation'] = clockeffects_dict['XO_standardDeviation'] * clockeffects_dict['LOScalingFactor']
clockeffects_dict['SRO_standardDeviation'] = clockeffects_dict['XO_standardDeviation'] * clockeffects_dict['TimetickScalingFactor']
clockeffects_dict['CFO_maxdeviation']      = clockeffects_dict['XO_maxdeviation'] * clockeffects_dict['LOScalingFactor']
clockeffects_dict['SRO_maxdeviation']      = clockeffects_dict['XO_maxdeviation'] * clockeffects_dict['TimetickScalingFactor']


## Load analog samples once
print("Loading analog samples. Please be patient...")
tb = gr.top_block()
src_cont = source_alphabet("continuous")
snk_cont = blocks.vector_sink_f()
tb.connect(src_cont, snk_cont)
tb.run()

analogdata     = np.array(snk_cont.data(), dtype=np.complex64)
len_analogdata = analogdata.shape[0]
print("Finished loading analog samples.")

seed = 1680000

print("analogdata.shape:", analogdata.shape)
print("datasettype_list:", datasettype_list)

# ── selection indices for single-frame plotting ──
k = 13   # modulation index within flavour
l = 0   # modulation flavour index (0=discrete, 1=continuous)
m = 4  # SNR index

datasettype      = datasettype_list[0]
modulation_flavour = list(transmitters.keys())[l]
modulation_type  = list(transmitters[modulation_flavour])[k]
snr              = snr_levels[m]

print("datasettype       :", datasettype)
print("modulation_flavour:", modulation_flavour)
print("modulation_type   :", modulation_type.modname)
print("snr               :", snr)
print("Available discrete mods:", [t.modname for t in transmitters['discrete']])


# ── helper: instantiate modulator from transmitters_n2 ──
def make_mod(modulation_type):
    """
    Instantiate the correct modulator handling all special-case constructors
    in transmitters_n2.py.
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
    elif mn in ('AM-DSB', 'AM-SSB'):
        return modulation_type(audio_rate, samp_rate)
    else:
        # all digital modulations: BPSK, QPSK, xPSK, xAPSK, PAMx, QAMx, xASK
        return modulation_type(samples_per_symbol, excess_bandwidth)


# ── dataset dict init ──
dataset[(modulation_type.modname, snr)] = np.zeros(
    [numFrames_permodsnr, 2, frame_length], dtype=np.float32)

ct = datetime.datetime.now()
print(f"Generating data for: {modulation_type.modname}, SNR={snr} dB at {ct}")

frame_idx = 0
noise_amp = 10 ** (-snr / 20.0)

while frame_idx < numFrames_permodsnr:

    np.random.seed(seed)

    # ── instantiate modulator ──
    mod = make_mod(modulation_type)                 # ← CHANGED: use helper

    add_block   = blocks.add_vcc(1)
    noise_block = analog.noise_source_c(analog.GR_GAUSSIAN, noise_amp, seed)
    snk         = blocks.vector_sink_c()
    fading_block = channels.selective_fading_model(
        numSinusoids, fD / samp_rate, LOS, Kfactor,
        seed, delays, mags, ntaps)
    tb = gr.top_block()

    # ── source ──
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
    XO_val_len   = digitalsample_len * samples_per_symbol + 10
    XO_val       = np.zeros((XO_val_len,))
    rng          = np.random.default_rng(seed)
    phaseOffsetVal = np.random.uniform(0, 2 * np.pi) + 0.2

    XO_val[0] = clockeffects_dict['XO_standardDeviation'] * np.random.randn() + ferr_bias_XO
    while (XO_val[0] > clockeffects_dict['XO_maxdeviation']) or \
          (XO_val[0] < -clockeffects_dict['XO_maxdeviation']):
        XO_val[0] = clockeffects_dict['XO_standardDeviation'] * np.random.randn() + ferr_bias_XO

    for i in range(1, XO_val_len):
        XO_val[i] = clockeffects_dict['XO_standardDeviation'] * np.random.randn() + XO_val[i - 1]
        while (XO_val[i] > clockeffects_dict['XO_maxdeviation']) or \
              (XO_val[i] < -clockeffects_dict['XO_maxdeviation']):
            XO_val[i] = clockeffects_dict['XO_standardDeviation'] * np.random.randn() + XO_val[i - 1]

    # ── flowgraph by datasettype ──
    if datasettype == 'clean':
        tb.connect(src, mod, snk)
        tb.run()
        samples = np.array(snk.data(), dtype=np.complex64)

    elif datasettype == 'AWGNOnly':
        tb.connect(src, mod)
        tb.connect(noise_block, (add_block, 1))
        tb.connect(mod, (add_block, 0))
        tb.connect(add_block, snk)
        tb.run()
        samples = np.array(snk.data(), dtype=np.complex64)

    elif datasettype == 'ClockOnly':
        tb.connect(src, mod, snk)
        tb.run()
        samples_clean = np.array(snk.data(), dtype=np.complex64)
        samples_SRO   = SROArtifact(samples_clean, XO_val, clockeffects_dict, samp_rate)
        samples_SRO_CFO = CFOArtifact(samples_SRO, XO_val, clockeffects_dict, samp_rate)
        samples       = det_phaseOffset(samples_SRO_CFO, phaseOffsetVal)

    elif datasettype == 'FadingOnly':
        tb.connect(src, mod, fading_block, snk)
        tb.run()
        samples = np.array(snk.data(), dtype=np.complex64)

    elif datasettype == 'AWGNClock':
        tb.connect(src, mod)
        tb.connect(noise_block, (add_block, 1))
        tb.connect(mod, (add_block, 0))
        tb.connect(add_block, snk)
        tb.run()
        samples_awgn    = np.array(snk.data(), dtype=np.complex64)
        samples_SRO     = SROArtifact(samples_awgn, XO_val, clockeffects_dict, samp_rate)
        samples_SRO_CFO = CFOArtifact(samples_SRO, XO_val, clockeffects_dict, samp_rate)
        samples         = det_phaseOffset(samples_SRO_CFO, phaseOffsetVal)

    elif datasettype == 'AWGNClock2':
        # 1) Clean modulation
        tb.connect(src, mod, snk)
        tb.run()
        samples_clean = np.array(snk.data(), dtype=np.complex64)

        # 2) Clock impairments
        samples_SRO     = SROArtifact(samples_clean, XO_val, clockeffects_dict, samp_rate)
        samples_SRO_CFO = CFOArtifact(samples_SRO, XO_val, clockeffects_dict, samp_rate)
        samples_clock   = det_phaseOffset(samples_SRO_CFO, phaseOffsetVal)

        # 3) AWGN
        tb2 = gr.top_block()
        add_block2         = blocks.add_vcc(1)
        noise_block2       = analog.noise_source_c(analog.GR_GAUSSIAN, noise_amp, seed)
        samples_clock_src  = blocks.vector_source_c(samples_clock.tolist(), False, 1, [])
        snk2               = blocks.vector_sink_c()
        tb2.connect(noise_block2,      (add_block2, 1))
        tb2.connect(samples_clock_src, (add_block2, 0))
        tb2.connect(add_block2, snk2)
        tb2.run()
        samples = np.array(snk2.data(), dtype=np.complex64)

    elif datasettype == 'All':
        tb.connect(src, mod, snk)
        tb.run()
        samples_clean     = np.array(snk.data(), dtype=np.complex64)
        samples_SRO       = SROArtifact(samples_clean, XO_val, clockeffects_dict, samp_rate)

        tb2  = gr.top_block()
        snk2 = blocks.vector_sink_c()
        samples_SRO_src_block = blocks.vector_source_c(samples_SRO.tolist(), False, 1, [])
        tb2.connect(samples_SRO_src_block, fading_block, snk2)
        tb2.run()
        samples_SRO_Fading         = np.array(snk2.data(), dtype=np.complex64)
        samples_SRO_Fading_CFO     = CFOArtifact(samples_SRO_Fading, XO_val, clockeffects_dict, samp_rate)
        samples_SRO_Fading_CFO_PO  = det_phaseOffset(samples_SRO_Fading_CFO, phaseOffsetVal)

        tb3  = gr.top_block()
        add_block3  = blocks.add_vcc(1)
        noise_block3 = analog.noise_source_c(analog.GR_GAUSSIAN, noise_amp, seed)
        snk3 = blocks.vector_sink_c()
        samples_all_src = blocks.vector_source_c(samples_SRO_Fading_CFO_PO.tolist(), False, 1, [])
        tb3.connect(noise_block3,    (add_block3, 1))
        tb3.connect(samples_all_src, (add_block3, 0))
        tb3.connect(add_block3, snk3)
        tb3.run()
        samples = np.array(snk3.data(), dtype=np.complex64)

    # remove transients
    samples = samples[transients:]

    len_sampAlleffects = samples.shape[0]
    np.random.seed(seed)
    incr_idx  = np.random.randint(0, int(len_sampAlleffects * samples_incrementscale))
    start_idx = incr_idx

    while (start_idx + frame_length < len_sampAlleffects) and (frame_idx < numFrames_permodsnr):
        frame_allEffects = samples[start_idx:start_idx + frame_length]
        energy           = np.sum(np.abs(frame_allEffects))
        frame_allEffects = frame_allEffects / energy

        dataset[(modulation_type.modname, snr)][frame_idx, 0, :] = np.real(frame_allEffects)
        dataset[(modulation_type.modname, snr)][frame_idx, 1, :] = np.imag(frame_allEffects)

        seed += 1
        np.random.seed(seed)
        incr_idx  = np.random.randint(0, int(len_sampAlleffects * samples_incrementscale))
        start_idx = start_idx + incr_idx + frame_length
        frame_idx += 1


# ── print stats ──
cfo_e = ferr_bias_XO * clockeffects_dict['LOScalingFactor']
print("CFO error introduced (Hz):", cfo_e)
print("XO_val shape             :", XO_val.shape)
print("XO_val_len               :", XO_val_len)
print("ferr_bias_XO             :", ferr_bias_XO)
print("phaseOffsetVal (rad)     :", phaseOffsetVal)
print("samples shape            :", samples.shape)
print("dataset shape            :", dataset[(modulation_type.modname, snr)].shape)


# ── plots ──
# ── plots ──
N   = 500
cfo = XO_val * clockeffects_dict['LOScalingFactor']

# Figure 1: CFO
plt.figure(figsize=(10, 4))
plt.plot(cfo[:N])
plt.title("CFO value")
plt.ylabel("Hz")
plt.xlabel("Sample index")
plt.grid(True)
plt.tight_layout()

# Figure 2: IQ waveform + constellation
fig, axes = plt.subplots(2, 3, figsize=(16, 8))
fig.suptitle(f"{modulation_type.modname}, SNR = {snr} dB — [{datasettype}]", fontsize=13)

if datasettype == 'AWGNClock2':
    sig_list = [
        (samples_clean[transients:transients + N], "Clean"),
        (samples_clock[transients:transients + N], "Clock (SRO+CFO+Phase)"),
        (samples[transients:transients + N],        "Clock + AWGN"),
    ]
elif datasettype == 'All':
    sig_list = [
        (samples_clean[transients:transients + N],          "Clean"),
        (samples_SRO_Fading[transients:transients + N],     "SRO + Fading"),
        (samples[transients:transients + N],                 "All effects"),
    ]
elif datasettype == 'clean':
    sig_list = [
        (samples[transients:transients + N], "Clean"),
        (samples[transients:transients + N], "Clean"),
        (samples[transients:transients + N], "Clean"),
    ]
else:
    sig_list = [
        (samples[transients:transients + N], datasettype),
        (samples[transients:transients + N], datasettype),
        (samples[transients:transients + N], datasettype),
    ]

colors = ['steelblue', 'darkorange', 'green']
t = np.arange(N)

for col, (sig, label) in enumerate(sig_list):
    color = colors[col]

    # Row 0: IQ waveform (Real + Imag overlaid)
    axes[0, col].plot(t, np.real(sig), linewidth=0.8, color=color,       label='I (Real)')
    axes[0, col].plot(t, np.imag(sig), linewidth=0.8, color=color, alpha=0.5,
                      linestyle='--', label='Q (Imag)')
    axes[0, col].set_title(f"{label}")
    axes[0, col].set_xlabel("Sample index")
    axes[0, col].set_ylabel("Amplitude")
    axes[0, col].legend(fontsize=8)
    axes[0, col].grid(True, alpha=0.4)

    # Row 1: IQ constellation scatter
    axes[1, col].scatter(np.real(sig), np.imag(sig),
                         s=2, alpha=0.4, color=color)
    axes[1, col].set_title(f"{label} — Constellation")
    axes[1, col].set_xlabel("I")
    axes[1, col].set_ylabel("Q")
    axes[1, col].set_aspect('equal')
    axes[1, col].grid(True, alpha=0.3)
    axes[1, col].axhline(0, color='k', linewidth=0.5)
    axes[1, col].axvline(0, color='k', linewidth=0.5)

plt.tight_layout()
plt.savefig(
    f"IQ_{datasettype}_{modulation_type.modname}_SNR{snr}_new.pdf",
    format="pdf", dpi=300, bbox_inches="tight")
plt.show()