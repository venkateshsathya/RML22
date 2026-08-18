from gnuradio import gr, blocks, digital
import numpy as np
import matplotlib.pyplot as plt

# 128-QAM: 7 bits per symbol
K = 7
SPS = 2
EXCESS_BW = 0.35

# generate random bits
np.random.seed(42)
num_symbols = 500
bits = list(np.random.randint(0, 2, num_symbols * K).astype(np.uint8))

# 128-QAM constellation points
levels = [-11, -9, -7, -5, -3, -1, 1, 3, 5, 7, 9, 11]
corner_thresh = 8
const_points_128qam = [
    complex(re, im)
    for im in reversed(levels)
    for re in levels
    if not (abs(re) > corner_thresh and abs(im) > corner_thresh)
]
print(f"Constellation points: {len(const_points_128qam)}")

constellation = digital.constellation_calcdist(
    const_points_128qam, [], 4, 1
).base()

# RRC filter
from gnuradio.filter import firdes
from gnuradio import filter
nfilts    = 32
ntaps     = nfilts * 11 * SPS
rrc_taps  = firdes.root_raised_cosine(nfilts, nfilts, 1.0, EXCESS_BW, ntaps)
rrc_filter = filter.pfb_arb_resampler_ccf(SPS, rrc_taps)

tb      = gr.top_block()
src     = blocks.vector_source_b(bits, False)
pack    = blocks.pack_k_bits_bb(K)
mod     = digital.chunks_to_symbols_bc(constellation.points())
snk_sym = blocks.vector_sink_c()   # before RRC (symbol centers)
snk_out = blocks.vector_sink_c()   # after RRC

tb.connect(src, pack, mod)
tb.connect(mod, snk_sym)
tb.connect(mod, rrc_filter, snk_out)
tb.run()

iq_sym = np.array(snk_sym.data(), dtype=np.complex64)   # symbol centers
iq_out = np.array(snk_out.data(), dtype=np.complex64)   # after RRC

# discard filter tail
iq_out = iq_out[:num_symbols * SPS]

# symbol centers from RRC output (downsample)
skip   = SPS * 5   # skip initial filter transient
syms   = iq_out[skip + SPS//2 :: SPS]  # sample at symbol centers

# true constellation points (normalized)
pts    = np.array(constellation.points(), dtype=np.complex64)

# ── PLOTS ──
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("128-QAM IQ samples and constellation", fontsize=14)

N_plot = min(200, len(iq_out))
t      = np.arange(N_plot)

# 1. Real part waveform
axes[0, 0].plot(t, np.real(iq_out[:N_plot]), linewidth=0.8, color='steelblue')
axes[0, 0].set_title("Real (I) waveform — after RRC")
axes[0, 0].set_xlabel("Sample index")
axes[0, 0].set_ylabel("Amplitude")
axes[0, 0].grid(True, alpha=0.4)

# 2. Imaginary part waveform
axes[0, 1].plot(t, np.imag(iq_out[:N_plot]), linewidth=0.8, color='darkorange')
axes[0, 1].set_title("Imag (Q) waveform — after RRC")
axes[0, 1].set_xlabel("Sample index")
axes[0, 1].set_ylabel("Amplitude")
axes[0, 1].grid(True, alpha=0.4)

# 3. Amplitude |IQ|
axes[0, 2].plot(t, np.abs(iq_out[:N_plot]), linewidth=0.8, color='green')
axes[0, 2].set_title("|IQ| amplitude — after RRC")
axes[0, 2].set_xlabel("Sample index")
axes[0, 2].set_ylabel("|IQ|")
axes[0, 2].grid(True, alpha=0.4)

# 4. Constellation — all RRC samples (shows ISI blur)
axes[1, 0].scatter(np.real(iq_out), np.imag(iq_out),
                   s=1, alpha=0.2, color='steelblue')
axes[1, 0].set_title("Constellation — all RRC samples\n(blurred by pulse shaping)")
axes[1, 0].set_xlabel("I"); axes[1, 0].set_ylabel("Q")
axes[1, 0].set_aspect('equal'); axes[1, 0].grid(True, alpha=0.3)
axes[1, 0].axhline(0, color='k', linewidth=0.5)
axes[1, 0].axvline(0, color='k', linewidth=0.5)

# 5. Constellation — symbol centers only (clean)
axes[1, 1].scatter(np.real(syms), np.imag(syms),
                   s=6, alpha=0.5, color='darkorange')
axes[1, 1].set_title("Constellation — symbol centers only\n(downsampled, no ISI)")
axes[1, 1].set_xlabel("I"); axes[1, 1].set_ylabel("Q")
axes[1, 1].set_aspect('equal'); axes[1, 1].grid(True, alpha=0.3)
axes[1, 1].axhline(0, color='k', linewidth=0.5)
axes[1, 1].axvline(0, color='k', linewidth=0.5)

# 6. True constellation points (reference grid)
axes[1, 2].scatter(np.real(pts), np.imag(pts),
                   s=30, color='red', zorder=3, label='Ideal pts')
axes[1, 2].scatter(np.real(syms), np.imag(syms),
                   s=6, alpha=0.4, color='steelblue', label='Symbol centers')
axes[1, 2].set_title("Ideal pts vs symbol centers\n(should overlap)")
axes[1, 2].set_xlabel("I"); axes[1, 2].set_ylabel("Q")
axes[1, 2].set_aspect('equal'); axes[1, 2].grid(True, alpha=0.3)
axes[1, 2].axhline(0, color='k', linewidth=0.5)
axes[1, 2].axvline(0, color='k', linewidth=0.5)
axes[1, 2].legend(markerscale=3, fontsize=9)

plt.tight_layout()
plt.savefig("128qam_iq_constellation.png", dpi=150)
plt.show()
print("Saved: 128qam_iq_constellation.png")