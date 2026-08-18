from gnuradio import gr, blocks, digital
import numpy as np
import matplotlib.pyplot as plt

# ── parameters ──
K         = 6    # 64-QAM: 6 bits per symbol
SPS       = 4
EXCESS_BW = 0.35

# ── random bits ──
np.random.seed(42)
num_symbols = 500
bits = list(np.random.randint(0, 2, num_symbols * K).astype(np.uint8))

# ── gr-mapper symvals for QAM64 ──
symvals = [
     0, 32,  8, 40,  3, 35, 11, 43,
    48, 16, 56, 24, 51, 19, 59, 27,
    12, 44,  4, 36, 15, 47,  7, 39,
    60, 28, 52, 20, 63, 31, 55, 23,
     2, 34, 10, 42,  1, 33,  9, 41,
    50, 18, 58, 26, 49, 17, 57, 25,
    14, 46,  6, 38, 13, 45,  5, 37,
    62, 30, 54, 22, 61, 29, 53, 21,
]

# ── raw 8x8 grid ──
levels  = [-7, -5, -3, -1, 1, 3, 5, 7]
raw_pts = []
for im in reversed(levels):      # Im: +7 → -7
    for re in levels:             # Re: -7 → +7
        raw_pts.append(complex(re, im))

# apply symvals: bit_pattern i → raw_pts[symvals[i]]
pts = [raw_pts[symvals[i]] for i in range(64)]

print("QAM64 mapped constellation points (first 8):")
for i in range(8):
    print(f"  bit={i:2d} ({i:06b}) → raw[{symvals[i]:2d}] = {pts[i]}")

constellation = digital.constellation_calcdist(pts, [], 4, 1).base()
ideal_pts     = np.array(constellation.points(), dtype=np.complex64)

# ── RRC filter ──
from gnuradio.filter import firdes
from gnuradio import filter as gr_filter
nfilts     = 32
ntaps      = nfilts * 11 * SPS
rrc_taps   = firdes.root_raised_cosine(nfilts, nfilts, 1.0, EXCESS_BW, ntaps)
rrc_filter = gr_filter.pfb_arb_resampler_ccf(SPS, rrc_taps)

# ── flowgraph ──
tb       = gr.top_block()
src      = blocks.vector_source_b(bits, False)
pack     = blocks.pack_k_bits_bb(K)                              # 6 bits → symbol index 0..63
mod      = digital.chunks_to_symbols_bc(constellation.points())
snk_in   = blocks.vector_sink_b()
snk_pack = blocks.vector_sink_b()
snk_sym  = blocks.vector_sink_c()   # before RRC
snk_out  = blocks.vector_sink_c()   # after RRC

tb.connect(src,  snk_in)
tb.connect(src,  pack)
tb.connect(pack, snk_pack)
tb.connect(pack, mod)
tb.connect(mod,  snk_sym)
tb.connect(mod,  rrc_filter, snk_out)
tb.run()

bits_out    = list(snk_in.data())
packed_syms = list(snk_pack.data())
iq_sym      = np.array(snk_sym.data(), dtype=np.complex64)
iq_out      = np.array(snk_out.data(), dtype=np.complex64)

# discard filter tail
iq_out = iq_out[:num_symbols * SPS]

# symbol centers from RRC output
skip = SPS * 5
syms = iq_out[skip + SPS//2 :: SPS]

# ── print stats ──
print(f"\n--- QAM64 (mapper symvals + chunks_to_symbols_bc) ---")
print(f"SPS               : {SPS} samples/symbol")
print(f"Excess BW         : {EXCESS_BW}")
print(f"K                 : {K} bits/symbol")
print(f"Input bits        : {bits_out[:12]}")
print(f"Symbol indices    : {packed_syms[:3]}  (range 0..63)")
print(f"IQ before RRC     : {iq_sym[:3]}")
print(f"IQ output         : {iq_out[:3]}")
print(f"Total bits        : {len(bits_out)}")
print(f"Total symbols     : {len(packed_syms)}")
print(f"Valid IQ samples  : {len(iq_out)}")
print(f"Constellation pts : {len(pts)}")
print(f"Mean power        : {np.mean(np.abs(iq_out)**2):.4f}")

# ── plots ──
m=100
N_plot = min(m+500, len(iq_out))
t      = np.arange(N_plot-m)

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("QAM64 (mapper symvals) — IQ samples and constellation", fontsize=14)

# 1. Real part waveform
axes[0, 0].plot(t, np.real(iq_out[m:N_plot]), linewidth=0.8, color='steelblue')
axes[0, 0].set_title("Real (I) waveform — after RRC")
axes[0, 0].set_xlabel("Sample index")
axes[0, 0].set_ylabel("Amplitude")
axes[0, 0].grid(True, alpha=0.4)

# 2. Imaginary part waveform
axes[0, 1].plot(t, np.imag(iq_out[m:N_plot]), linewidth=0.8, color='darkorange')
axes[0, 1].set_title("Imag (Q) waveform — after RRC")
axes[0, 1].set_xlabel("Sample index")
axes[0, 1].set_ylabel("Amplitude")
axes[0, 1].grid(True, alpha=0.4)

# 3. Before RRC constellation
axes[0, 2].scatter(np.real(iq_sym), np.imag(iq_sym),
                   s=6, alpha=0.5, color='green')
axes[0, 2].set_title("Constellation — before RRC\n(raw symbol centers)")
axes[0, 2].set_xlabel("I"); axes[0, 2].set_ylabel("Q")
axes[0, 2].set_aspect('equal'); axes[0, 2].grid(True, alpha=0.3)
axes[0, 2].axhline(0, color='k', linewidth=0.5)
axes[0, 2].axvline(0, color='k', linewidth=0.5)

# 4. All RRC samples (blurred)
axes[1, 0].scatter(np.real(iq_out), np.imag(iq_out),
                   s=1, alpha=0.2, color='steelblue')
axes[1, 0].set_title("Constellation — all RRC samples\n(blurred by pulse shaping)")
axes[1, 0].set_xlabel("I"); axes[1, 0].set_ylabel("Q")
axes[1, 0].set_aspect('equal'); axes[1, 0].grid(True, alpha=0.3)
axes[1, 0].axhline(0, color='k', linewidth=0.5)
axes[1, 0].axvline(0, color='k', linewidth=0.5)

# 5. Symbol centers from RRC output
axes[1, 1].scatter(np.real(syms), np.imag(syms),
                   s=6, alpha=0.5, color='darkorange')
axes[1, 1].set_title("Constellation — symbol centers\n(downsampled from RRC output)")
axes[1, 1].set_xlabel("I"); axes[1, 1].set_ylabel("Q")
axes[1, 1].set_aspect('equal'); axes[1, 1].grid(True, alpha=0.3)
axes[1, 1].axhline(0, color='k', linewidth=0.5)
axes[1, 1].axvline(0, color='k', linewidth=0.5)

# 6. Ideal pts vs symbol centers
axes[1, 2].scatter(np.real(ideal_pts), np.imag(ideal_pts),
                   s=40, color='red', zorder=3,
                   label='Ideal pts', marker='x')
axes[1, 2].scatter(np.real(syms), np.imag(syms),
                   s=6, alpha=0.4, color='steelblue',
                   label='Symbol centers')
axes[1, 2].set_title("Ideal pts vs symbol centers\n(should overlap)")
axes[1, 2].set_xlabel("I"); axes[1, 2].set_ylabel("Q")
axes[1, 2].set_aspect('equal'); axes[1, 2].grid(True, alpha=0.3)
axes[1, 2].axhline(0, color='k', linewidth=0.5)
axes[1, 2].axvline(0, color='k', linewidth=0.5)
axes[1, 2].legend(markerscale=3, fontsize=9)

plt.tight_layout()
plt.savefig("qam64_mapper_symvals.png", dpi=150)
plt.show()
print("Saved: qam64_mapper_symvals.png")