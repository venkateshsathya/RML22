from gnuradio import gr, blocks, digital, filter
from gnuradio.filter import firdes
import numpy as np
import matplotlib.pyplot as plt

# ── parameters ──
K         = 6    # 64-QAM: 6 bits per symbol
SPS       = 4
EXCESS_BW = 0.35

# ── random bits (unpacked, 0 or 1) ──
np.random.seed(42)
num_symbols = 500
bits = list(np.random.randint(0, 2, num_symbols * K).astype(np.uint8))

# ── symvals from transmitters.py ──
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

# ── raw 8x8 grid → apply symvals → constellation points ──
levels  = [-7, -5, -3, -1, 1, 3, 5, 7]
raw_pts = []
for im in reversed(levels):
    for re in levels:
        raw_pts.append(complex(re, im))

# bit_pattern i → raw_pts[symvals[i]]
pts = [raw_pts[symvals[i]] for i in range(64)]

constellation = digital.constellation_calcdist(pts, [], 4, 1).base()

# ── generic_mod (includes RRC internally) ──
mod = digital.generic_mod(
    constellation=constellation,
    differential=False,
    samples_per_symbol=SPS,
    pre_diff_code=False,
    excess_bw=EXCESS_BW,
    verbose=False,
    log=False)

# ── flowgraph ──
# generic_mod expects packed bytes → pack 8 unpacked bits → 1 byte
tb       = gr.top_block()
src      = blocks.vector_source_b(bits, False)
pack     = blocks.pack_k_bits_bb(8)    # unpacked bits → packed bytes
snk_in   = blocks.vector_sink_b()
snk_pack = blocks.vector_sink_b()
snk_out  = blocks.vector_sink_c()

tb.connect(src,  snk_in)              # tap raw bits
tb.connect(src,  pack)                # src → pack
tb.connect(pack, snk_pack)            # tap packed bytes
tb.connect(pack, mod, snk_out)        # pack → generic_mod → IQ out
tb.run()

bits_out     = list(snk_in.data())
packed_bytes = list(snk_pack.data())
iq_out       = np.array(snk_out.data(), dtype=np.complex64)

# discard filter tail
iq_out = iq_out[:num_symbols * SPS]

# symbol centers from RRC output
skip = SPS * 5
syms = iq_out[skip + SPS//2 :: SPS]

# ideal constellation points (normalized)
ideal_pts = np.array(constellation.points(), dtype=np.complex64)

# ── print stats ──
print(f"\n--- QAM64 (generic_mod) ---")
print(f"SPS               : {SPS} samples/symbol")
print(f"Excess BW         : {EXCESS_BW}")
print(f"K                 : {K} bits/symbol")
print(f"Input bits        : {bits_out[:12]}")
print(f"Packed bytes      : {packed_bytes[:3]}")
print(f"IQ output         : {iq_out[:3]}")
print(f"Total bits        : {len(bits_out)}")
print(f"Total packed bytes: {len(packed_bytes)}")
print(f"Valid IQ samples  : {len(iq_out)}")
print(f"Constellation pts : {len(pts)}")
print(f"Mean power        : {np.mean(np.abs(iq_out)**2):.4f}")

# ── plots ──
m      = 100
N_plot = min(m + 500, len(iq_out))
t      = np.arange(N_plot - m)

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("QAM64 (generic_mod) — IQ samples and constellation", fontsize=14)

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

# 3. Ideal constellation points
axes[0, 2].scatter(np.real(ideal_pts), np.imag(ideal_pts),
                   s=30, color='red', zorder=3, marker='x')
axes[0, 2].set_title("Ideal constellation points\n(normalized)")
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

# 6. Ideal pts vs symbol centers overlay
axes[1, 2].scatter(np.real(ideal_pts), np.imag(ideal_pts),
                   s=40, color='red', zorder=3,
                   label='Ideal pts', marker='x')
axes[1, 2].scatter(np.real(syms), np.imag(syms),
                   s=6, alpha=0.4, color='steelblue',
                   label='After RRC (sym centers)')
axes[1, 2].set_title("Ideal pts vs symbol centers\n(should overlap)")
axes[1, 2].set_xlabel("I"); axes[1, 2].set_ylabel("Q")
axes[1, 2].set_aspect('equal'); axes[1, 2].grid(True, alpha=0.3)
axes[1, 2].axhline(0, color='k', linewidth=0.5)
axes[1, 2].axvline(0, color='k', linewidth=0.5)
axes[1, 2].legend(markerscale=3, fontsize=9)

plt.tight_layout()
plt.savefig("qam64_generic_mod.png", dpi=150)
plt.show()
print("Saved: qam64_generic_mod.png")