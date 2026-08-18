from gnuradio import gr, blocks, digital, filter
from gnuradio.filter import firdes
import mapper
import numpy as np
import matplotlib.pyplot as plt
import sys

sys.path.append('/media/database/kskim_db/AMR-Benchmark/RML22/RML22_code/')
from transmitters     import transmitter_qam64 as transmitter_qam64_mapper   # mapper version
from transmitters_new import transmitter_qam64 as transmitter_qam64_digital  # digital version

# ── parameters ──
K         = 6    # 64-QAM: 6 bits per symbol
SPS       = 2
EXCESS_BW = 0.35

# ── same random bits for both ──
np.random.seed(42)
num_symbols = 500
bits = list(np.random.randint(0, 2, num_symbols * K).astype(np.uint8))

# ════════════════════════════════════════════
# run transmitter helper
# ════════════════════════════════════════════
def run_transmitter(tx_class, bits, sps, excess_bw):
    tb   = gr.top_block()
    src  = blocks.vector_source_b(bits, False)
    tx   = tx_class(sps, excess_bw)
    snk  = blocks.vector_sink_c()
    tb.connect(src, tx, snk)
    tb.run()
    return np.array(snk.data(), dtype=np.complex64)

# ════════════════════════════════════════════
# run both transmitters
# ════════════════════════════════════════════
iq1_out = run_transmitter(transmitter_qam64_mapper,  bits, SPS, EXCESS_BW)
iq2_out = run_transmitter(transmitter_qam64_digital, bits, SPS, EXCESS_BW)

# discard filter tail
iq1_out = iq1_out[:num_symbols * SPS]
iq2_out = iq2_out[:num_symbols * SPS]

# symbol centers
skip = SPS * 5
syms1 = iq1_out[skip + SPS//2 :: SPS]
syms2 = iq2_out[skip + SPS//2 :: SPS]

# ════════════════════════════════════════════
# numerical comparison
# ════════════════════════════════════════════
min_len = min(len(iq1_out), len(iq2_out))
s1      = iq1_out[:min_len]
s2      = iq2_out[:min_len]
diff    = np.abs(s1 - s2)

print("=" * 55)
print(f"  transmitters.py  vs  transmitters_new.py")
print(f"  (mapper.mapper)      (chunks_to_symbols_bc)")
print("=" * 55)
print(f"SPS               : {SPS}")
print(f"Excess BW         : {EXCESS_BW}")
print(f"K                 : {K} bits/symbol")
print(f"IQ mapper  [:3]   : {s1[:3]}")
print(f"IQ digital [:3]   : {s2[:3]}")
print(f"Max  diff         : {diff.max():.6f}")
print(f"Mean diff         : {diff.mean():.6f}")
print(f"Are equal (1e-4)  : {np.allclose(s1, s2, atol=1e-4)}")
print(f"Mean power mapper : {np.mean(np.abs(s1)**2):.4f}")
print(f"Mean power digital: {np.mean(np.abs(s2)**2):.4f}")
print("=" * 55)

print("\n--- Transform checks ---")
for label, transform in [
    ("s2 ==  s1       ", s1),
    ("s2 == -s1       ", -s1),
    ("s2 ==  conj(s1) ", np.conj(s1)),
    ("s2 == -conj(s1) ", -np.conj(s1)),
    ("s2 ==  s1*j     ", s1 * 1j),
    ("s2 ==  s1*(-j)  ", s1 * -1j),
]:
    print(f"  {label}: {np.allclose(transform, s2, atol=1e-4)}")

# ════════════════════════════════════════════
# plots
# ════════════════════════════════════════════
m      = 100
N_plot = min(m + 500, len(iq1_out), len(iq2_out))
t      = np.arange(N_plot - m)

fig, axes = plt.subplots(4, 3, figsize=(18, 20))
fig.suptitle(
    "QAM64: transmitters.py (mapper) vs transmitters_new.py (digital)",
    fontsize=14)

# ── Row 0: mapper waveforms + constellation ──
axes[0, 0].plot(t, np.real(iq1_out[m:N_plot]), linewidth=0.8, color='steelblue')
axes[0, 0].set_title("mapper — Real (I) after RRC")
axes[0, 0].set_xlabel("Sample index"); axes[0, 0].set_ylabel("Amplitude")
axes[0, 0].grid(True, alpha=0.4)

axes[0, 1].plot(t, np.imag(iq1_out[m:N_plot]), linewidth=0.8, color='darkorange')
axes[0, 1].set_title("mapper — Imag (Q) after RRC")
axes[0, 1].set_xlabel("Sample index"); axes[0, 1].set_ylabel("Amplitude")
axes[0, 1].grid(True, alpha=0.4)

axes[0, 2].scatter(np.real(syms1), np.imag(syms1), s=6, alpha=0.5, color='steelblue')
axes[0, 2].set_title("mapper — Symbol centers")
axes[0, 2].set_xlabel("I"); axes[0, 2].set_ylabel("Q")
axes[0, 2].set_aspect('equal'); axes[0, 2].grid(True, alpha=0.3)
axes[0, 2].axhline(0, color='k', linewidth=0.5)
axes[0, 2].axvline(0, color='k', linewidth=0.5)

# ── Row 1: digital waveforms + constellation ──
axes[1, 0].plot(t, np.real(iq2_out[m:N_plot]), linewidth=0.8, color='steelblue')
axes[1, 0].set_title("digital — Real (I) after RRC")
axes[1, 0].set_xlabel("Sample index"); axes[1, 0].set_ylabel("Amplitude")
axes[1, 0].grid(True, alpha=0.4)

axes[1, 1].plot(t, np.imag(iq2_out[m:N_plot]), linewidth=0.8, color='darkorange')
axes[1, 1].set_title("digital — Imag (Q) after RRC")
axes[1, 1].set_xlabel("Sample index"); axes[1, 1].set_ylabel("Amplitude")
axes[1, 1].grid(True, alpha=0.4)

axes[1, 2].scatter(np.real(syms2), np.imag(syms2), s=6, alpha=0.5, color='darkorange')
axes[1, 2].set_title("digital — Symbol centers")
axes[1, 2].set_xlabel("I"); axes[1, 2].set_ylabel("Q")
axes[1, 2].set_aspect('equal'); axes[1, 2].grid(True, alpha=0.3)
axes[1, 2].axhline(0, color='k', linewidth=0.5)
axes[1, 2].axvline(0, color='k', linewidth=0.5)

# ── Row 2: overlay constellations ──
axes[2, 0].scatter(np.real(syms1), np.imag(syms1),
                   s=20, alpha=0.5, color='steelblue', label='mapper')
axes[2, 0].scatter(np.real(syms2), np.imag(syms2),
                   s=6,  alpha=0.5, color='darkorange', label='digital')
axes[2, 0].set_title("Constellation overlay\n(should overlap if equal)")
axes[2, 0].set_xlabel("I"); axes[2, 0].set_ylabel("Q")
axes[2, 0].set_aspect('equal'); axes[2, 0].grid(True, alpha=0.3)
axes[2, 0].axhline(0, color='k', linewidth=0.5)
axes[2, 0].axvline(0, color='k', linewidth=0.5)
axes[2, 0].legend(markerscale=3, fontsize=9)

axes[2, 1].plot(t, np.real(iq1_out[m:N_plot]),
                linewidth=0.8, color='steelblue', alpha=0.7, label='mapper')
axes[2, 1].plot(t, np.real(iq2_out[m:N_plot]),
                linewidth=0.8, color='darkorange', alpha=0.7,
                linestyle='--', label='digital')
axes[2, 1].set_title("Real (I) overlay — mapper vs digital")
axes[2, 1].set_xlabel("Sample index"); axes[2, 1].set_ylabel("Amplitude")
axes[2, 1].legend(); axes[2, 1].grid(True, alpha=0.4)

axes[2, 2].plot(t, np.imag(iq1_out[m:N_plot]),
                linewidth=0.8, color='steelblue', alpha=0.7, label='mapper')
axes[2, 2].plot(t, np.imag(iq2_out[m:N_plot]),
                linewidth=0.8, color='darkorange', alpha=0.7,
                linestyle='--', label='digital')
axes[2, 2].set_title("Imag (Q) overlay — mapper vs digital")
axes[2, 2].set_xlabel("Sample index"); axes[2, 2].set_ylabel("Amplitude")
axes[2, 2].legend(); axes[2, 2].grid(True, alpha=0.4)

# ── Row 3: difference ──
axes[3, 0].plot(diff[:500], linewidth=0.8, color='red')
axes[3, 0].set_title("|mapper - digital| difference")
axes[3, 0].set_xlabel("Sample index"); axes[3, 0].set_ylabel("|diff|")
axes[3, 0].grid(True, alpha=0.4)

axes[3, 1].plot(np.real(s1[:500] - s2[:500]), linewidth=0.8, color='purple')
axes[3, 1].set_title("Real diff (mapper - digital)")
axes[3, 1].set_xlabel("Sample index"); axes[3, 1].set_ylabel("Re(diff)")
axes[3, 1].grid(True, alpha=0.4)

axes[3, 2].plot(np.imag(s1[:500] - s2[:500]), linewidth=0.8, color='green')
axes[3, 2].set_title("Imag diff (mapper - digital)")
axes[3, 2].set_xlabel("Sample index"); axes[3, 2].set_ylabel("Im(diff)")
axes[3, 2].grid(True, alpha=0.4)

plt.tight_layout()
plt.savefig("qam64_transmitters_comparison.png", dpi=150)
plt.show()
print("Saved: qam64_transmitters_comparison.png")