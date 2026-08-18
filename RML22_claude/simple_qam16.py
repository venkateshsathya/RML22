from gnuradio import gr, digital, blocks
import numpy as np
import matplotlib.pyplot as plt

# --- define 16QAM constellation ---
constellation = digital.constellation_16qam().base()
pts = constellation.points()
pts_np = np.array(pts)

print("16QAM points (16 total):")
for i, p in enumerate(pts):
    print(f"  index={i:2d} ({i:04b})  →  {p.real:+.4f}{p.imag:+.4f}j")

# --- map symbol indices → IQ points ---
tb  = gr.top_block()
symbol_indices = list(range(16))
src = blocks.vector_source_b(symbol_indices, False)
mod = digital.chunks_to_symbols_bc(pts)
snk = blocks.vector_sink_c()
tb.connect(src, mod, snk)
tb.run()

samples = np.array(snk.data())
print(f"\nMean power : {np.mean(np.abs(samples)**2):.4f}")
print(f"Max  |IQ|  : {np.max(np.abs(samples)):.4f}")

# --- now run with random bits through full transmitter chain ---
np.random.seed(42)
bits = np.random.randint(0, 2, 4000).astype(np.int8)

tb2  = gr.top_block()
src2 = blocks.vector_source_b(bits.tolist(), False)
repack = blocks.unpacked_to_packed_bb(
    constellation.bits_per_symbol(), gr.GR_MSB_FIRST)
mod2 = digital.chunks_to_symbols_bc(pts)
snk2 = blocks.vector_sink_c()
tb2.connect(src2, repack, mod2, snk2)
tb2.run()
symbols = np.array(snk2.data())

# ===================== PLOTS =====================
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("16QAM — constellation_16qam() analysis", fontsize=14)

# --- 1. Constellation points with index labels ---
ax = axes[0, 0]
ax.scatter(pts_np.real, pts_np.imag, s=120, color='steelblue', zorder=3)
for i, p in enumerate(pts_np):
    ax.annotate(f"{i}\n({i:04b})",
                xy=(p.real, p.imag),
                xytext=(p.real + 0.05, p.imag + 0.05),
                fontsize=7, color='darkblue')
ax.axhline(0, color='k', linewidth=0.5)
ax.axvline(0, color='k', linewidth=0.5)
ax.set_title("Constellation points\n(index + bit pattern)")
ax.set_xlabel("I"); ax.set_ylabel("Q")
ax.set_aspect('equal')
ax.grid(True, alpha=0.3)

# --- 2. Real part of each symbol index ---
ax = axes[0, 1]
ax.stem(range(16), pts_np.real)
ax.set_title("Real part per symbol index")
ax.set_xlabel("Symbol index")
ax.set_ylabel("Re(IQ)")
ax.set_xticks(range(16))
ax.grid(True, alpha=0.3)

# --- 3. Imaginary part of each symbol index ---
ax = axes[0, 2]
ax.stem(range(16), pts_np.imag)
ax.set_title("Imaginary part per symbol index")
ax.set_xlabel("Symbol index")
ax.set_ylabel("Im(IQ)")
ax.set_xticks(range(16))
ax.grid(True, alpha=0.3)

# --- 4. Symbol scatter from random bits ---
ax = axes[1, 0]
ax.scatter(symbols.real, symbols.imag, s=4, alpha=0.3, color='steelblue')
ax.axhline(0, color='k', linewidth=0.5)
ax.axvline(0, color='k', linewidth=0.5)
ax.set_title("Constellation scatter\n(random bits, no pulse shaping)")
ax.set_xlabel("I"); ax.set_ylabel("Q")
ax.set_aspect('equal')
ax.grid(True, alpha=0.3)

# --- 5. Symbol amplitude distribution ---
ax = axes[1, 1]
ax.hist(np.abs(symbols), bins=30, color='steelblue', edgecolor='white')
ax.set_title("Symbol amplitude distribution |IQ|")
ax.set_xlabel("|IQ|")
ax.set_ylabel("Count")
ax.grid(True, alpha=0.3)
ax.axvline(np.mean(np.abs(symbols)), color='red',
           linewidth=1.5, linestyle='--', label=f'mean={np.mean(np.abs(symbols)):.3f}')
ax.legend()

# --- 6. Power per symbol index ---
ax = axes[1, 2]
power_per_idx = np.abs(pts_np)**2
ax.bar(range(16), power_per_idx, color='steelblue', edgecolor='white')
ax.axhline(np.mean(power_per_idx), color='red',
           linewidth=1.5, linestyle='--',
           label=f'mean power={np.mean(power_per_idx):.3f}')
ax.set_title("Power per symbol index |IQ|²")
ax.set_xlabel("Symbol index")
ax.set_ylabel("Power")
ax.set_xticks(range(16))
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("qam16_chunks_analysis.png", dpi=150)
plt.show()
print("Saved: qam16_chunks_analysis.png")