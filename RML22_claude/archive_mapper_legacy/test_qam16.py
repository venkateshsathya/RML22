import numpy as np
import matplotlib.pyplot as plt
from gnuradio import gr, digital, blocks

import sys
sys.path.append('/media/database/kskim_db/AMR-Benchmark/RML22/RML22_code/')
from transmitters_n2 import transmitter_qam16, transmitter_qam16_n
from transmitters     import transmitter_qam16 as transmitter_qam16_mapper

# --- parameters ---
SPS       = 4       # samples_per_symbol
EXCESS_BW = 0.35
N_PLOT    = 1000     # samples to plot for waveform
N_BITS    = 40000    # enough bits to get many symbols
N_BYTES   = N_BITS // 8

# --- generate bits ---
np.random.seed(42)
bits = np.random.randint(0, 2, N_BITS).astype(np.int8)
#bytes = np.random.randint(0, 256, N_BYTES).astype(np.uint8)
print("bits.shape  :", bits.shape)
print("bits[:20]   :", bits[:20*8])
#print("rand_bytes.shape :", bytes.shape)
#print("rand_bytes[:20]  :", bytes[:20])



def run_transmitter_bit(mod_class, bits, samples_per_symbol=SPS, excess_bw=EXCESS_BW):
    tb  = gr.top_block()
    src = blocks.vector_source_b(bits.tolist(), False)
    mod = mod_class(samples_per_symbol=samples_per_symbol, excess_bw=excess_bw)
    snk = blocks.vector_sink_c()
    snk_bits = blocks.vector_sink_b()  # ← sink for input bits

    tb.connect(src, mod, snk)
    tb.connect(src, snk_bits)          # ← tap bits before modulator
    tb.run()

    samples = np.array(snk.data(), dtype=np.complex64)
    bits_out = np.array(snk_bits.data(), dtype=np.uint8)  # ← uint8 not complex64
    return samples, bits_out

def symbol_centers(s, sps, skip_symbols=10):
    """Extract symbol-center samples, skipping initial transient."""
    start = sps * skip_symbols + sps // 2
    return s[start::sps]

transmitters = { 
    "qam16 (digital)" : transmitter_qam16,
    #"qam16_n": transmitter_qam16_n,
    "qam16"  : transmitter_qam16_mapper,
}

# --- run all transmitters ---
signals = {}
in1 = {}
for name, cls in transmitters.items():
    if name=="qam16_n" or name=="qam16 (digital)": 
        s, s1 = run_transmitter_bit(cls, bits)
        signals[name] = s
        in1[name] = s1
        print(f"\n--- {name} ---")
        print(f"  Total samples  : {len(s)}")
        print(f"  Total bytes     : {len(s1)}")
        print(f"  Real range     : {s.real.min():.4f} to {s.real.max():.4f}")
        print(f"  Imag range     : {s.imag.min():.4f} to {s.imag.max():.4f}")
        print(f"  Mean power     : {np.mean(np.abs(s)**2):.4f}")
        print(f"  First 5 IQ     : {s[:5]}")
        print(f"  First 20 bits  : {s1[:32//8]}")
        #print(f"  Unique bits    : {np.unique(s1)}")          # should be [0, 1]
        print(f"  Bit balance    : {np.mean(s1):.4f}")        # should be ~0.5
        print(f"  Samples/bit    : {len(s)/len(s1):.2f}")     # = sps / bits_per_symbol

    #elif name=="qam16 (digital)" :
    #    s, s1 = run_transmitter_byte(cls, bytes)
    else:
        s, s1 = run_transmitter_bit(cls, bits)
        signals[name] = s
        in1[name] = s1
        print(f"\n--- {name} ---")
        print(f"  Total samples  : {len(s)}")
        print(f"  Total bits     : {len(s1)}")
        print(f"  Real range     : {s.real.min():.4f} to {s.real.max():.4f}")
        print(f"  Imag range     : {s.imag.min():.4f} to {s.imag.max():.4f}")
        print(f"  Mean power     : {np.mean(np.abs(s)**2):.4f}")
        print(f"  First 5 IQ     : {s[:5]}")
        print(f"  First 20 bits  : {s1[:32]}")
        #print(f"  Unique bits    : {np.unique(s1)}")          # should be [0, 1]
        print(f"  Bit balance    : {np.mean(s1):.4f}")        # should be ~0.5
        print(f"  Samples/bit    : {len(s)/len(s1):.2f}")     # = sps / bits_per_symbol

  

# --- plot: 4 rows x 3 cols ---
colors = ['steelblue', 'darkorange', 'green']
fig, axes = plt.subplots(3, 3, figsize=(18, 16))
fig.suptitle("QAM16 comparison: digital / digital_n / mapper", fontsize=13)
m=500
for col, (name, s) in enumerate(signals.items()):
    color   = colors[col]
    syms    = symbol_centers(s, SPS)   # symbol-center samples for constellation

    # Row 0: Real part (waveform)
    axes[0, col].plot(np.real(s[m:N_PLOT]), linewidth=0.8, color=color)
    axes[0, col].set_title(f"{name}\nReal (I)")
    axes[0, col].set_ylabel("Amplitude")
    axes[0, col].grid(True, alpha=0.4)

    # Row 1: Imaginary part (waveform)
    axes[1, col].plot(np.imag(s[m:N_PLOT]), linewidth=0.8, color=color)
    axes[1, col].set_title(f"{name}\nImag (Q)")
    axes[1, col].set_ylabel("Amplitude")
    axes[1, col].grid(True, alpha=0.4)

    # Row 2: Constellation — symbol centers only
    axes[2, col].scatter(np.real(syms), np.imag(syms),
                         s=8, alpha=0.5, color=color)
    axes[2, col].set_title(f"{name}\nConstellation (symbol centers)")
    axes[2, col].set_xlabel("I"); axes[2, col].set_ylabel("Q")
    axes[2, col].set_aspect('equal')
    axes[2, col].grid(True, alpha=0.4)
    axes[2, col].axhline(0, color='k', linewidth=0.5)
    axes[2, col].axvline(0, color='k', linewidth=0.5)
    # annotate number of unique clusters found
    unique = len(set(zip(np.round(np.real(syms), 1),
                         np.round(np.imag(syms), 1))))
    axes[2, col].set_xlabel(f"I  (clusters≈{unique})")

plt.show()