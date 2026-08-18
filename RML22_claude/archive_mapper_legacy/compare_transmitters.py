
import numpy as np
from gnuradio import gr, digital, blocks
import mapper  # gr-mapper
from transmitters     import transmitter_qam16 as transmitter_qam16_mapper   # gr-mapper version
from transmitters_new import transmitter_qam16 as transmitter_qam16_digital  # gr-digital version
def compare_transmitters(tx_class1, tx_class2, num_samples=1000, seed=42,
                         samples_per_symbol=2, excess_bw=0.35):

    np.random.seed(seed)
    bits = np.random.randint(0, 2, num_samples).astype(np.int8)

    def run_transmitter(tx_class):
        tb = gr.top_block()
        src  = blocks.vector_source_b(bits.tolist(), False)
        tx   = tx_class(samples_per_symbol, excess_bw)
        snk  = blocks.vector_sink_c()
        tb.connect(src, tx, snk)
        tb.run()
        return np.array(snk.data())

    samples1 = run_transmitter(tx_class1)
    samples2 = run_transmitter(tx_class2)

    min_len = min(len(samples1), len(samples2))
    s1 = samples1[:min_len]
    s2 = samples2[:min_len]

    print("bits[:10]", bits[:10])
    print("\ns1[:10]:\n", s1[:10])
    print("\ns2[:10]:\n", s2[:10])

    # --- exhaustive rotation/reflection checks ---
    transforms = {
        "s2 == s1          " : s1,
        "s2 == -s1         " : -s1,
        "s2 == conj(s1)    " : np.conj(s1),
        "s2 == -conj(s1)   " : -np.conj(s1),
        "s2 == s1*j        " : s1*1j,
        "s2 == s1*(-j)     " : s1*(-1j),
        "s2 == conj(s1)*j  " : np.conj(s1)*1j,
        "s2 == conj(s1)*(-j)" : np.conj(s1)*(-1j),
    }
    print("\n--- Transform checks ---")
    for name, transformed in transforms.items():
        match = np.allclose(transformed, s2, atol=1e-4)
        print(f"  {name} : {match}")

    # --- also check transmitter_mapper internals ---
    print("\n--- transmitter_mapper base class check ---")
    print("Does tx_class1 use unpacked_to_packed_bb?")
    tx1 = tx_class1(samples_per_symbol, excess_bw)
    tx2 = tx_class2(samples_per_symbol, excess_bw)
    print("TX1 type:", type(tx1))
    print("TX2 type:", type(tx2))

    # --- check with single known symbol ---
    print("\n--- Single symbol test ---")
    # send 4 zeros = bit pattern 0000 -> should map to (1-3j) per gr-mapper
    test_bits = [0]*100
    def run_single(tx_class):
        tb = gr.top_block()
        src = blocks.vector_source_b(test_bits, False)
        tx  = tx_class(samples_per_symbol, excess_bw)
        snk = blocks.vector_sink_c()
        tb.connect(src, tx, snk)
        tb.run()
        return np.array(snk.data())

    s1_single = run_single(tx_class1)
    s2_single = run_single(tx_class2)
    print(f"TX1 all-zeros output (first 5): {s1_single[:5]}")
    print(f"TX2 all-zeros output (first 5): {s2_single[:5]}")
    print(f"Expected symbol for 0000: (1-3j) normalized")

    are_equal = np.allclose(s1, s2, atol=1e-5)
    print(f"\nAre equal (atol=1e-5) : {are_equal}")
    return are_equal


def analyze_mapper_qam16():
    """
    Reconstruct what gr-mapper QAM16 constellation looks like.
    mapper.QAM16 uses standard 16QAM grid with this symbol mapping:
    [2,6,14,10,3,7,15,11,1,5,13,9,0,4,12,8]
    """
    # Standard 16QAM points (gr-mapper internal grid)
    # gr-mapper uses: real axis [-3,-1,+1,+3], imag axis [-3,-1,+1,+3]
    # in row-major order (row=imag, col=real)
    levels = [-3, -1, 1, 3]
    
    # gr-mapper raw points in natural order 0..15
    raw_pts = []
    for row in levels:
        for col in levels:
            raw_pts.append(complex(col, row))
    
    print("gr-mapper raw points (natural order 0..15):")
    for i, p in enumerate(raw_pts):
        print(f"  [{i:2d}] {p}")

    # apply gr-mapper symbol mapping [2,6,14,10,...]
    # mapping[i] = symbol index that bit pattern i maps to
    mapping = [2,6,14,10,3,7,15,11,1,5,13,9,0,4,12,8]
    mapped_pts = [None] * 16
    for bit_pattern, sym_idx in enumerate(mapping):
        mapped_pts[bit_pattern] = raw_pts[sym_idx]

    print("\ngr-mapper final constellation (bit_pattern -> point):")
    for i, p in enumerate(mapped_pts):
        print(f"  bit={i:2d} ({i:04b}) -> {p}")

    return mapped_pts


def make_digital_qam16_matching_mapper():
    """
    Build constellation_calcdist that exactly matches gr-mapper QAM16.
    """
    mapped_pts = analyze_mapper_qam16()
    constellation = digital.constellation_calcdist(
        mapped_pts, [], 4, 1
    ).base()
    return constellation


if __name__ == "__main__":
    # Step 1: analyze and print what gr-mapper produces
    pts = analyze_mapper_qam16()
    
    # Step 2: update transmitter_qam16_digital to use these exact points
    # then re-run comparison
    result = compare_transmitters(
        transmitter_qam16_mapper,
        transmitter_qam16_digital,
        num_samples=1000,
        seed=42,
        samples_per_symbol=2,
        excess_bw=0.35
    )