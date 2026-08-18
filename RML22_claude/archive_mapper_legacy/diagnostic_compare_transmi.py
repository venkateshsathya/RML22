# add this diagnostic to compare_transmitters.py BEFORE the main comparison
import numpy as np
from gnuradio import gr, digital, blocks
import mapper  # gr-mapper
from transmitters     import transmitter_qam16 as transmitter_qam16_mapper   # gr-mapper version
from transmitters_new import transmitter_qam16 as transmitter_qam16_digital  # gr-digital version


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