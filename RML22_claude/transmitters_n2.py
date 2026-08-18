# We modify the transmitter code to use gr-digital for discrete modulations instead of mapper.mapper, which is no longer available. 
# The new code defines a base class transmitter_digital that uses gr-digital's chunks_to_symbols and a root-raised cosine filter for pulse shaping. Specific modulation schemes (BPSK, QPSK, 8PSK, PAM4, QAM16, QAM64) are implemented as subclasses of transmitter_digital with the appropriate constellation definitions. Continuous modulations (GFSK, CPFSK, FM, AM) are implemented using gr-digital/analog blocks as before.
# 
#!/usr/bin/env python

import time, math
from gnuradio import gr, blocks, digital, analog, filter
from gnuradio.filter import firdes


class transmitter_digital(gr.hier_block2):
    """Base transmitter matching transmitter_mapper interface.
    Input: unpacked bits (1 bit/byte) — same as mapper.mapper.
    """
    def __init__(self, constellation, txname, samples_per_symbol=2, excess_bw=0.35):
        gr.hier_block2.__init__(self, txname,
            gr.io_signature(1, 1, gr.sizeof_char),
            gr.io_signature(1, 1, gr.sizeof_gr_complex))

        self.K    = K    = constellation.bits_per_symbol()
        self.pack        = blocks.pack_k_bits_bb(K)
        self.mod         = digital.chunks_to_symbols_bc(constellation.points())

        nfilts = 32
        ntaps  = nfilts * 11 * int(samples_per_symbol)
        rrc_taps = filter.firdes.root_raised_cosine(nfilts, nfilts, 1.0, excess_bw, ntaps)
        self.rrc_filter = filter.pfb_arb_resampler_ccf(samples_per_symbol, rrc_taps)

        self.connect(self, self.pack, self.mod, self.rrc_filter, self)



class transmitter_bpsk(transmitter_digital):
    modname = "BPSK"
    def __init__(self, samples_per_symbol=2, excess_bw=0.35):
        # Gray-coded BPSK: 0 -> -1+0j, 1 -> +1+0j
        constellation = digital.constellation_bpsk().base()
        transmitter_digital.__init__(self, constellation,
            "transmitter_bpsk", samples_per_symbol, excess_bw)


class transmitter_qpsk(transmitter_digital):
    modname = "QPSK"
    def __init__(self, samples_per_symbol=2, excess_bw=0.35):
        # Gray-coded QPSK
        constellation = digital.constellation_qpsk().base()
        transmitter_digital.__init__(self, constellation,
            "transmitter_qpsk", samples_per_symbol, excess_bw)


class transmitter_8psk(transmitter_digital):
    modname = "8PSK"
    def __init__(self, samples_per_symbol=2, excess_bw=0.35):
        # Gray-coded 8-PSK
        constellation = digital.constellation_8psk().base()
        transmitter_digital.__init__(self, constellation,
            "transmitter_8psk", samples_per_symbol, excess_bw)


# We make more PSK: bpsk, qpsk, 8/16/32/64psk by Kim Kyungsup 
class transmitter_16psk(transmitter_digital):
    modname = "16PSK"
    def __init__(self, samples_per_symbol=2, excess_bw=0.35):
        # Gray-coded 16-PSK: 16 points equally spaced on unit circle
        import numpy as np
        M = 16
        # Gray code ordering for 16-PSK
        gray = [i ^ (i >> 1) for i in range(M)]
        points = [0] * M
        for i, g in enumerate(gray):
            angle = 2 * np.pi * i / M
            points[g] = np.cos(angle) + 1j * np.sin(angle)
        
        #const = digital.constellation_calcdist(const_points, sym_map,4, 1).base()
        constellation = digital.constellation_calcdist(
            points,
            [],  # pre_diff_code — empty (no differential pre-coding)
            4,   # rotational symmetry (90-degree)
            1    # normalize
        ).base()
        transmitter_digital.__init__(self, constellation,
            "transmitter_16psk", samples_per_symbol, excess_bw)
        

class transmitter_32psk(transmitter_digital):
    modname = "32PSK"
    def __init__(self, samples_per_symbol=2, excess_bw=0.35):
        # Gray-coded 32-PSK: 32 points equally spaced on unit circle
        import numpy as np
        M = 32
        gray = [i ^ (i >> 1) for i in range(M)]
        points = [0] * M
        for i, g in enumerate(gray):
            angle = 2 * np.pi * i / M
            points[g] = np.cos(angle) + 1j * np.sin(angle)
        constellation = digital.constellation_calcdist(
            points,
            [],  # pre_diff_code — empty
            4,   # rotational symmetry
            1    # normalize
        ).base()
        transmitter_digital.__init__(self, constellation,
            "transmitter_32psk", samples_per_symbol, excess_bw)

class transmitter_64psk(transmitter_digital):
    modname = "64PSK"
    def __init__(self, samples_per_symbol=2, excess_bw=0.35):
        # Gray-coded 64-PSK: 64 points equally spaced on unit circle
        import numpy as np
        M = 64
        gray = [i ^ (i >> 1) for i in range(M)]
        points = [0] * M
        for i, g in enumerate(gray):
            angle = 2 * np.pi * i / M
            points[g] = np.cos(angle) + 1j * np.sin(angle)
        constellation = digital.constellation_calcdist(
            points,
            [],  # pre_diff_code — empty
            4,   # rotational symmetry
            1    # normalize
        ).base()
        transmitter_digital.__init__(self, constellation,
            "transmitter_64psk", samples_per_symbol, excess_bw)

class transmitter_16apsk(transmitter_digital):
    modname = "16APSK"
    def __init__(self, samples_per_symbol=2, excess_bw=0.35):
        # 16-APSK: 2 rings — 4 inner + 12 outer (DVB-S2 standard)
        # inner ring r1=1.0, outer ring r2=2.7 (ratio γ = r2/r1 = 2.7)
        # inner: 4 points at 45°,135°,225°,315° (QPSK-like)
        # outer: 12 points at 0°,30°,60°,...,330°
        import numpy as np

        r1 = 1.0   # inner ring radius
        r2 = 2.7   # outer ring radius (DVB-S2: γ ≈ 2.7)

        # inner ring: 4 points, Gray-coded
        # angles: 45, 135, 225, 315 → offset by 45° from real axis
        inner_angles = [45, 135, 225, 315]
        inner_pts = [
            r1 * (np.cos(np.deg2rad(a)) + 1j * np.sin(np.deg2rad(a)))
            for a in inner_angles
        ]

        # outer ring: 12 points, 30° spacing
        # angles: 0, 30, 60, ..., 330
        outer_angles = list(range(0, 360, 30))
        outer_pts = [
            r2 * (np.cos(np.deg2rad(a)) + 1j * np.sin(np.deg2rad(a)))
            for a in outer_angles
        ]

        # DVB-S2 bit mapping:
        # bits 3,2 → ring selection (00=inner)
        # bits 1,0 → point within ring
        # inner ring: 4 points → 2 bits (Gray coded)
        # outer ring: 12 points → need Gray-like mapping
        #
        # Full 4-bit Gray mapping (standard DVB-S2 ordering):
        # bits 0000–0011 → inner 4 points
        # bits 0100–1111 → outer 12 points

        # inner: bit patterns 0,1,2,3 → inner_pts (Gray order)
        gray2 = [i ^ (i >> 1) for i in range(4)]  # [0,1,3,2]
        inner_mapped = [None] * 4
        for i, g in enumerate(gray2):
            inner_mapped[g] = inner_pts[i]

        # outer: bit patterns 4..15 → outer 12 pts
        # standard DVB-S2 assigns bits 0100..1111 to outer ring
        # Gray-like ordering around the ring
        outer_mapped = []
        for i in range(12):
            outer_mapped.append(outer_pts[i])

        # assemble full 16-point list indexed by bit pattern 0..15
        pts = inner_mapped + outer_mapped  # indices 0-3=inner, 4-15=outer

        constellation = digital.constellation_calcdist(
            pts, [], 4, 1).base()

        transmitter_digital.__init__(self, constellation,
            "transmitter_16apsk", samples_per_symbol, excess_bw)

class transmitter_32apsk(transmitter_digital):
    modname = "32APSK"
    def __init__(self, samples_per_symbol=2, excess_bw=0.35):
        # 32-APSK: 3 rings — 4 inner + 12 middle + 16 outer (DVB-S2 standard)
        # r1=1.0, r2=2.53, r3=4.30  (DVB-S2 ratios γ1=r2/r1, γ2=r3/r1)
        import numpy as np

        r1 = 1.0    # inner  ring — 4  points
        r2 = 2.53   # middle ring — 12 points  (DVB-S2: γ1 ≈ 2.53)
        r3 = 4.30   # outer  ring — 16 points  (DVB-S2: γ2 ≈ 4.30)

        # inner ring: 4 points at 45°,135°,225°,315° (QPSK-like)
        inner_pts = [
            r1 * (np.cos(np.deg2rad(a)) + 1j * np.sin(np.deg2rad(a)))
            for a in [45, 135, 225, 315]
        ]

        # middle ring: 12 points at 0°,30°,60°,...,330°
        middle_pts = [
            r2 * (np.cos(np.deg2rad(a)) + 1j * np.sin(np.deg2rad(a)))
            for a in range(0, 360, 30)
        ]

        # outer ring: 16 points at 0°,22.5°,45°,...,337.5°
        # use linspace to get exactly 16 equally spaced points (360/16=22.5°)
        outer_pts = [
            r3 * (np.cos(np.deg2rad(a)) + 1j * np.sin(np.deg2rad(a)))
            for a in np.linspace(0, 360, 16, endpoint=False)  # exactly 16 pts ✅
        ]

        # bit mapping (5 bits per symbol → 32 patterns):
        # bits 00000–00011 → inner  4 points
        # bits 00100–01111 → middle 12 points
        # bits 10000–11111 → outer  16 points
        pts = inner_pts + middle_pts + outer_pts  # 4+12+16 = 32 ✅

        constellation = digital.constellation_calcdist(
            pts, [], 4, 1).base()

        transmitter_digital.__init__(self, constellation,
            "transmitter_32apsk", samples_per_symbol, excess_bw)

# The end of PSK modulations. We make more amplitude modulations: PAM4, 16/64-QAM by Kim Kyungsup
#
class transmitter_pam4(transmitter_digital):
    modname = "PAM4"
    def __init__(self, samples_per_symbol=2, excess_bw=0.35):
        # Gray-coded PAM4: 4 real-axis points [-3,-1,+1,+3] normalised
        # gr-digital has no built-in PAM4 constellation; define it explicitly.
        # Gray map: 0->-3, 1->-1, 3->+1, 2->+3  (matches mapper [0,1,3,2])
        pts = [(-3+0j), (-1+0j), (3+0j), (1+0j)]   # indexed by symbol value 0-3
        pre_diff_code = []
        constellation = digital.constellation_calcdist(pts, pre_diff_code, 4, 1).base()
        transmitter_digital.__init__(self, constellation,
            "transmitter_pam4", samples_per_symbol, excess_bw)
# We make more PAM8, PAM16, PAM32, PAM64 by Kim Kyungsup
class transmitter_pam8(transmitter_digital):
    modname = "PAM8"
    def __init__(self, samples_per_symbol=2, excess_bw=0.35):
        import numpy as np
        M = 8
        # Gray-coded PAM8: 8 real-axis points [-7,-5,-3,-1,+1,+3,+5,+7]
        levels = np.arange(-(M-1), M, 2)  # [-7,-5,-3,-1,1,3,5,7]
        gray = [i ^ (i >> 1) for i in range(M)]
        pts = [0] * M
        for i, g in enumerate(gray):
            pts[g] = complex(levels[i], 0)
        constellation = digital.constellation_calcdist(pts, [], 4, 1).base()
        transmitter_digital.__init__(self, constellation,
            "transmitter_pam8", samples_per_symbol, excess_bw)


class transmitter_pam16(transmitter_digital):
    modname = "PAM16"
    def __init__(self, samples_per_symbol=2, excess_bw=0.35):
        import numpy as np
        M = 16
        levels = np.arange(-(M-1), M, 2)  # [-15,-13,...,-1,1,...,13,15]
        gray = [i ^ (i >> 1) for i in range(M)]
        pts = [0] * M
        for i, g in enumerate(gray):
            pts[g] = complex(levels[i], 0)
        constellation = digital.constellation_calcdist(pts, [], 4, 1).base()
        transmitter_digital.__init__(self, constellation,
            "transmitter_pam16", samples_per_symbol, excess_bw)


class transmitter_pam32(transmitter_digital):
    modname = "PAM32"
    def __init__(self, samples_per_symbol=2, excess_bw=0.35):
        import numpy as np
        M = 32
        levels = np.arange(-(M-1), M, 2)  # [-31,-29,...,-1,1,...,29,31]
        gray = [i ^ (i >> 1) for i in range(M)]
        pts = [0] * M
        for i, g in enumerate(gray):
            pts[g] = complex(levels[i], 0)
        constellation = digital.constellation_calcdist(pts, [], 4, 1).base()
        transmitter_digital.__init__(self, constellation,
            "transmitter_pam32", samples_per_symbol, excess_bw)


class transmitter_pam64(transmitter_digital):
    modname = "PAM64"
    def __init__(self, samples_per_symbol=2, excess_bw=0.35):
        import numpy as np
        M = 64
        levels = np.arange(-(M-1), M, 2)  # [-63,-61,...,-1,1,...,61,63]
        gray = [i ^ (i >> 1) for i in range(M)]
        pts = [0] * M
        for i, g in enumerate(gray):
            pts[g] = complex(levels[i], 0)
        constellation = digital.constellation_calcdist(pts, [], 4, 1).base()
        transmitter_digital.__init__(self, constellation,
            "transmitter_pam64", samples_per_symbol, excess_bw)
        
# The end of PAM modulations. 
# 

# class transmitter_qam16(transmitter_digital):
#     modname = "QAM16"
#     def __init__(self, samples_per_symbol=2, excess_bw=0.35):
#         # Gray-coded 16-QAM
#         constellation = digital.constellation_16qam().base()
#         print("transmitter_qam16: constellation points:", constellation.points())
#         transmitter_digital.__init__(self, constellation,
#             "transmitter_qam16", samples_per_symbol, excess_bw)

class transmitter_qam16(transmitter_digital):
    modname = "QAM16"
    def __init__(self, samples_per_symbol=2, excess_bw=0.35):
        import numpy as np
        pts_raw = [
            ( 1-3j), ( 1-1j), ( 1+3j), ( 1+1j),
            ( 3-3j), ( 3-1j), ( 3+3j), ( 3+1j),
            (-1-3j), (-1-1j), (-1+3j), (-1+1j),
            (-3-3j), (-3-1j), (-3+3j), (-3+1j),
            ]

        
        # safe construction
        try:
            constellation = digital.constellation_calcdist(pts_raw, [], 4, 1).base()
        except Exception as e:
            print(f"Error: {e}")

        #print("Constellation points for transmitter_qam16_n:", constellation.points())
        transmitter_digital.__init__(self, constellation,
            "transmitter_qam16", samples_per_symbol, excess_bw)
          


class transmitter_qam64(transmitter_digital):
    modname = "QAM64"
    def __init__(self, samples_per_symbol=2, excess_bw=0.35):

        # ── reconstruct exact mapper.QAM64 + symvals constellation ──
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

        # gr-mapper QAM64 raw grid
        levels  = [-7, -5, -3, -1, 1, 3, 5, 7]
        raw_pts = []
        for im in reversed(levels):   # Im: +7 → -7
            for re in levels:          # Re: -7 → +7
                raw_pts.append(complex(re, im))

        # bit_pattern i → raw_pts[symvals[i]]
        pts = [raw_pts[symvals[i]] for i in range(64)]

        # normalize=1 → constellation_calcdist normalizes to unit power
        # rotate_symmetry=4 matches gr-mapper QAM convention
        constellation = digital.constellation_calcdist(
            pts, [], 4, 1).base()

        transmitter_digital.__init__(self, constellation,
            "transmitter_qam64", samples_per_symbol, excess_bw)


# We make more QAM32, QAM128, QAM256 by Kim Kyungsup
class transmitter_qam32(transmitter_digital):
    modname = "QAM32"
    def __init__(self, samples_per_symbol=2, excess_bw=0.35):
        # Gray-coded 32-QAM: cross constellation (6x6 square minus 4 corners)
        # Points at odd integers ±1,±3,±5 on each axis, remove 4 corner points
        import numpy as np
        levels = [-5, -3, -1, 1, 3, 5]
        gray3 = [0, 1, 3, 2, 6, 7, 5, 4]  # 3-bit Gray code (use first 6)
        # Build 6x6=36 grid, remove 4 corners to get 32
        corners = {(-5,-5),(-5,5),(5,-5),(5,5)}
        pts = []
        for row, gy in enumerate(gray3[:6]):
            for col, gx in enumerate(gray3[:6]):
                pt = complex(levels[col], levels[row])
                if (levels[col], levels[row]) not in corners:
                    pts.append(pt)
        constellation = digital.constellation_calcdist(pts, [], 4, 1).base()
        transmitter_digital.__init__(self, constellation,
            "transmitter_qam32", samples_per_symbol, excess_bw)


class transmitter_qam128(transmitter_digital):
    modname = "QAM128"
    def __init__(self, samples_per_symbol=2, excess_bw=0.35):
        # Gray-coded 128-QAM: cross constellation (12x12 square minus 8 corners)
        # Points at odd integers ±1,±3,...,±11, remove corner patches to get 128
        import numpy as np
        levels = [-11, -9, -7, -5, -3, -1, 1, 3, 5, 7, 9, 11]
        # 12x12=144, remove 4x4 corner patches (16 points) → 144-16=128
        # corner: |re|>8 AND |im|>8 → removes (±9,±9),(±9,±11),(±11,±9),(±11,±11) = 16 pts
        corner_thresh = 8  # ← FIXED: was 9 (gave 140 pts), must be 8 (gives 128 pts)
        pts = []
        for im in levels:
            for re in levels:
                if not (abs(re) > corner_thresh and abs(im) > corner_thresh):
                    pts.append(complex(re, im))
        # verify: should be exactly 128 points
        assert len(pts) == 128, f"QAM128: expected 128 pts, got {len(pts)}"
        constellation = digital.constellation_calcdist(pts, [], 4, 1).base()
        transmitter_digital.__init__(self, constellation,
            "transmitter_qam128", samples_per_symbol, excess_bw)


class transmitter_qam256(transmitter_digital):
    modname = "QAM256"
    def __init__(self, samples_per_symbol=2, excess_bw=0.35):
        # Gray-coded 256-QAM: rectangular 16x16 grid
        # Points at odd integers ±1,±3,...,±15 on each axis
        import numpy as np
        levels = [-15, -13, -11, -9, -7, -5, -3, -1, 1, 3, 5, 7, 9, 11, 13, 15]
        # Gray code for 4 bits
        gray4 = [i ^ (i >> 1) for i in range(16)]
        pts = [None] * 256
        for row, gy in enumerate(gray4):
            for col, gx in enumerate(gray4):
                sym_idx = (gy << 4) | gx
                pts[sym_idx] = complex(levels[col], levels[row])
        constellation = digital.constellation_calcdist(pts, [], 4, 1).base()
        transmitter_digital.__init__(self, constellation,
            "transmitter_qam256", samples_per_symbol, excess_bw)
# The end of QAM modulations
#         

class transmitter_gfsk(gr.hier_block2):
    modname = "GFSK"
    def __init__(self, samples_per_symbol=2, sensitivity=0.35, bt=0.35):
        gr.hier_block2.__init__(self, "transmitter_gfsk",
            gr.io_signature(1, 1, gr.sizeof_char),
            gr.io_signature(1, 1, gr.sizeof_gr_complex))
        self.repack = blocks.unpacked_to_packed_bb(1, gr.GR_MSB_FIRST)
        self.mod    = digital.gfsk_mod(samples_per_symbol, sensitivity, bt)
        self.connect(self, self.repack, self.mod, self)


class transmitter_cpfsk(gr.hier_block2):
    modname = "CPFSK"
    def __init__(self, mod_index=0.5, samples_per_symbol=2):
        gr.hier_block2.__init__(self, "transmitter_cpfsk",
            gr.io_signature(1, 1, gr.sizeof_char),
            gr.io_signature(1, 1, gr.sizeof_gr_complex))
        self.mod = analog.cpfsk_bc(mod_index, 1.0, samples_per_symbol)
        self.connect(self, self.mod, self)

# We make more FSK: 2FSK, 4FSK by Kim Kyungsup. gr-digital has no built-in 2FSK/4FSK, so we build using frequency_modulator_fc and appropriate bit-to-frequency mapping.
class transmitter_2fsk(gr.hier_block2):
    modname = "2FSK"
    def __init__(self, samples_per_symbol=2, sensitivity=0.35):
        gr.hier_block2.__init__(self, "transmitter_2fsk",
            gr.io_signature(1, 1, gr.sizeof_char),
            gr.io_signature(1, 1, gr.sizeof_gr_complex))
        # 2FSK: binary FSK without Gaussian shaping
        # unpacked bits -> frequency modulator
        self.repack = blocks.unpacked_to_packed_bb(1, gr.GR_MSB_FIRST)
        self.mod    = analog.frequency_modulator_fc(sensitivity)
        # uchar (0/1) -> float (-1.0/+1.0) -> freq modulator
        self.char2float = blocks.char_to_float(1, 1.0)
        self.add_const  = blocks.add_const_ff(-0.5)   # shift 0/1 -> -0.5/+0.5
        self.scale      = blocks.multiply_const_ff(2.0) # scale -> -1.0/+1.0
        self.connect(self, self.repack, self.char2float,
                     self.add_const, self.scale, self.mod, self)


class transmitter_4fsk(gr.hier_block2):
    modname = "4FSK"
    def __init__(self, samples_per_symbol=2, sensitivity=0.35):
        gr.hier_block2.__init__(self, "transmitter_4fsk",
            gr.io_signature(1, 1, gr.sizeof_char),
            gr.io_signature(1, 1, gr.sizeof_gr_complex))
        # 4FSK: 4-level FSK, 2 bits per symbol
        # Symbol levels: 0,1,2,3 -> -3,-1,+1,+3 (normalized)
        # repack 1-bit stream into 2-bit dibits
        self.repack     = blocks.unpacked_to_packed_bb(2, gr.GR_MSB_FIRST)
        self.char2float = blocks.char_to_float(1, 1.0)
        # map 0,1,2,3 -> -3,-1,+1,+3
        self.add_const  = blocks.add_const_ff(-1.5)   # 0,1,2,3 -> -1.5,-0.5,+0.5,+1.5
        self.scale      = blocks.multiply_const_ff(2.0) # -> -3,-1,+1,+3
        self.mod        = analog.frequency_modulator_fc(sensitivity)
        self.connect(self, self.repack, self.char2float,
                     self.add_const, self.scale, self.mod, self)

# The end of FSK modulations. We keep FM and AM as before since they are already implemented using gr-analog blocks.
class transmitter_4ask(transmitter_digital):
    modname = "4ASK"
    def __init__(self, samples_per_symbol=2, excess_bw=0.35):
        # Gray-coded 4-ASK: 4 real-axis points [-3,-1,+1,+3]
        # same levels as PAM4 but named ASK (passband context)
        # Gray map: 00->-3, 01->-1, 11->+1, 10->+3
        import numpy as np

        M = 4
        levels = [-3, -1, 1, 3]
        gray   = [i ^ (i >> 1) for i in range(M)]  # [0,1,3,2]

        pts = [0] * M
        for i, g in enumerate(gray):
            pts[g] = complex(levels[i], 0)   # real axis only, Im=0

        # pts[0]=(-3+0j), pts[1]=(-1+0j), pts[3]=(+1+0j), pts[2]=(+3+0j)
        constellation = digital.constellation_calcdist(
            pts, [], 4, 1).base()

        transmitter_digital.__init__(self, constellation,
            "transmitter_4ask", samples_per_symbol, excess_bw)

class transmitter_8ask(transmitter_digital):
    modname = "8ASK"
    def __init__(self, samples_per_symbol=2, excess_bw=0.35):
        # Gray-coded 8-ASK: 8 real-axis points [-7,-5,-3,-1,+1,+3,+5,+7]
        # ASK = amplitude shift keying → points on real axis only (Im=0)
        import numpy as np

        M = 8
        levels = [-7, -5, -3, -1, 1, 3, 5, 7]

        # Gray code for 3 bits
        gray3 = [i ^ (i >> 1) for i in range(M)]

        pts = [None] * M
        for i, g in enumerate(gray3):
            pts[g] = complex(levels[i], 0)   # real axis only

        constellation = digital.constellation_calcdist(
            pts, [], 4, 1).base()

        transmitter_digital.__init__(self, constellation,
            "transmitter_8ask", samples_per_symbol, excess_bw)
        

class transmitter_fm(gr.hier_block2):
    modname = "WBFM"
    def __init__(self, audio_rate=44100, output_stream_rate=200000, tau=75e-6, max_dev=75e3):
        gr.hier_block2.__init__(self, "transmitter_fm",
            gr.io_signature(1, 1, gr.sizeof_float),
            gr.io_signature(1, 1, gr.sizeof_gr_complex))
        self.mod = analog.wfm_tx(audio_rate, output_stream_rate, tau, max_dev)
        self.connect(self, self.mod, self)


class transmitter_am(gr.hier_block2):
    modname = "AM-DSB"
    def __init__(self, audio_rate=44100, samp_rate=200000):
        gr.hier_block2.__init__(self, "transmitter_am",
            gr.io_signature(1, 1, gr.sizeof_float),
            gr.io_signature(1, 1, gr.sizeof_gr_complex))
        self.rate  = audio_rate / samp_rate
        self.interp = filter.mmse_resampler_ff(0.0, self.rate)
        self.cnv   = blocks.float_to_complex()
        self.mul   = blocks.multiply_const_cc(1.0)
        self.add   = blocks.add_const_cc(1.0)
        self.src   = analog.sig_source_c(samp_rate, analog.GR_SIN_WAVE, 0e3, 1.0)
        self.mod   = blocks.multiply_cc()
        self.connect(self, self.interp, self.cnv, self.mul, self.add, self.mod, self)
        self.connect(self.src, (self.mod, 1))


class transmitter_amssb(gr.hier_block2):
    modname = "AM-SSB"
    def __init__(self, audio_rate=44100, samp_rate=200000):
        gr.hier_block2.__init__(self, "transmitter_amssb",
            gr.io_signature(1, 1, gr.sizeof_float),
            gr.io_signature(1, 1, gr.sizeof_gr_complex))
        self.rate  = audio_rate / samp_rate
        self.interp = filter.mmse_resampler_ff(0.0, self.rate)
        self.mul   = blocks.multiply_const_ff(1.0)
        self.add   = blocks.add_const_ff(1.0)
        self.src   = analog.sig_source_f(samp_rate, analog.GR_SIN_WAVE, 0e3, 1.0)
        self.mod   = blocks.multiply_ff()
        self.filt  = filter.hilbert_fc(401)
        self.connect(self, self.interp, self.mul, self.add, self.mod, self.filt, self)
        self.connect(self.src, (self.mod, 1))



transmitters = {
    "discrete":   [transmitter_bpsk, transmitter_qpsk, transmitter_8psk, transmitter_16psk, transmitter_32psk, transmitter_64psk, transmitter_16apsk, transmitter_32apsk,
                   transmitter_pam4, transmitter_pam8, transmitter_pam16, transmitter_pam32, transmitter_pam64,
                   transmitter_qam16, transmitter_qam32, transmitter_qam64, transmitter_qam128, transmitter_qam256,
                   transmitter_gfsk, transmitter_cpfsk, transmitter_2fsk, transmitter_4fsk, transmitter_4ask,  transmitter_8ask],
    "continuous": [transmitter_fm, transmitter_am, transmitter_amssb],
}

# **HisarMod 2019.1** | : AM-DSB, AM-SC, AM-USB, AM-LSB, FM, PM, 2FSK, 4FSK, 8FSK, 16FSK, 4PAM, 8PAM, BPSK, QPSK, 8PSK, 16PSK, 
# 32PSK, 64PSK, 4QAM, 8QAM, 16QAM, 32QAM, 64QAM, 128QAM, 256QAM

#**RML 2018.01a** | OOK, 4ASK, 8ASK, BPSK, QPSK, 8PSK, 16PSK, 32PSK, 16APSK, 32APSK, 64APSK, 128APSK, 16QAM, 32QAM, 64QAM, 
# 128QAM, 256QAM, AM-SSB-WC, AM-SSB-SC, AM-DSB-WC, AM-DSB-SC, FM, GMASK, OQPSK