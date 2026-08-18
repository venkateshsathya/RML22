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

        # mapper.mapper takes unpacked bits → groups k bits → IQ symbol
        # chunks_to_symbols_bc takes symbol index → IQ symbol
        # so we need repack: unpacked bits → symbol index
        bits_per_symbol = constellation.bits_per_symbol()
        #self.repack = blocks.unpacked_to_packed_bb(bits_per_symbol, gr.GR_MSB_FIRST)
        self.repack = blocks.unpacked_to_packed_bb(8, gr.GR_MSB_FIRST)
        # symbol index → IQ point
        #self.mod = digital.chunks_to_symbols_bc(constellation.points())
        self.mod = digital.generic_mod(
            constellation=constellation,
            differential=True,
            samples_per_symbol=samples_per_symbol,
            pre_diff_code=True,
            excess_bw=excess_bw,
            verbose=False,
            log=False)

        # RRC pulse shaping (same as transmitter_mapper)
        nfilts = 32
        ntaps  = nfilts * 11 * int(samples_per_symbol)
        rrc_taps = filter.firdes.root_raised_cosine(
            nfilts,
            nfilts,
            1.0,
            excess_bw,
            ntaps)
        self.rrc_filter = filter.pfb_arb_resampler_ccf(samples_per_symbol, rrc_taps)

        self.connect(self, self.repack, self.mod, self.rrc_filter, self)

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
            list(range(M)),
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
            list(range(M)),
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
            list(range(M)),
            4,   # rotational symmetry
            1    # normalize
        ).base()
        transmitter_digital.__init__(self, constellation,
            "transmitter_64psk", samples_per_symbol, excess_bw)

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

class transmitter_qam16(transmitter_digital):
    modname = "QAM16"
    def __init__(self, samples_per_symbol=2, excess_bw=0.35):
        # Gray-coded 16-QAM
        constellation = digital.constellation_16qam().base()
        transmitter_digital.__init__(self, constellation,
            "transmitter_qam16", samples_per_symbol, excess_bw)

class transmitter_qam16_n(transmitter_digital):
    modname = "QAM16"
    def __init__(self, samples_per_symbol=2, excess_bw=0.35):
        # Exact gr-mapper QAM16 constellation points (raw, no pre-scaling)
        # normalize=1 in constellation_calcdist handles normalization automatically
        pts = [
            ( 1-3j),  # bit= 0 (0000)
            ( 1-1j),  # bit= 1 (0001)
            ( 1+3j),  # bit= 2 (0010)
            ( 1+1j),  # bit= 3 (0011)
            ( 3-3j),  # bit= 4 (0100)
            ( 3-1j),  # bit= 5 (0101)
            ( 3+3j),  # bit= 6 (0110)
            ( 3+1j),  # bit= 7 (0111)
            (-1-3j),  # bit= 8 (1000)
            (-1-1j),  # bit= 9 (1001)
            (-1+3j),  # bit=10 (1010)
            (-1+1j),  # bit=11 (1011)
            (-3-3j),  # bit=12 (1100)
            (-3-1j),  # bit=13 (1101)
            (-3+3j),  # bit=14 (1110)
            (-3+1j),  # bit=15 (1111)
        ]
        constellation = digital.constellation_calcdist(pts, [], 4, 1).base()
        transmitter_digital.__init__(self, constellation,
            "transmitter_qam16", samples_per_symbol, excess_bw)
          

class transmitter_qam64(transmitter_digital):
    modname = "QAM64"
    def __init__(self, samples_per_symbol=2, excess_bw=0.35):
        # Gray-coded 64-QAM: build a rectangular constellation
        # 8x8 grid, points at ±1,±3,±5,±7 on each axis, Gray-coded
        levels = [-7, -5, -3, -1, 1, 3, 5, 7]
        # Gray code for 3 bits
        gray3 = [0, 1, 3, 2, 6, 7, 5, 4]
        pts = [None] * 64
        for row, gy in enumerate(gray3):       # imaginary axis (MSBs)
            for col, gx in enumerate(gray3):   # real axis (LSBs)
                sym_idx = (gy << 3) | gx
                pts[sym_idx] = complex(levels[col], levels[row])
        pre_diff_code = []
        constellation = digital.constellation_calcdist(pts, pre_diff_code, 8, 1).base()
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
        # 12x12=144, remove 4x4 corners (16 points total) -> 144-16=128
        corner_thresh = 9  # |x|>9 AND |y|>9 are removed
        pts = []
        for im in levels:
            for re in levels:
                if not (abs(re) > corner_thresh and abs(im) > corner_thresh):
                    pts.append(complex(re, im))
        # should be exactly 128 points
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


#transmitters = {
#    "discrete":   [transmitter_bpsk, transmitter_qpsk, transmitter_8psk,
#                   transmitter_pam4, transmitter_qam16, transmitter_qam64,
#                   transmitter_gfsk, transmitter_cpfsk],
#    "continuous": [transmitter_fm, transmitter_am],
#}
transmitters = {
    "discrete":   [transmitter_bpsk, transmitter_qpsk, transmitter_8psk, transmitter_16psk, transmitter_32psk, transmitter_64psk,
                   transmitter_pam4, transmitter_pam8, transmitter_pam16, transmitter_pam32, transmitter_pam64,
                   transmitter_qam16,transmitter_qam16_n, transmitter_qam32, transmitter_qam64, transmitter_qam128, transmitter_qam256,
                   transmitter_gfsk, transmitter_cpfsk, transmitter_2fsk, transmitter_4fsk],
    "continuous": [transmitter_fm, transmitter_am],
}

