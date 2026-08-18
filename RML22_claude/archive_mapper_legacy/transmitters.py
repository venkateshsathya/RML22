#!/usr/bin/env python
# Transmitter blocks for RML22 dataset generation.
# This use mapper.mapper for discrete modulations and gr-digital/analog blocks for continuous modulations. The mapper.mapper blocks are used to map input bits to constellation points according to the specified modulation scheme (e.g., BPSK, QPSK, 8PSK, PAM4, QAM16, QAM64). The gr-digital/analog blocks are used for GFSK, CPFSK, FM, and AM modulation schemes. Each transmitter block includes pulse shaping using a root-raised cosine filter to control the bandwidth of the transmitted signal. The excess bandwidth (roll-off factor) can be adjusted for each modulation type.

import time, math
from scipy.signal import get_window
from gnuradio import gr, blocks, digital, analog, filter
from gnuradio.filter import firdes
import mapper
#sps = 8
#ebw = 0.35

class transmitter_mapper(gr.hier_block2):
    def __init__(self, modtype, symvals, txname, samples_per_symbol=2, excess_bw=0.35):
        gr.hier_block2.__init__(self, txname,
            gr.io_signature(1, 1, gr.sizeof_char),
            gr.io_signature(1, 1, gr.sizeof_gr_complex))
        #print(f"modtype: {modtype}")
        self.mod = mapper.mapper(modtype, symvals)
        # pulse shaping filter
        nfilts = 32
        ntaps = nfilts * 11 * int(samples_per_symbol)    # make nfilts filters of ntaps each
        rrc_taps = filter.firdes.root_raised_cosine(
            nfilts,          # gain
            nfilts,          # sampling rate based on 32 filters in resampler
            1.0,             # symbol rate
            excess_bw, # excess bandwidth (roll-off factor)
            ntaps)
        self.rrc_filter = filter.pfb_arb_resampler_ccf(samples_per_symbol, rrc_taps)
        self.connect(self, self.mod, self.rrc_filter, self)

class transmitter_bpsk(transmitter_mapper):
    modname = "BPSK"
    def __init__(self,samples_per_symbol, excess_bw):
        transmitter_mapper.__init__(self, mapper.BPSK,
            [0,1], "transmitter_bpsk",samples_per_symbol, excess_bw)

class transmitter_qpsk(transmitter_mapper):
    modname = "QPSK"
    def __init__(self,samples_per_symbol, excess_bw):
        transmitter_mapper.__init__(self, mapper.QPSK,
            [0,1,3,2], "transmitter_qpsk",samples_per_symbol, excess_bw)

class transmitter_8psk(transmitter_mapper):
    modname = "8PSK"
    def __init__(self,samples_per_symbol, excess_bw):
        transmitter_mapper.__init__(self, mapper.PSK8,
            [0,1,3,2,7,6,4,5], "transmitter_8psk",samples_per_symbol, excess_bw)

class transmitter_pam4(transmitter_mapper):
    modname = "PAM4"
    def __init__(self,samples_per_symbol, excess_bw):
        transmitter_mapper.__init__(self, mapper.PAM4,
            [0,1,3,2], "transmitter_pam4",samples_per_symbol, excess_bw)

class transmitter_qam16(transmitter_mapper):
    modname = "QAM16"
    def __init__(self,samples_per_symbol, excess_bw):
        transmitter_mapper.__init__(self, mapper.QAM16,
            [2,6,14,10,3,7,15,11,1,5,13,9,0,4,12,8], "transmitter_qam16",samples_per_symbol, excess_bw)

class transmitter_qam64(transmitter_mapper):
    modname = "QAM64"
    def __init__(self,samples_per_symbol, excess_bw):
        transmitter_mapper.__init__(self, mapper.QAM64,
            [0,32,8,40,3,35,11,43,
             48,16,56,24,51,19,59,27,
            12,44,4,36,15,47,7,39,
            60,28,52,20,63,31,55,23,
            2,34,10,42,1,33,9,41,
            50,18,58,26,49,17,57,25,
            14,46,6,38,13,45,5,37,
            62,30,54,22,61,29,53,21], "transmitter_qam64",samples_per_symbol, excess_bw)

class transmitter_gfsk(gr.hier_block2):
    modname = "GFSK"
    def __init__(self,samples_per_symbol, sensitivity, bt):
        gr.hier_block2.__init__(self, "transmitter_gfsk",
            gr.io_signature(1, 1, gr.sizeof_char),
            gr.io_signature(1, 1, gr.sizeof_gr_complex))
        self.repack = blocks.unpacked_to_packed_bb(1, gr.GR_MSB_FIRST)
        self.mod = digital.gfsk_mod(samples_per_symbol, sensitivity, bt)
        self.connect( self, self.repack, self.mod, self )

class transmitter_cpfsk(gr.hier_block2):
    modname = "CPFSK"
    def __init__(self, mod_index, samples_per_symbol):
        gr.hier_block2.__init__(self, "transmitter_cpfsk",
            gr.io_signature(1, 1, gr.sizeof_char),
            gr.io_signature(1, 1, gr.sizeof_gr_complex))
        self.mod = analog.cpfsk_bc(mod_index, 1.0, samples_per_symbol)
        self.connect( self, self.mod, self )

class transmitter_fm(gr.hier_block2):
    modname = "WBFM"
    def __init__(self,audio_rate,output_stream_rate,tau,max_dev):
        gr.hier_block2.__init__(self, "transmitter_fm",
        gr.io_signature(1, 1, gr.sizeof_float),
        gr.io_signature(1, 1, gr.sizeof_gr_complex))
        self.mod = analog.wfm_tx( audio_rate, output_stream_rate,tau, max_dev)
        self.connect( self, self.mod, self )
        #self.rate = 200e3/44.1e3

class transmitter_am(gr.hier_block2):
    modname = "AM-DSB"
    def __init__(self,audio_rate,samp_rate):
        gr.hier_block2.__init__(self, "transmitter_am",
        gr.io_signature(1, 1, gr.sizeof_float),
        gr.io_signature(1, 1, gr.sizeof_gr_complex))
        self.rate = audio_rate/samp_rate
        #self.rate = 200e3/44.1e3
        self.interp = filter.mmse_resampler_ff(0.0, self.rate)
        self.cnv = blocks.float_to_complex()
        self.mul = blocks.multiply_const_cc(1.0)
        self.add = blocks.add_const_cc(1.0)
        self.src = analog.sig_source_c(samp_rate, analog.GR_SIN_WAVE, 0e3, 1.0)
        #self.src = analog.sig_source_c(200e3, analog.GR_SIN_WAVE, 50e3, 1.0)
        self.mod = blocks.multiply_cc()
        self.connect( self, self.interp, self.cnv, self.mul, self.add, self.mod, self )
        self.connect( self.src, (self.mod,1) )

class transmitter_amssb(gr.hier_block2):
    modname = "AM-SSB"
    def __init__(self,audio_rate,samp_rate):
        gr.hier_block2.__init__(self, "transmitter_amssb",
        gr.io_signature(1, 1, gr.sizeof_float),
        gr.io_signature(1, 1, gr.sizeof_gr_complex))
        self.rate = audio_rate/samp_rate
        #self.rate = 200e3/44.1e3
        self.interp = filter.mmse_resampler_ff(0.0, self.rate)
#        self.cnv = blocks.float_to_complex()
        self.mul = blocks.multiply_const_ff(1.0)
        self.add = blocks.add_const_ff(1.0)
        self.src = analog.sig_source_f(samp_rate, analog.GR_SIN_WAVE, 0e3, 1.0)
        #self.src = analog.sig_source_c(200e3, analog.GR_SIN_WAVE, 50e3, 1.0)
        self.mod = blocks.multiply_ff()
        #self.filt = filter.fir_filter_ccf(1, firdes.band_pass(1.0, 200e3, 10e3, 60e3, 0.25e3, firdes.WIN_HAMMING, 6.76))
        self.filt = filter.hilbert_fc(401)
        self.connect( self, self.interp, self.mul, self.add, self.mod, self.filt, self )
        self.connect( self.src, (self.mod,1) )


transmitters = {
    "discrete":[transmitter_bpsk, transmitter_qpsk, transmitter_8psk, transmitter_pam4, transmitter_qam16, transmitter_qam64, transmitter_gfsk, transmitter_cpfsk],
    "continuous":[transmitter_fm, transmitter_am, transmitter_amssb]
    }
