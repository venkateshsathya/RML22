#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# SPDX-License-Identifier: GPL-3.0
#
# GNU Radio Python Flow Graph
# Title: Digit_Modulation (mapper.mapper version)
# Author: Kyungsup Kim
# GNU Radio version: 3.8.3.1

from distutils.version import StrictVersion

if __name__ == '__main__':
    import ctypes
    import sys
    if sys.platform.startswith('linux'):
        try:
            x11 = ctypes.cdll.LoadLibrary('libX11.so')
            x11.XInitThreads()
        except:
            print("Warning: failed to XInitThreads()")

from PyQt5 import Qt
from gnuradio import qtgui
from gnuradio.filter import firdes
import sip
from gnuradio import blocks
from gnuradio import filter as gr_filter
import numpy
import numpy as np
from gnuradio import channels
from gnuradio import digital
from gnuradio import gr
import mapper                          # ← gr-mapper OOT
import sys
import signal
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from gnuradio import blocks as gr_blocks
from argparse import ArgumentParser
from gnuradio.eng_arg import eng_float, intx
from gnuradio import eng_notation
from gnuradio.qtgui import Range, RangeWidget
from gnuradio import qtgui


class DIGMod_C_mapper(gr.top_block, Qt.QWidget):

    def __init__(self):
        gr.top_block.__init__(self, "Digit_Modulation")
        Qt.QWidget.__init__(self)
        self.setWindowTitle("Digit_Modulation (mapper.mapper)")
        qtgui.util.check_set_qss()
        try:
            self.setWindowIcon(Qt.QIcon.fromTheme('gnuradio-grc'))
        except:
            pass
        self.top_scroll_layout = Qt.QVBoxLayout()
        self.setLayout(self.top_scroll_layout)
        self.top_scroll = Qt.QScrollArea()
        self.top_scroll.setFrameStyle(Qt.QFrame.NoFrame)
        self.top_scroll_layout.addWidget(self.top_scroll)
        self.top_scroll.setWidgetResizable(True)
        self.top_widget = Qt.QWidget()
        self.top_scroll.setWidget(self.top_widget)
        self.top_layout = Qt.QVBoxLayout(self.top_widget)
        self.top_grid_layout = Qt.QGridLayout()
        self.top_layout.addLayout(self.top_grid_layout)

        self.settings = Qt.QSettings("GNU Radio", "DIGMod_C_mapper")

        try:
            if StrictVersion(Qt.qVersion()) < StrictVersion("5.0.0"):
                self.restoreGeometry(self.settings.value("geometry").toByteArray())
            else:
                self.restoreGeometry(self.settings.value("geometry"))
        except:
            pass

        ##################################################
        # Variables
        ##################################################
        self.sym_map      = sym_map      = []
        self.sps          = sps          = 4
        self.nfilts       = nfilts       = 32
        self.Alpha        = Alpha        = 0.22
        self.timing_loop_bw = timing_loop_bw = 0.0628
        self.samp_rate    = samp_rate    = 10000
        self.noise_volt   = noise_volt   = 0.01

        # ── CHANGED: QAM16 constellation via gr-mapper symvals ──
        # (matches transmitters.py transmitter_qam16)
        self.modtype      = mapper.QAM16
        self.symvals      = [2,6,14,10,3,7,15,11,1,5,13,9,0,4,12,8]

        # constellation_calcdist for receiver clock sync reference
        # (mapper.mapper uses unnormalized points internally)
        self.const_points = const_points = [-3+3j, -1+3j,  1+3j,  3+3j,
                                             -3+1j, -1+1j,  1+1j,  3+1j,
                                             -3-1j, -1-1j,  1-1j,  3-1j,
                                             -3-3j, -1-3j,  1-3j,  3-3j]
        self.const = const = digital.constellation_calcdist(
            const_points, sym_map, 4, 1).base()

        # RRC taps for receiver pfb_clock_sync (identical to original)
        self.rrc_taps = rrc_taps = firdes.root_raised_cosine(
            nfilts, nfilts, 1.0/float(sps), Alpha, 11*sps*nfilts)

        print(f"modtype : QAM16")
        print(f"symvals : {self.symvals}")
        print(f"K (bits/symbol) : {const.bits_per_symbol()}")

        ##################################################
        # Blocks — Qt GUI (identical to original)
        ##################################################
        self._noise_volt_range = Range(0, 1, 0.01, 0.01, 200)
        self._noise_volt_win   = RangeWidget(
            self._noise_volt_range, self.set_noise_volt,
            'Channel: Noise Voltage', "counter_slider", float)
        self.top_grid_layout.addWidget(self._noise_volt_win, 0, 0, 1, 1)
        for r in range(0, 1):
            self.top_grid_layout.setRowStretch(r, 1)
        for c in range(0, 1):
            self.top_grid_layout.setColumnStretch(c, 1)

        # time sink: after channel model
        self.qtgui_time_sink_x_0_0_0 = qtgui.time_sink_c(
            1024, samp_rate, 'Constellation after Channel Model', 1)
        self.qtgui_time_sink_x_0_0_0.set_update_time(0.10)
        self.qtgui_time_sink_x_0_0_0.set_y_axis(-1, 1)
        self.qtgui_time_sink_x_0_0_0.set_y_label('Amplitude', "")
        self.qtgui_time_sink_x_0_0_0.enable_tags(True)
        self.qtgui_time_sink_x_0_0_0.set_trigger_mode(
            qtgui.TRIG_MODE_FREE, qtgui.TRIG_SLOPE_POS, 0.0, 0, 0, "")
        self.qtgui_time_sink_x_0_0_0.enable_autoscale(True)
        self.qtgui_time_sink_x_0_0_0.enable_grid(False)
        self.qtgui_time_sink_x_0_0_0.enable_axis_labels(True)
        self.qtgui_time_sink_x_0_0_0.enable_control_panel(False)
        self.qtgui_time_sink_x_0_0_0.enable_stem_plot(False)

        labels  = ['Signal 1','Signal 2','Signal 3','Signal 4','Signal 5',
                   'Signal 6','Signal 7','Signal 8','Signal 9','Signal 10']
        widths  = [1]*10
        colors  = ['blue','red','green','black','cyan',
                   'magenta','yellow','dark red','dark green','dark blue']
        alphas  = [1.0]*10
        styles  = [1]*10
        markers = [-1]*10

        for i in range(2):
            if len(labels[i]) == 0:
                if (i % 2 == 0):
                    self.qtgui_time_sink_x_0_0_0.set_line_label(
                        i, "Re{{Data {0}}}".format(i/2))
                else:
                    self.qtgui_time_sink_x_0_0_0.set_line_label(
                        i, "Im{{Data {0}}}".format(i/2))
            else:
                self.qtgui_time_sink_x_0_0_0.set_line_label(i, labels[i])
            self.qtgui_time_sink_x_0_0_0.set_line_width(i, widths[i])
            self.qtgui_time_sink_x_0_0_0.set_line_color(i, colors[i])
            self.qtgui_time_sink_x_0_0_0.set_line_style(i, styles[i])
            self.qtgui_time_sink_x_0_0_0.set_line_marker(i, markers[i])
            self.qtgui_time_sink_x_0_0_0.set_line_alpha(i, alphas[i])

        self._qtgui_time_sink_x_0_0_0_win = sip.wrapinstance(
            self.qtgui_time_sink_x_0_0_0.pyqwidget(), Qt.QWidget)
        self.top_layout.addWidget(self._qtgui_time_sink_x_0_0_0_win)

        # time sink: before channel model
        self.qtgui_time_sink_x_0_0 = qtgui.time_sink_c(
            1024, samp_rate, 'Before Channel Model', 1)
        self.qtgui_time_sink_x_0_0.set_update_time(0.10)
        self.qtgui_time_sink_x_0_0.set_y_axis(-1, 1)
        self.qtgui_time_sink_x_0_0.set_y_label('Amplitude', "")
        self.qtgui_time_sink_x_0_0.enable_tags(True)
        self.qtgui_time_sink_x_0_0.set_trigger_mode(
            qtgui.TRIG_MODE_FREE, qtgui.TRIG_SLOPE_POS, 0.0, 0, 0, "")
        self.qtgui_time_sink_x_0_0.enable_autoscale(True)
        self.qtgui_time_sink_x_0_0.enable_grid(False)
        self.qtgui_time_sink_x_0_0.enable_axis_labels(True)
        self.qtgui_time_sink_x_0_0.enable_control_panel(False)
        self.qtgui_time_sink_x_0_0.enable_stem_plot(False)

        for i in range(2):
            if len(labels[i]) == 0:
                if (i % 2 == 0):
                    self.qtgui_time_sink_x_0_0.set_line_label(
                        i, "Re{{Data {0}}}".format(i/2))
                else:
                    self.qtgui_time_sink_x_0_0.set_line_label(
                        i, "Im{{Data {0}}}".format(i/2))
            else:
                self.qtgui_time_sink_x_0_0.set_line_label(i, labels[i])
            self.qtgui_time_sink_x_0_0.set_line_width(i, widths[i])
            self.qtgui_time_sink_x_0_0.set_line_color(i, colors[i])
            self.qtgui_time_sink_x_0_0.set_line_style(i, styles[i])
            self.qtgui_time_sink_x_0_0.set_line_marker(i, markers[i])
            self.qtgui_time_sink_x_0_0.set_line_alpha(i, alphas[i])

        self._qtgui_time_sink_x_0_0_win = sip.wrapinstance(
            self.qtgui_time_sink_x_0_0.pyqwidget(), Qt.QWidget)
        self.top_layout.addWidget(self._qtgui_time_sink_x_0_0_win)

        # constellation sink (identical to original)
        self.qtgui_const_sink_x_0 = qtgui.const_sink_c(1024, '', 1)
        self.qtgui_const_sink_x_0.set_update_time(0.10)
        self.qtgui_const_sink_x_0.set_y_axis(-2, 2)
        self.qtgui_const_sink_x_0.set_x_axis(-2, 2)
        self.qtgui_const_sink_x_0.set_trigger_mode(
            qtgui.TRIG_MODE_FREE, qtgui.TRIG_SLOPE_POS, 0.0, 0, "")
        self.qtgui_const_sink_x_0.enable_autoscale(False)
        self.qtgui_const_sink_x_0.enable_grid(False)
        self.qtgui_const_sink_x_0.enable_axis_labels(True)

        clabels  = ['']*10
        cwidths  = [1]*10
        ccolors  = ["blue","red","red","red","red","red","red","red","red","red"]
        cstyles  = [0]*10
        cmarkers = [0]*10
        calphas  = [1.0]*10

        for i in range(1):
            if len(clabels[i]) == 0:
                self.qtgui_const_sink_x_0.set_line_label(i, "Data {0}".format(i))
            else:
                self.qtgui_const_sink_x_0.set_line_label(i, clabels[i])
            self.qtgui_const_sink_x_0.set_line_width(i, cwidths[i])
            self.qtgui_const_sink_x_0.set_line_color(i, ccolors[i])
            self.qtgui_const_sink_x_0.set_line_style(i, cstyles[i])
            self.qtgui_const_sink_x_0.set_line_marker(i, cmarkers[i])
            self.qtgui_const_sink_x_0.set_line_alpha(i, calphas[i])

        self._qtgui_const_sink_x_0_win = sip.wrapinstance(
            self.qtgui_const_sink_x_0.pyqwidget(), Qt.QWidget)
        self.top_grid_layout.addWidget(self._qtgui_const_sink_x_0_win, 1, 0, 1, 1)
        for r in range(1, 2):
            self.top_grid_layout.setRowStretch(r, 1)
        for c in range(0, 1):
            self.top_grid_layout.setColumnStretch(c, 1)

        ##################################################
        # Signal blocks
        ##################################################

        # receiver clock sync (identical to original)
        self.digital_pfb_clock_sync_xxx_0 = digital.pfb_clock_sync_ccf(
            sps, timing_loop_bw, rrc_taps, nfilts, nfilts/2, 1.5, 1)

        # ── CHANGED: mapper.mapper instead of generic_mod ──
        # input: unpacked bits (0 or 1) — mapper groups K bits internally
        self.digital_constellation_modulator_0 = mapper.mapper(
            self.modtype, self.symvals)

        # ── CHANGED: separate TX RRC filter (mapper has no internal RRC) ──
        nfilts_tx   = 32
        ntaps_tx    = nfilts_tx * 11 * sps
        rrc_taps_tx = firdes.root_raised_cosine(
            nfilts_tx, nfilts_tx, 1.0, Alpha, ntaps_tx)
        self.rrc_filter_tx = gr_filter.pfb_arb_resampler_ccf(sps, rrc_taps_tx)

        # channel model (identical to original)
        self.channels_channel_model_0 = channels.channel_model(
            noise_voltage=noise_volt,
            frequency_offset=0,
            epsilon=1,
            taps=[1+0j],
            noise_seed=0,
            block_tags=False)

        # throttle (identical to original)
        self.blocks_throttle_0 = blocks.throttle(
            gr.sizeof_gr_complex*1, samp_rate, True)

        # ── CHANGED: source → unpacked bits (mapper takes 0/1 directly) ──
        # (original used packed bytes 0..255 for generic_mod)
        num_bits = 10000 * const.bits_per_symbol() * 8
        bits_data = list(numpy.random.randint(0, 2, num_bits).astype(numpy.uint8))
        self.analog_random_source_x_0 = blocks.vector_source_b(
            bits_data, True)   # repeat=True, unpacked bits

        ##################################################
        # Connections
        ##################################################
        # ── CHANGED: no pack block needed — mapper takes raw bits directly ──
        self.connect((self.analog_random_source_x_0, 0),
                     (self.digital_constellation_modulator_0, 0))

        # ── CHANGED: insert RRC between mapper and throttle ──
        self.connect((self.digital_constellation_modulator_0, 0),
                     (self.rrc_filter_tx, 0))
        self.connect((self.rrc_filter_tx, 0),
                     (self.blocks_throttle_0, 0))

        # ── CHANGED: time sink taps from rrc_filter_tx ──
        self.connect((self.rrc_filter_tx, 0),
                     (self.qtgui_time_sink_x_0_0, 0))

        # channel and receiver (identical to original)
        self.connect((self.blocks_throttle_0, 0),
                     (self.channels_channel_model_0, 0))
        self.connect((self.channels_channel_model_0, 0),
                     (self.digital_pfb_clock_sync_xxx_0, 0))
        self.connect((self.channels_channel_model_0, 0),
                     (self.qtgui_time_sink_x_0_0_0, 0))
        self.connect((self.digital_pfb_clock_sync_xxx_0, 0),
                     (self.qtgui_const_sink_x_0, 0))

    def closeEvent(self, event):
        self.settings = Qt.QSettings("GNU Radio", "DIGMod_C_mapper")
        self.settings.setValue("geometry", self.saveGeometry())
        event.accept()

    # ── getters/setters (identical to original) ──
    def get_sym_map(self):         return self.sym_map
    def set_sym_map(self, v):      self.sym_map = v

    def get_sps(self):             return self.sps
    def set_sps(self, sps):
        self.sps = sps
        self.set_rrc_taps(firdes.root_raised_cosine(
            self.nfilts, self.nfilts, 1.0/float(self.sps),
            self.Alpha, 11*self.sps*self.nfilts))

    def get_nfilts(self):          return self.nfilts
    def set_nfilts(self, nfilts):
        self.nfilts = nfilts
        self.set_rrc_taps(firdes.root_raised_cosine(
            self.nfilts, self.nfilts, 1.0/float(self.sps),
            self.Alpha, 11*self.sps*self.nfilts))

    def get_const_points(self):    return self.const_points
    def set_const_points(self, v): self.const_points = v

    def get_Alpha(self):           return self.Alpha
    def set_Alpha(self, Alpha):
        self.Alpha = Alpha
        self.set_rrc_taps(firdes.root_raised_cosine(
            self.nfilts, self.nfilts, 1.0/float(self.sps),
            self.Alpha, 11*self.sps*self.nfilts))

    def get_timing_loop_bw(self):  return self.timing_loop_bw
    def set_timing_loop_bw(self, v):
        self.timing_loop_bw = v
        self.digital_pfb_clock_sync_xxx_0.set_loop_bandwidth(self.timing_loop_bw)

    def get_samp_rate(self):       return self.samp_rate
    def set_samp_rate(self, samp_rate):
        self.samp_rate = samp_rate
        self.blocks_throttle_0.set_sample_rate(self.samp_rate)
        self.qtgui_time_sink_x_0_0.set_samp_rate(self.samp_rate)
        self.qtgui_time_sink_x_0_0_0.set_samp_rate(self.samp_rate)

    def get_rrc_taps(self):        return self.rrc_taps
    def set_rrc_taps(self, rrc_taps):
        self.rrc_taps = rrc_taps
        self.digital_pfb_clock_sync_xxx_0.update_taps(self.rrc_taps)

    def get_noise_volt(self):      return self.noise_volt
    def set_noise_volt(self, noise_volt):
        self.noise_volt = noise_volt
        self.channels_channel_model_0.set_noise_voltage(self.noise_volt)

    def get_const(self):           return self.const
    def set_const(self, const):    self.const = const


##################################################
# main — with frame saving (identical to original)
##################################################
def main(top_block_cls=DIGMod_C_mapper, options=None, timeout_ms=5000):

    if StrictVersion("4.5.0") <= StrictVersion(Qt.qVersion()) < StrictVersion("5.0.0"):
        style = gr.prefs().get_string('qtgui', 'style', 'raster')
        Qt.QApplication.setGraphicsSystem(style)
    qapp = Qt.QApplication(sys.argv)

    tb = top_block_cls()

    # add vector sinks to capture raw IQ data
    snk_before = gr_blocks.vector_sink_c()
    snk_after  = gr_blocks.vector_sink_c()

    # tap after TX RRC filter (before channel)
    tb.connect((tb.rrc_filter_tx, 0),            (snk_before, 0))
    # tap after channel model
    tb.connect((tb.channels_channel_model_0, 0), (snk_after,  0))

    tb.start()
    tb.show()

    def sig_handler(sig=None, frame=None):
        Qt.QApplication.quit()

    signal.signal(signal.SIGINT,  sig_handler)
    signal.signal(signal.SIGTERM, sig_handler)

    alive_timer = Qt.QTimer()
    alive_timer.start(500)
    alive_timer.timeout.connect(lambda: None)

    def stop_flowgraph():
        tb.stop()
        tb.wait()
        print(f"Flowgraph stopped after {timeout_ms}ms — saving frames...")

        s_before = np.array(snk_before.data(), dtype=np.complex64)
        s_after  = np.array(snk_after.data(),  dtype=np.complex64)

        print(f"  s_before samples : {len(s_before)}")
        print(f"  s_after  samples : {len(s_after)}")

        m = 500
        N = min(1024, len(s_before), len(s_after))

        if N <= m:
            print(f"  Not enough samples (N={N}, m={m}) — increase timeout_ms")
            return

        sb = s_before[m:N]
        sa = s_after[m:N]
        t  = np.arange(len(sb)) / tb.samp_rate * 1e3

        print(f"  Plotting {len(sb)} samples ({t[-1]:.2f} ms)")

        fig, axes = plt.subplots(2, 2, figsize=(14, 8))
        fig.suptitle("DIGMod_C_mapper (mapper.mapper) — captured frames", fontsize=13)

        axes[0, 0].plot(t, np.real(sb), linewidth=0.8, color='steelblue')
        axes[0, 0].set_title("Before channel — Real (I)")
        axes[0, 0].set_xlabel("Time (ms)")
        axes[0, 0].set_ylabel("Amplitude")
        axes[0, 0].grid(True, alpha=0.4)

        axes[0, 1].plot(t, np.imag(sb), linewidth=0.8, color='steelblue')
        axes[0, 1].set_title("Before channel — Imag (Q)")
        axes[0, 1].set_xlabel("Time (ms)")
        axes[0, 1].set_ylabel("Amplitude")
        axes[0, 1].grid(True, alpha=0.4)

        axes[1, 0].plot(t, np.real(sa), linewidth=0.8, color='darkorange')
        axes[1, 0].set_title("After channel — Real (I)")
        axes[1, 0].set_xlabel("Time (ms)")
        axes[1, 0].set_ylabel("Amplitude")
        axes[1, 0].grid(True, alpha=0.4)

        axes[1, 1].plot(t, np.imag(sa), linewidth=0.8, color='darkorange')
        axes[1, 1].set_title("After channel — Imag (Q)")
        axes[1, 1].set_xlabel("Time (ms)")
        axes[1, 1].set_ylabel("Amplitude")
        axes[1, 1].grid(True, alpha=0.4)

        plt.tight_layout()
        save_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "DIGMod_C_mapper_frames.png")
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"Saved: {save_path}")

        np_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "DIGMod_C_mapper_frames.npz")
        np.savez(np_path, before=s_before, after=s_after, samp_rate=tb.samp_rate)
        print(f"Saved: {np_path}")
        print(f"Close window to exit.")

    quit_timer = Qt.QTimer()
    quit_timer.setSingleShot(True)
    quit_timer.timeout.connect(stop_flowgraph)
    quit_timer.start(timeout_ms)

    def quitting():
        tb.stop()
        tb.wait()

    qapp.aboutToQuit.connect(quitting)
    qapp.exec_()


if __name__ == '__main__':
    main(timeout_ms=5000)
