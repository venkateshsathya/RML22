#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# SPDX-License-Identifier: GPL-3.0
#
# GNU Radio Python Flow Graph
# Title: Digit_Modulation (transmitters.py selectable version)
# Author: Kyungsup Kim
# GNU Radio version: 3.8.3.1
#
# Usage:
#   python DIGMod_v4.py --mod BPSK
#   python DIGMod_v4.py --mod QPSK
#   python DIGMod_v4.py --mod 8PSK
#   python DIGMod_v4.py --mod PAM4
#   python DIGMod_v4.py --mod QAM16
#   python DIGMod_v4.py --mod QAM64
#   python DIGMod_v4.py --mod GFSK
#   python DIGMod_v4.py --mod CPFSK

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
import sys
import signal
import os
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from gnuradio import blocks as gr_blocks
from gnuradio import eng_notation
from gnuradio.qtgui import Range, RangeWidget
from gnuradio import qtgui

# ── import all transmitters from transmitters.py ──
sys.path.append('/media/database/kskim_db/AMR-Benchmark/RML22/RML22_code/')
from transmitters import (
    transmitter_bpsk,
    transmitter_qpsk,
    transmitter_8psk,
    transmitter_pam4,
    transmitter_qam16,
    transmitter_qam64,
    transmitter_gfsk,
    transmitter_cpfsk,
)

# ── modulation registry ──
MODULATION_MAP = {
    'BPSK'  : transmitter_bpsk,
    'QPSK'  : transmitter_qpsk,
    '8PSK'  : transmitter_8psk,
    'PAM4'  : transmitter_pam4,
    'QAM16' : transmitter_qam16,
    'QAM64' : transmitter_qam64,
    'GFSK'  : transmitter_gfsk,
    'CPFSK' : transmitter_cpfsk,
}

# special init args for non-standard transmitters
MODULATION_ARGS = {
    'GFSK'  : {'samples_per_symbol': 4, 'sensitivity': 0.35, 'bt': 0.35},
    'CPFSK' : {'mod_index': 0.5, 'samples_per_symbol': 4},
}


def make_transmitter(modname, sps, excess_bw):
    """Instantiate the correct transmitter class from transmitters.py."""
    cls = MODULATION_MAP[modname]
    if modname in MODULATION_ARGS:
        return cls(**MODULATION_ARGS[modname])
    else:
        return cls(samples_per_symbol=sps, excess_bw=excess_bw)


class DIGMod_v4(gr.top_block, Qt.QWidget):

    def __init__(self, modname='QAM16'):
        gr.top_block.__init__(self, "Digit_Modulation")
        Qt.QWidget.__init__(self)
        self.setWindowTitle(f"Digit_Modulation — {modname} (transmitters.py)")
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

        self.settings = Qt.QSettings("GNU Radio", "DIGMod_v4")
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
        self.modname        = modname
        self.sps            = sps            = 4
        self.nfilts         = nfilts         = 32
        self.Alpha          = Alpha          = 0.22
        self.timing_loop_bw = timing_loop_bw = 0.0628
        self.samp_rate      = samp_rate      = 10000
        self.noise_volt     = noise_volt     = 0.01

        # RRC taps for receiver clock sync
        self.rrc_taps = rrc_taps = firdes.root_raised_cosine(
            nfilts, nfilts, 1.0/float(sps), Alpha, 11*sps*nfilts)

        print(f"Modulation : {modname}")
        print(f"SPS        : {sps}")
        print(f"Alpha      : {Alpha}")

        ##################################################
        # Qt GUI blocks (identical to DIGMod_v3)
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
            1024, samp_rate, f'{modname} — after Channel Model', 1)
        self.qtgui_time_sink_x_0_0_0.set_update_time(0.10)
        self.qtgui_time_sink_x_0_0_0.set_y_axis(-2, 2)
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
            1024, samp_rate, f'{modname} — Before Channel Model', 1)
        self.qtgui_time_sink_x_0_0.set_update_time(0.10)
        self.qtgui_time_sink_x_0_0.set_y_axis(-2, 2)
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

        # constellation sink
        self.qtgui_const_sink_x_0 = qtgui.const_sink_c(1024, modname, 1)
        self.qtgui_const_sink_x_0.set_update_time(0.10)
        self.qtgui_const_sink_x_0.set_y_axis(-2, 2)
        self.qtgui_const_sink_x_0.set_x_axis(-2, 2)
        self.qtgui_const_sink_x_0.set_trigger_mode(
            qtgui.TRIG_MODE_FREE, qtgui.TRIG_SLOPE_POS, 0.0, 0, "")
        self.qtgui_const_sink_x_0.enable_autoscale(True)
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
                self.qtgui_const_sink_x_0.set_line_label(i, modname)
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

        # receiver clock sync
        self.digital_pfb_clock_sync_xxx_0 = digital.pfb_clock_sync_ccf(
            sps, timing_loop_bw, rrc_taps, nfilts, nfilts/2, 1.5, 1)

        # ── CHANGED: instantiate transmitter from transmitters.py ──
        self.digital_constellation_modulator_0 = make_transmitter(
            modname, sps, Alpha)
        print(f"Transmitter  : {type(self.digital_constellation_modulator_0).__name__}")

        # channel model
        self.channels_channel_model_0 = channels.channel_model(
            noise_voltage=noise_volt,
            frequency_offset=0,
            epsilon=1,
            taps=[1+0j],
            noise_seed=0,
            block_tags=False)

        # throttle
        self.blocks_throttle_0 = blocks.throttle(
            gr.sizeof_gr_complex*1, samp_rate, True)

        # ── source: unpacked bits (transmitters.py takes 0/1 bits directly) ──
        num_bits = 100000
        bits_data = list(numpy.random.randint(0, 2, num_bits).astype(numpy.uint8))
        self.src  = blocks.vector_source_b(bits_data, True)  # repeat=True
        print(f"Source bits  : {num_bits} (repeat=True)")

        ##################################################
        # Connections
        ##################################################
        self.connect((self.src, 0),
                     (self.digital_constellation_modulator_0, 0))
        self.connect((self.digital_constellation_modulator_0, 0),
                     (self.blocks_throttle_0, 0))
        self.connect((self.digital_constellation_modulator_0, 0),
                     (self.qtgui_time_sink_x_0_0, 0))
        self.connect((self.blocks_throttle_0, 0),
                     (self.channels_channel_model_0, 0))
        self.connect((self.channels_channel_model_0, 0),
                     (self.digital_pfb_clock_sync_xxx_0, 0))
        self.connect((self.channels_channel_model_0, 0),
                     (self.qtgui_time_sink_x_0_0_0, 0))
        self.connect((self.digital_pfb_clock_sync_xxx_0, 0),
                     (self.qtgui_const_sink_x_0, 0))

    def closeEvent(self, event):
        self.settings = Qt.QSettings("GNU Radio", "DIGMod_v4")
        self.settings.setValue("geometry", self.saveGeometry())
        event.accept()

    # ── getters/setters ──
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


##################################################
# main
##################################################
def main(top_block_cls=DIGMod_v4, options=None, timeout_ms=5000, modname='QAM16'):

    if StrictVersion("4.5.0") <= StrictVersion(Qt.qVersion()) < StrictVersion("5.0.0"):
        style = gr.prefs().get_string('qtgui', 'style', 'raster')
        Qt.QApplication.setGraphicsSystem(style)
    qapp = Qt.QApplication(sys.argv)

    tb = top_block_cls(modname=modname)

    # vector sinks to capture IQ data
    snk_before = gr_blocks.vector_sink_c()
    snk_after  = gr_blocks.vector_sink_c()

    tb.connect((tb.digital_constellation_modulator_0, 0), (snk_before, 0))
    tb.connect((tb.channels_channel_model_0, 0),          (snk_after,  0))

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
        N = min(2048, len(s_before), len(s_after))

        if N <= m:
            print(f"  Not enough samples (N={N}, m={m}) — increase timeout_ms")
            return

        sb = s_before[m:N]
        sa = s_after[m:N]
        t  = np.arange(len(sb)) / tb.samp_rate * 1e3

        print(f"  Plotting {len(sb)} samples ({t[-1]:.2f} ms)")

        fig, axes = plt.subplots(2, 3, figsize=(18, 8))
        fig.suptitle(f"DIGMod_v4 — {modname} (transmitters.py)", fontsize=13)

        # before channel — Real
        axes[0, 0].plot(t, np.real(sb), linewidth=0.8, color='steelblue')
        axes[0, 0].set_title(f"{modname} Before channel — Real (I)")
        axes[0, 0].set_xlabel("Time (ms)"); axes[0, 0].set_ylabel("Amplitude")
        axes[0, 0].grid(True, alpha=0.4)

        # before channel — Imag
        axes[0, 1].plot(t, np.imag(sb), linewidth=0.8, color='steelblue')
        axes[0, 1].set_title(f"{modname} Before channel — Imag (Q)")
        axes[0, 1].set_xlabel("Time (ms)"); axes[0, 1].set_ylabel("Amplitude")
        axes[0, 1].grid(True, alpha=0.4)

        # before channel — constellation
        axes[0, 2].scatter(np.real(sb), np.imag(sb), s=1, alpha=0.3, color='steelblue')
        axes[0, 2].set_title(f"{modname} Before channel — Constellation")
        axes[0, 2].set_xlabel("I"); axes[0, 2].set_ylabel("Q")
        axes[0, 2].set_aspect('equal'); axes[0, 2].grid(True, alpha=0.3)
        axes[0, 2].axhline(0, color='k', linewidth=0.5)
        axes[0, 2].axvline(0, color='k', linewidth=0.5)

        # after channel — Real
        axes[1, 0].plot(t, np.real(sa), linewidth=0.8, color='darkorange')
        axes[1, 0].set_title(f"{modname} After channel — Real (I)")
        axes[1, 0].set_xlabel("Time (ms)"); axes[1, 0].set_ylabel("Amplitude")
        axes[1, 0].grid(True, alpha=0.4)

        # after channel — Imag
        axes[1, 1].plot(t, np.imag(sa), linewidth=0.8, color='darkorange')
        axes[1, 1].set_title(f"{modname} After channel — Imag (Q)")
        axes[1, 1].set_xlabel("Time (ms)"); axes[1, 1].set_ylabel("Amplitude")
        axes[1, 1].grid(True, alpha=0.4)

        # after channel — constellation
        axes[1, 2].scatter(np.real(sa), np.imag(sa), s=1, alpha=0.3, color='darkorange')
        axes[1, 2].set_title(f"{modname} After channel — Constellation")
        axes[1, 2].set_xlabel("I"); axes[1, 2].set_ylabel("Q")
        axes[1, 2].set_aspect('equal'); axes[1, 2].grid(True, alpha=0.3)
        axes[1, 2].axhline(0, color='k', linewidth=0.5)
        axes[1, 2].axvline(0, color='k', linewidth=0.5)

        plt.tight_layout()
        save_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            f"DIGMod_v4_{modname}_frames.png")
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"Saved: {save_path}")

        np_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            f"DIGMod_v4_{modname}_frames.npz")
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
    # ── argument parser ──
    parser = argparse.ArgumentParser(
        description='DIGMod_v4 — selectable modulation from transmitters.py')
    parser.add_argument(
        '--mod', type=str, default='QAM16',
        choices=list(MODULATION_MAP.keys()),
        help=f"Modulation type. Choices: {list(MODULATION_MAP.keys())}")
    parser.add_argument(
        '--timeout', type=int, default=5000,
        help='Flowgraph run time in ms (default: 5000)')
    args = parser.parse_args()

    print(f"Selected modulation : {args.mod}")
    print(f"Timeout             : {args.timeout} ms")
    print(f"Available mods      : {list(MODULATION_MAP.keys())}")

    main(modname=args.mod, timeout_ms=args.timeout)
