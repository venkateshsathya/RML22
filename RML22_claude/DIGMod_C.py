#!/usr/bin/env python3
# -*- coding: utf-8 -*-

#
# SPDX-License-Identifier: GPL-3.0
#
# GNU Radio Python Flow Graph
# Title: Digit_Modulation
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
import numpy
from gnuradio import channels
from gnuradio import digital
from gnuradio import gr
import sys
import signal
from argparse import ArgumentParser
from gnuradio.eng_arg import eng_float, intx
from gnuradio import eng_notation
from gnuradio.qtgui import Range, RangeWidget

from gnuradio import qtgui

class DIGMod_C(gr.top_block, Qt.QWidget):

    def __init__(self):
        gr.top_block.__init__(self, "Digit_Modulation")
        Qt.QWidget.__init__(self)
        self.setWindowTitle("Digit_Modulation")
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

        self.settings = Qt.QSettings("GNU Radio", "DIGMod_C")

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
        self.sym_map = sym_map = []
        self.sps = sps = 4
        self.nfilts = nfilts = 32
        

        const_points_16psk = [
            1.0000+0.0000j,  # bit= 0  0000  angle=  0.0°
            0.9239+0.3827j,  # bit= 1  0001  angle= 22.5°
            0.7071+0.7071j,  # bit= 2  0010  angle= 67.5°  ← Gray: pos 3
            0.8660+0.5000j,  # bit= 3  0011  angle= 45.0°  ← Gray: pos 2
            0.0000+1.0000j,  # bit= 4  0100  angle= 90.0°  ← Gray: pos 6 ... wait
            -0.3827+0.9239j,  # bit= 5  0101
            -0.7071+0.7071j,  # bit= 6  0110
            -0.3827+0.9239j,  # bit= 7  0111
            -1.0000+0.0000j,  # bit= 8  1000
            -0.9239-0.3827j,  # bit= 9  1001
            -0.7071-0.7071j,  # bit=10  1010
            -0.8660-0.5000j,  # bit=11  1011
            0.0000-1.0000j,  # bit=12  1100
            0.3827-0.9239j,  # bit=13  1101
            0.7071-0.7071j,  # bit=14  1110
            0.9239-0.3827j,  # bit=15  1111
            ]
        const_points_32psk = [
            1.0000+0.0000j,  # bit= 0  00000  angle=  0.000°
            0.9952+0.0980j,  # bit= 1  00001  angle= 11.250°
            0.9569+0.2903j,  # bit= 2  00010  angle= 22.500°  ← Gray pos 3 ... wait
            0.9808+0.1951j,  # bit= 3  00011  angle= 11.250°
            0.8315+0.5556j,  # bit= 4  00100
            0.7730+0.6344j,  # bit= 5  00101
            0.8819+0.4714j,  # bit= 6  00110
            0.9239+0.3827j,  # bit= 7  00111
            0.3827+0.9239j,  # bit= 8  01000
            0.2903+0.9569j,  # bit= 9  01001
            0.1951+0.9808j,  # bit=10  01010
            0.0980+0.9952j,  # bit=11  01011
            0.5556+0.8315j,  # bit=12  01100
            0.4714+0.8819j,  # bit=13  01101
            0.6344+0.7730j,  # bit=14  01110
            0.7071+0.7071j,  # bit=15  01111
            -1.0000+0.0000j,  # bit=16  10000
            -0.9952+0.0980j,  # bit=17  10001
            -0.9808+0.1951j,  # bit=18  10010
            -0.9569+0.2903j,  # bit=19  10011
            -0.9239+0.3827j,  # bit=20  10100
            -0.8819+0.4714j,  # bit=21  10101
            -0.7730+0.6344j,  # bit=22  10110
            -0.8315+0.5556j,  # bit=23  10111
            -0.0980+0.9952j,  # bit=24  11000
            -0.0000+1.0000j,  # bit=25  11001
            -0.1951+0.9808j,  # bit=26  11010
            -0.2903+0.9569j,  # bit=27  11011
            -0.4714+0.8819j,  # bit=28  11100
            -0.5556+0.8315j,  # bit=29  11101
            -0.7071+0.7071j,  # bit=30  11110
            -0.6344+0.7730j,  # bit=31  11111
         ]
        const_points_64psk = [
                1.0000+0.0000j,  # bit= 0  000000  angle=  0.000°
                0.9952+0.0980j,  # bit= 1  000001  angle=  5.625°
                0.9808+0.1951j,  # bit= 2  000010  angle= 11.250°
                0.9877+0.1564j,  # bit= 3  000011  angle=  8.438°
                0.9239+0.3827j,  # bit= 4  000100  angle= 22.500°
                0.9135+0.4067j,  # bit= 5  000101  angle= 24.375°  (approx)
                0.9511+0.3090j,  # bit= 6  000110
                0.9659+0.2588j,  # bit= 7  000111
                0.7071+0.7071j,  # bit= 8  001000  angle= 45.000°
                0.6691+0.7431j,  # bit= 9  001001
                0.7390+0.6736j,  # bit=10  001010
                0.7730+0.6344j,  # bit=11  001011
                0.8090+0.5878j,  # bit=12  001100
                0.8315+0.5556j,  # bit=13  001101
                0.8819+0.4714j,  # bit=14  001110
                0.8660+0.5000j,  # bit=15  001111
                0.0000+1.0000j,  # bit=16  010000  angle= 90.000°
                -0.0980+0.9952j,  # bit=17  010001
                0.0980+0.9952j,  # bit=18  010010
                0.0491+0.9988j,  # bit=19  010011
                0.3827+0.9239j,  # bit=20  010100
                0.3090+0.9511j,  # bit=21  010101
                0.2588+0.9659j,  # bit=22  010110
                0.1951+0.9808j,  # bit=23  010111
                0.5556+0.8315j,  # bit=24  011000
                0.5000+0.8660j,  # bit=25  011001
                0.5878+0.8090j,  # bit=26  011010
                0.6344+0.7730j,  # bit=27  011011
                0.4714+0.8819j,  # bit=28  011100
                0.4067+0.9135j,  # bit=29  011101
                0.1564+0.9877j,  # bit=30  011110
                0.3090+0.9511j,  # bit=31  011111
                -1.0000+0.0000j,  # bit=32  100000  angle=180.000°
                -0.9952+0.0980j,  # bit=33  100001
                -0.9952-0.0980j,  # bit=34  100010
                -0.9877-0.1564j,  # bit=35  100011
                -0.9239+0.3827j,  # bit=36  100100
                -0.9239-0.3827j,  # bit=37  100101
                -0.9659+0.2588j,  # bit=38  100110
                -0.9511+0.3090j,  # bit=39  100111
                -0.7071-0.7071j,  # bit=40  101000  angle=225.000°
                -0.6691-0.7431j,  # bit=41  101001
                -0.7390-0.6736j,  # bit=42  101010
                -0.7730-0.6344j,  # bit=43  101011
                -0.8090-0.5878j,  # bit=44  101100
                -0.8315-0.5556j,  # bit=45  101101
                -0.8819-0.4714j,  # bit=46  101110
                -0.8660-0.5000j,  # bit=47  101111
                0.0000-1.0000j,  # bit=48  110000  angle=270.000°
                0.0980-0.9952j,  # bit=49  110001
                -0.0980-0.9952j,  # bit=50  110010
                -0.0491-0.9988j,  # bit=51  110011
                -0.3827-0.9239j,  # bit=52  110100
                -0.3090-0.9511j,  # bit=53  110101
                -0.2588-0.9659j,  # bit=54  110110
                -0.1951-0.9808j,  # bit=55  110111
                -0.5556-0.8315j,  # bit=56  111000
                -0.5000-0.8660j,  # bit=57  111001
                -0.5878-0.8090j,  # bit=58  111010
                -0.6344-0.7730j,  # bit=59  111011
                -0.4714-0.8819j,  # bit=60  111100
                -0.4067-0.9135j,  # bit=61  111101
                -0.1564-0.9877j,  # bit=62  111110
                -0.3090-0.9511j,  # bit=63  111111
            ]
        const_points_16qam = [-3+3j,  -1+3j,   1+3j,   3+3j, -3+1j,  -1+1j,   1+1j,   3+1j, -3-1j,  -1-1j,   1-1j,   3-1j, -3-3j,  -1-3j,   1-3j,   3-3j]
        
        const_points_32qam = [
            #        Re=-5   Re=-3   Re=-1   Re=+1   Re=+3   Re=+5
                    -3+5j,  -1+5j,   1+5j,   3+5j,           # Im=+5  (no ±5 corners)
                    -5+3j,  -3+3j,  -1+3j,   1+3j,   3+3j,   5+3j,          # Im=+3
                    -5+1j,  -3+1j,  -1+1j,   1+1j,   3+1j,   5+1j,          # Im=+1
                    -5-1j,  -3-1j,  -1-1j,   1-1j,   3-1j,   5-1j,          # Im=-1
                    -5-3j,  -3-3j,  -1-3j,   1-3j,   3-3j,   5-3j,          # Im=-3
                    -3-5j,  -1-5j,   1-5j,   3-5j,           # Im=-5  (no ±5 corners)
            ]   
        const_points_64qam = [
            -7+7j, -5+7j, -3+7j, -1+7j,  1+7j,  3+7j,  5+7j,  7+7j,  # Im=+7
            -7+5j, -5+5j, -3+5j, -1+5j,  1+5j,  3+5j,  5+5j,  7+5j,  # Im=+5
            -7+3j, -5+3j, -3+3j, -1+3j,  1+3j,  3+3j,  5+3j,  7+3j,  # Im=+3
            -7+1j, -5+1j, -3+1j, -1+1j,  1+1j,  3+1j,  5+1j,  7+1j,  # Im=+1
            -7-1j, -5-1j, -3-1j, -1-1j,  1-1j,  3-1j,  5-1j,  7-1j,  # Im=-1
            -7-3j, -5-3j, -3-3j, -1-3j,  1-3j,  3-3j,  5-3j,  7-3j,  # Im=-3
            -7-5j, -5-5j, -3-5j, -1-5j,  1-5j,  3-5j,  5-5j,  7-5j,  # Im=-5
            -7-7j, -5-7j, -3-7j, -1-7j,  1-7j,  3-7j,  5-7j,  7-7j,  # Im=-7
            ]
        const_points_128qam = [
                #  corners(-11,+11),(-9,+11),(+9,+11),(+11,+11) REMOVED
                            -7+11j, -5+11j, -3+11j, -1+11j,  1+11j,  3+11j,  5+11j,  7+11j,          # Im=+11
                -11+9j,  -9+9j,  -7+9j,  -5+9j,  -3+9j,  -1+9j,   1+9j,   3+9j,   5+9j,   7+9j,   9+9j,  11+9j,  # Im=+9
                -11+7j,  -9+7j,  -7+7j,  -5+7j,  -3+7j,  -1+7j,   1+7j,   3+7j,   5+7j,   7+7j,   9+7j,  11+7j,  # Im=+7
                -11+5j,  -9+5j,  -7+5j,  -5+5j,  -3+5j,  -1+5j,   1+5j,   3+5j,   5+5j,   7+5j,   9+5j,  11+5j,  # Im=+5
                -11+3j,  -9+3j,  -7+3j,  -5+3j,  -3+3j,  -1+3j,   1+3j,   3+3j,   5+3j,   7+3j,   9+3j,  11+3j,  # Im=+3
                -11+1j,  -9+1j,  -7+1j,  -5+1j,  -3+1j,  -1+1j,   1+1j,   3+1j,   5+1j,   7+1j,   9+1j,  11+1j,  # Im=+1
                -11-1j,  -9-1j,  -7-1j,  -5-1j,  -3-1j,  -1-1j,   1-1j,   3-1j,   5-1j,   7-1j,   9-1j,  11-1j,  # Im=-1
                -11-3j,  -9-3j,  -7-3j,  -5-3j,  -3-3j,  -1-3j,   1-3j,   3-3j,   5-3j,   7-3j,   9-3j,  11-3j,  # Im=-3
                -11-5j,  -9-5j,  -7-5j,  -5-5j,  -3-5j,  -1-5j,   1-5j,   3-5j,   5-5j,   7-5j,   9-5j,  11-5j,  # Im=-5
                -11-7j,  -9-7j,  -7-7j,  -5-7j,  -3-7j,  -1-7j,   1-7j,   3-7j,   5-7j,   7-7j,   9-7j,  11-7j,  # Im=-7
                -11-9j,  -9-9j,  -7-9j,  -5-9j,  -3-9j,  -1-9j,   1-9j,   3-9j,   5-9j,   7-9j,   9-9j,  11-9j,  # Im=-9
                            -7-11j, -5-11j, -3-11j, -1-11j,  1-11j,  3-11j,  5-11j,  7-11j,          # Im=-11
            ]
        const_points_256qam = [
                -15+15j, -13+15j, -11+15j,  -9+15j,  -7+15j,  -5+15j,  -3+15j,  -1+15j,   1+15j,   3+15j,   5+15j,   7+15j,   9+15j,  11+15j,  13+15j,  15+15j,  # Im=+15
                -15+13j, -13+13j, -11+13j,  -9+13j,  -7+13j,  -5+13j,  -3+13j,  -1+13j,   1+13j,   3+13j,   5+13j,   7+13j,   9+13j,  11+13j,  13+13j,  15+13j,  # Im=+13
                -15+11j, -13+11j, -11+11j,  -9+11j,  -7+11j,  -5+11j,  -3+11j,  -1+11j,   1+11j,   3+11j,   5+11j,   7+11j,   9+11j,  11+11j,  13+11j,  15+11j,  # Im=+11
                -15 +9j, -13 +9j, -11 +9j,  -9 +9j,  -7 +9j,  -5 +9j,  -3 +9j,  -1 +9j,   1 +9j,   3 +9j,   5 +9j,   7 +9j,   9 +9j,  11 +9j,  13 +9j,  15 +9j,  # Im=+9
                -15 +7j, -13 +7j, -11 +7j,  -9 +7j,  -7 +7j,  -5 +7j,  -3 +7j,  -1 +7j,   1 +7j,   3 +7j,   5 +7j,   7 +7j,   9 +7j,  11 +7j,  13 +7j,  15 +7j,  # Im=+7
                -15 +5j, -13 +5j, -11 +5j,  -9 +5j,  -7 +5j,  -5 +5j,  -3 +5j,  -1 +5j,   1 +5j,   3 +5j,   5 +5j,   7 +5j,   9 +5j,  11 +5j,  13 +5j,  15 +5j,  # Im=+5
                -15 +3j, -13 +3j, -11 +3j,  -9 +3j,  -7 +3j,  -5 +3j,  -3 +3j,  -1 +3j,   1 +3j,   3 +3j,   5 +3j,   7 +3j,   9 +3j,  11 +3j,  13 +3j,  15 +3j,  # Im=+3
                -15 +1j, -13 +1j, -11 +1j,  -9 +1j,  -7 +1j,  -5 +1j,  -3 +1j,  -1 +1j,   1 +1j,   3 +1j,   5 +1j,   7 +1j,   9 +1j,  11 +1j,  13 +1j,  15 +1j,  # Im=+1
                -15 -1j, -13 -1j, -11 -1j,  -9 -1j,  -7 -1j,  -5 -1j,  -3 -1j,  -1 -1j,   1 -1j,   3 -1j,   5 -1j,   7 -1j,   9 -1j,  11 -1j,  13 -1j,  15 -1j,  # Im=-1
                -15 -3j, -13 -3j, -11 -3j,  -9 -3j,  -7 -3j,  -5 -3j,  -3 -3j,  -1 -3j,   1 -3j,   3 -3j,   5 -3j,   7 -3j,   9 -3j,  11 -3j,  13 -3j,  15 -3j,  # Im=-3
                -15 -5j, -13 -5j, -11 -5j,  -9 -5j,  -7 -5j,  -5 -5j,  -3 -5j,  -1 -5j,   1 -5j,   3 -5j,   5 -5j,   7 -5j,   9 -5j,  11 -5j,  13 -5j,  15 -5j,  # Im=-5
                -15 -7j, -13 -7j, -11 -7j,  -9 -7j,  -7 -7j,  -5 -7j,  -3 -7j,  -1 -7j,   1 -7j,   3 -7j,   5 -7j,   7 -7j,   9 -7j,  11 -7j,  13 -7j,  15 -7j,  # Im=-7
                -15 -9j, -13 -9j, -11 -9j,  -9 -9j,  -7 -9j,  -5 -9j,  -3 -9j,  -1 -9j,   1 -9j,   3 -9j,   5 -9j,   7 -9j,   9 -9j,  11 -9j,  13 -9j,  15 -9j,  # Im=-9
                -15-11j, -13-11j, -11-11j,  -9-11j,  -7-11j,  -5-11j,  -3-11j,  -1-11j,   1-11j,   3-11j,   5-11j,   7-11j,   9-11j,  11-11j,  13-11j,  15-11j,  # Im=-11
                -15-13j, -13-13j, -11-13j,  -9-13j,  -7-13j,  -5-13j,  -3-13j,  -1-13j,   1-13j,   3-13j,   5-13j,   7-13j,   9-13j,  11-13j,  13-13j,  15-13j,  # Im=-13
                -15-15j, -13-15j, -11-15j,  -9-15j,  -7-15j,  -5-15j,  -3-15j,  -1-15j,   1-15j,   3-15j,   5-15j,   7-15j,   9-15j,  11-15j,  13-15j,  15-15j,  # Im=-15
            ]
        #self.const_points = const_points = [-3+3j,  -1+3j,   1+3j,   3+3j, -3+1j,  -1+1j,   1+1j,   3+1j, -3-1j,  -1-1j,   1-1j,   3-1j, -3-3j,  -1-3j,   1-3j,   3-3j]
        self.const_points = const_points = const_points_128qam
        self.Alpha = Alpha = 0.22
        self.timing_loop_bw = timing_loop_bw = 0.0628
        self.samp_rate = samp_rate = 10000
        self.rrc_taps = rrc_taps = firdes.root_raised_cosine(nfilts, nfilts, 1.0/float(sps), Alpha, 11*sps*nfilts)
        self.noise_volt = noise_volt = 0.001
        self.const = const = digital.constellation_calcdist(const_points, sym_map,
        4, 1).base()

        ##################################################
        # Blocks
        ##################################################
        self._noise_volt_range = Range(0, 1, 0.01, 0.01, 200)
        self._noise_volt_win = RangeWidget(self._noise_volt_range, self.set_noise_volt, 'Channel: Noise Voltage', "counter_slider", float)
        self.top_grid_layout.addWidget(self._noise_volt_win, 0, 0, 1, 1)
        for r in range(0, 1):
            self.top_grid_layout.setRowStretch(r, 1)
        for c in range(0, 1):
            self.top_grid_layout.setColumnStretch(c, 1)
        self.qtgui_time_sink_x_0_0_0 = qtgui.time_sink_c(
            1024, #size
            samp_rate, #samp_rate
            'Costellation after Channel Model', #name
            1 #number of inputs
        )
        self.qtgui_time_sink_x_0_0_0.set_update_time(0.10)
        self.qtgui_time_sink_x_0_0_0.set_y_axis(-1, 1)

        self.qtgui_time_sink_x_0_0_0.set_y_label('Amplitude', "")

        self.qtgui_time_sink_x_0_0_0.enable_tags(True)
        self.qtgui_time_sink_x_0_0_0.set_trigger_mode(qtgui.TRIG_MODE_FREE, qtgui.TRIG_SLOPE_POS, 0.0, 0, 0, "")
        self.qtgui_time_sink_x_0_0_0.enable_autoscale(True)
        self.qtgui_time_sink_x_0_0_0.enable_grid(False)
        self.qtgui_time_sink_x_0_0_0.enable_axis_labels(True)
        self.qtgui_time_sink_x_0_0_0.enable_control_panel(False)
        self.qtgui_time_sink_x_0_0_0.enable_stem_plot(False)


        labels = ['Signal 1', 'Signal 2', 'Signal 3', 'Signal 4', 'Signal 5',
            'Signal 6', 'Signal 7', 'Signal 8', 'Signal 9', 'Signal 10']
        widths = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]
        colors = ['blue', 'red', 'green', 'black', 'cyan',
            'magenta', 'yellow', 'dark red', 'dark green', 'dark blue']
        alphas = [1.0, 1.0, 1.0, 1.0, 1.0,
            1.0, 1.0, 1.0, 1.0, 1.0]
        styles = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]
        markers = [-1, -1, -1, -1, -1,
            -1, -1, -1, -1, -1]


        for i in range(2):
            if len(labels[i]) == 0:
                if (i % 2 == 0):
                    self.qtgui_time_sink_x_0_0_0.set_line_label(i, "Re{{Data {0}}}".format(i/2))
                else:
                    self.qtgui_time_sink_x_0_0_0.set_line_label(i, "Im{{Data {0}}}".format(i/2))
            else:
                self.qtgui_time_sink_x_0_0_0.set_line_label(i, labels[i])
            self.qtgui_time_sink_x_0_0_0.set_line_width(i, widths[i])
            self.qtgui_time_sink_x_0_0_0.set_line_color(i, colors[i])
            self.qtgui_time_sink_x_0_0_0.set_line_style(i, styles[i])
            self.qtgui_time_sink_x_0_0_0.set_line_marker(i, markers[i])
            self.qtgui_time_sink_x_0_0_0.set_line_alpha(i, alphas[i])

        self._qtgui_time_sink_x_0_0_0_win = sip.wrapinstance(self.qtgui_time_sink_x_0_0_0.pyqwidget(), Qt.QWidget)
        self.top_layout.addWidget(self._qtgui_time_sink_x_0_0_0_win)
        self.qtgui_time_sink_x_0_0 = qtgui.time_sink_c(
            1024, #size
            samp_rate, #samp_rate
            'Before Channel Model', #name
            1 #number of inputs
        )
        self.qtgui_time_sink_x_0_0.set_update_time(0.10)
        self.qtgui_time_sink_x_0_0.set_y_axis(-1, 1)

        self.qtgui_time_sink_x_0_0.set_y_label('Amplitude', "")

        self.qtgui_time_sink_x_0_0.enable_tags(True)
        self.qtgui_time_sink_x_0_0.set_trigger_mode(qtgui.TRIG_MODE_FREE, qtgui.TRIG_SLOPE_POS, 0.0, 0, 0, "")
        self.qtgui_time_sink_x_0_0.enable_autoscale(True)
        self.qtgui_time_sink_x_0_0.enable_grid(False)
        self.qtgui_time_sink_x_0_0.enable_axis_labels(True)
        self.qtgui_time_sink_x_0_0.enable_control_panel(False)
        self.qtgui_time_sink_x_0_0.enable_stem_plot(False)


        labels = ['Signal 1', 'Signal 2', 'Signal 3', 'Signal 4', 'Signal 5',
            'Signal 6', 'Signal 7', 'Signal 8', 'Signal 9', 'Signal 10']
        widths = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]
        colors = ['blue', 'red', 'green', 'black', 'cyan',
            'magenta', 'yellow', 'dark red', 'dark green', 'dark blue']
        alphas = [1.0, 1.0, 1.0, 1.0, 1.0,
            1.0, 1.0, 1.0, 1.0, 1.0]
        styles = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]
        markers = [-1, -1, -1, -1, -1,
            -1, -1, -1, -1, -1]


        for i in range(2):
            if len(labels[i]) == 0:
                if (i % 2 == 0):
                    self.qtgui_time_sink_x_0_0.set_line_label(i, "Re{{Data {0}}}".format(i/2))
                else:
                    self.qtgui_time_sink_x_0_0.set_line_label(i, "Im{{Data {0}}}".format(i/2))
            else:
                self.qtgui_time_sink_x_0_0.set_line_label(i, labels[i])
            self.qtgui_time_sink_x_0_0.set_line_width(i, widths[i])
            self.qtgui_time_sink_x_0_0.set_line_color(i, colors[i])
            self.qtgui_time_sink_x_0_0.set_line_style(i, styles[i])
            self.qtgui_time_sink_x_0_0.set_line_marker(i, markers[i])
            self.qtgui_time_sink_x_0_0.set_line_alpha(i, alphas[i])

        self._qtgui_time_sink_x_0_0_win = sip.wrapinstance(self.qtgui_time_sink_x_0_0.pyqwidget(), Qt.QWidget)
        self.top_layout.addWidget(self._qtgui_time_sink_x_0_0_win)
        self.qtgui_const_sink_x_0 = qtgui.const_sink_c(
            1024, #size
            '', #name
            1 #number of inputs
        )
        self.qtgui_const_sink_x_0.set_update_time(0.10)
        self.qtgui_const_sink_x_0.set_y_axis(-2, 2)
        self.qtgui_const_sink_x_0.set_x_axis(-2, 2)
        self.qtgui_const_sink_x_0.set_trigger_mode(qtgui.TRIG_MODE_FREE, qtgui.TRIG_SLOPE_POS, 0.0, 0, "")
        self.qtgui_const_sink_x_0.enable_autoscale(False)
        self.qtgui_const_sink_x_0.enable_grid(False)
        self.qtgui_const_sink_x_0.enable_axis_labels(True)


        labels = ['', '', '', '', '',
            '', '', '', '', '']
        widths = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]
        colors = ["blue", "red", "red", "red", "red",
            "red", "red", "red", "red", "red"]
        styles = [0, 0, 0, 0, 0,
            0, 0, 0, 0, 0]
        markers = [0, 0, 0, 0, 0,
            0, 0, 0, 0, 0]
        alphas = [1.0, 1.0, 1.0, 1.0, 1.0,
            1.0, 1.0, 1.0, 1.0, 1.0]

        for i in range(1):
            if len(labels[i]) == 0:
                self.qtgui_const_sink_x_0.set_line_label(i, "Data {0}".format(i))
            else:
                self.qtgui_const_sink_x_0.set_line_label(i, labels[i])
            self.qtgui_const_sink_x_0.set_line_width(i, widths[i])
            self.qtgui_const_sink_x_0.set_line_color(i, colors[i])
            self.qtgui_const_sink_x_0.set_line_style(i, styles[i])
            self.qtgui_const_sink_x_0.set_line_marker(i, markers[i])
            self.qtgui_const_sink_x_0.set_line_alpha(i, alphas[i])

        self._qtgui_const_sink_x_0_win = sip.wrapinstance(self.qtgui_const_sink_x_0.pyqwidget(), Qt.QWidget)
        self.top_grid_layout.addWidget(self._qtgui_const_sink_x_0_win, 1, 0, 1, 1)
        for r in range(1, 2):
            self.top_grid_layout.setRowStretch(r, 1)
        for c in range(0, 1):
            self.top_grid_layout.setColumnStretch(c, 1)
        self.digital_pfb_clock_sync_xxx_0 = digital.pfb_clock_sync_ccf(sps, timing_loop_bw, rrc_taps, nfilts, nfilts/2, 1.5, 1)
        
        self.digital_constellation_modulator_0 = digital.generic_mod(
            constellation=const,
            differential=True,
            samples_per_symbol=sps,
            pre_diff_code=True,
            excess_bw=Alpha,
            verbose=False,
            log=False)
        self.channels_channel_model_0 = channels.channel_model(
            noise_voltage=noise_volt,
            frequency_offset=0,
            epsilon=1,
            taps=[1+0j],
            noise_seed=0,
            block_tags=False)
        self.blocks_throttle_0 = blocks.throttle(gr.sizeof_gr_complex*1, samp_rate,True)
        
        
        num_symbols = 10000*8
        K=self.const.bits_per_symbol()
        #K=8
        print("K: ", K)
        bits = list(np.random.randint(0, 2, num_symbols * K).astype(np.uint8))
        self.src      = blocks.vector_source_b(bits, False)
        self.analog_random_source_x_0     = blocks.pack_k_bits_bb(K)   # pack K bits into a byte


        #self.analog_random_source_x_0 = blocks.vector_source_b(list(map(int, numpy.random.randint(0, 256, 10000))), True)


        ##################################################
        # Connections
        ##################################################
        #self.connect((self.last, 0), (self.analog_random_source_x_0, 0))
        self.connect((self.src, 0), (self.analog_random_source_x_0, 0))
        self.connect((self.analog_random_source_x_0, 0), (self.digital_constellation_modulator_0, 0))
        self.connect((self.blocks_throttle_0, 0), (self.channels_channel_model_0, 0))
        self.connect((self.channels_channel_model_0, 0), (self.digital_pfb_clock_sync_xxx_0, 0))
        self.connect((self.channels_channel_model_0, 0), (self.qtgui_time_sink_x_0_0_0, 0))
        self.connect((self.digital_constellation_modulator_0, 0), (self.blocks_throttle_0, 0))
        self.connect((self.digital_constellation_modulator_0, 0), (self.qtgui_time_sink_x_0_0, 0))
        self.connect((self.digital_pfb_clock_sync_xxx_0, 0), (self.qtgui_const_sink_x_0, 0))


    def closeEvent(self, event):
        self.settings = Qt.QSettings("GNU Radio", "DIGMod_C")
        self.settings.setValue("geometry", self.saveGeometry())
        event.accept()

    def get_sym_map(self):
        return self.sym_map

    def set_sym_map(self, sym_map):
        self.sym_map = sym_map

    def get_sps(self):
        return self.sps

    def set_sps(self, sps):
        self.sps = sps
        self.set_rrc_taps(firdes.root_raised_cosine(self.nfilts, self.nfilts, 1.0/float(self.sps), self.Alpha, 11*self.sps*self.nfilts))

    def get_nfilts(self):
        return self.nfilts

    def set_nfilts(self, nfilts):
        self.nfilts = nfilts
        self.set_rrc_taps(firdes.root_raised_cosine(self.nfilts, self.nfilts, 1.0/float(self.sps), self.Alpha, 11*self.sps*self.nfilts))

    def get_const_points(self):
        return self.const_points

    def set_const_points(self, const_points):
        self.const_points = const_points

    def get_Alpha(self):
        return self.Alpha

    def set_Alpha(self, Alpha):
        self.Alpha = Alpha
        self.set_rrc_taps(firdes.root_raised_cosine(self.nfilts, self.nfilts, 1.0/float(self.sps), self.Alpha, 11*self.sps*self.nfilts))

    def get_timing_loop_bw(self):
        return self.timing_loop_bw

    def set_timing_loop_bw(self, timing_loop_bw):
        self.timing_loop_bw = timing_loop_bw
        self.digital_pfb_clock_sync_xxx_0.set_loop_bandwidth(self.timing_loop_bw)

    def get_samp_rate(self):
        return self.samp_rate

    def set_samp_rate(self, samp_rate):
        self.samp_rate = samp_rate
        self.blocks_throttle_0.set_sample_rate(self.samp_rate)
        self.qtgui_time_sink_x_0_0.set_samp_rate(self.samp_rate)
        self.qtgui_time_sink_x_0_0_0.set_samp_rate(self.samp_rate)

    def get_rrc_taps(self):
        return self.rrc_taps

    def set_rrc_taps(self, rrc_taps):
        self.rrc_taps = rrc_taps
        self.digital_pfb_clock_sync_xxx_0.update_taps(self.rrc_taps)

    def get_noise_volt(self):
        return self.noise_volt

    def set_noise_volt(self, noise_volt):
        self.noise_volt = noise_volt
        self.channels_channel_model_0.set_noise_voltage(self.noise_volt)

    def get_const(self):
        return self.const

    def set_const(self, const):
        self.const = const



# def main(top_block_cls=DIGMod_C, options=None, timeout_ms=5000):
    
#     if StrictVersion("4.5.0") <= StrictVersion(Qt.qVersion()) < StrictVersion("5.0.0"):
#         style = gr.prefs().get_string('qtgui', 'style', 'raster')
#         Qt.QApplication.setGraphicsSystem(style)
#     qapp = Qt.QApplication(sys.argv)

#     tb = top_block_cls()

#     tb.start()

#     tb.show()

#     def sig_handler(sig=None, frame=None):
#         Qt.QApplication.quit()

#     signal.signal(signal.SIGINT, sig_handler)
#     signal.signal(signal.SIGTERM, sig_handler)

#     # keep-alive timer
#     alive_timer = Qt.QTimer()
#     alive_timer.start(500)
#     alive_timer.timeout.connect(lambda: None)

#     # ← stop flowgraph after timeout but KEEP window open
#     def stop_flowgraph():
#         tb.stop()
#         tb.wait()
#         print(f"Flowgraph stopped after {timeout_ms}ms — close window to exit.")

#     quit_timer = Qt.QTimer()
#     quit_timer.setSingleShot(True)
#     quit_timer.timeout.connect(stop_flowgraph)  # ← stop only, don't quit Qt
#     quit_timer.start(timeout_ms)

#     def quitting():
#         tb.stop()
#         tb.wait()

#     qapp.aboutToQuit.connect(quitting)
#     qapp.exec_()   # ← Qt loop keeps running until user closes window

# if __name__ == '__main__':
#     main(timeout_ms=5000)  # stop after 5s, window stays open#if __name__ == '__main__':

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from gnuradio import blocks as gr_blocks

def main(top_block_cls=DIGMod_C, options=None, timeout_ms=5000):

    if StrictVersion("4.5.0") <= StrictVersion(Qt.qVersion()) < StrictVersion("5.0.0"):
        style = gr.prefs().get_string('qtgui', 'style', 'raster')
        Qt.QApplication.setGraphicsSystem(style)
    qapp = Qt.QApplication(sys.argv)

    tb = top_block_cls()

    # add vector sinks to capture raw IQ data
    snk_before = gr_blocks.vector_sink_c()
    snk_after  = gr_blocks.vector_sink_c()

    # tap before channel model (after modulator)
    tb.connect((tb.digital_constellation_modulator_0, 0), (snk_before,0))
    # tap after channel model
    tb.connect((tb.channels_channel_model_0, 0), (snk_after,0))

    tb.start()
    tb.show()

    def sig_handler(sig=None, frame=None):
        Qt.QApplication.quit()

    signal.signal(signal.SIGINT, sig_handler)
    signal.signal(signal.SIGTERM, sig_handler)

    alive_timer = Qt.QTimer()
    alive_timer.start(500)
    alive_timer.timeout.connect(lambda: None)

    def stop_flowgraph():                                                      # ← indent starts here
        tb.stop()
        tb.wait()
        print(f"Flowgraph stopped after {timeout_ms}ms — saving frames...")

        # get captured samples
        s_before = np.array(snk_before.data(), dtype=np.complex64)
        s_after  = np.array(snk_after.data(),  dtype=np.complex64)
        # ── SPS check ────────────────────────────────────────────
        num_packed_bytes = 10000 * 8 // 8           # unpacked_to_packed_bb: 8 bits → 1 byte → 1 modulator input
        actual_sps       = len(s_before) / num_packed_bytes
        print(f"  s_before samples : {len(s_before)}")
        print(f"  s_after  samples : {len(s_after)}")
        print(f"  Packed bytes in  : {num_packed_bytes}")
        print(f"  Actual SPS       : {actual_sps:.2f}")
        # ─────────────────────────────────────────────────────────
        print(f"  s_before samples : {len(s_before)}")
        print(f"  s_after  samples : {len(s_after)}")

        m = 500
        N = min(1024, len(s_before), len(s_after))

        if N <= m:
            print(f"  Not enough samples (N={N}, m={m}) — increase timeout_ms")
            return

        # slice first, then compute t from sliced length
        sb = s_before[m:N]
        sa = s_after[m:N]
        t  = np.arange(len(sb)) / tb.samp_rate * 1e3

        print(f"  Plotting {len(sb)} samples ({t[-1]:.2f} ms)")

        fig, axes = plt.subplots(2, 2, figsize=(14, 8))
        fig.suptitle("DIGMod_C — captured frames", fontsize=13)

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
        save_path = os.path.join(os.path.dirname(__file__), "DIGMod_frames.png")
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"Saved: {save_path}")

        np_path = os.path.join(os.path.dirname(__file__), "DIGMod_frames.npz")
        np.savez(np_path, before=s_before, after=s_after, samp_rate=tb.samp_rate)
        print(f"Saved: {np_path}")
        print(f"Close window to exit.")                                        # ← indent ends here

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