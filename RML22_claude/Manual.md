
I want to generate three type dataset ()



## Clock effects
clockeffects_dict = {}
clockeffects_dict['XOFreq'] = 10e6
clockeffects_dict['XO_standardDeviation'] = 1e-4
clockeffects_dict['XO_maxdeviation'] = 5
clockeffects_dict['LOScalingFactor'] = f_c/clockeffects_dict['XOFreq']
clockeffects_dict['TimetickScalingFactor'] = clockrate/clockeffects_dict['XOFreq']
clockeffects_dict['CFO_standardDeviation'] = clockeffects_dict['XO_standardDeviation']*clockeffects_dict['LOScalingFactor']
clockeffects_dict['SRO_standardDeviation'] = clockeffects_dict['XO_standardDeviation']*clockeffects_dict['TimetickScalingFactor']
clockeffects_dict['CFO_maxdeviation'] = clockeffects_dict['XO_maxdeviation']*clockeffects_dict['LOScalingFactor']
clockeffects_dict['SRO_maxdeviation'] = clockeffects_dict['XO_maxdeviation']*clockeffects_dict['TimetickScalingFactor']


## XO value generation. This value will be passed onto SRO and CFO blocks where this will be scaled.
ferr_bias_XO = np.random.uniform(-clockeffects_dict['XO_maxdeviation'] + clockeffects_dict['XO_standardDeviation'],\
                                    clockeffects_dict['XO_maxdeviation'] - clockeffects_dict['XO_standardDeviation'])
# digitalsample_len is the length of input source. This is modulated and upsampled. Therefore the XO value length that is applied to the modulated upsampled symbols should be of appropriate length of the upsampled modulated samples.
XO_val_len = digitalsample_len*samples_per_symbol+10
XO_val = np.zeros((XO_val_len,))
XO_val[0] = clockeffects_dict['XO_standardDeviation'] * np.random.randn(1, ) + ferr_bias_XO
# Check to ensure that CFO is contained within maximum deviation.
while (XO_val[0] > clockeffects_dict['XO_maxdeviation']) or (XO_val[0] < -clockeffects_dict['XO_maxdeviation']):
    XO_val[0] = clockeffects_dict['XO_standardDeviation'] * np.random.randn(1, ) + ferr_bias_XO

for i in range(1, XO_val_len):
    XO_val[i] = clockeffects_dict['XO_standardDeviation'] * np.random.randn(1, ) + XO_val[i - 1]
    # Check to ensure that CFO is contained within maximum deviation.
    while (XO_val[i] > clockeffects_dict['XO_maxdeviation']) or (XO_val[i] < -clockeffects_dict['XO_maxdeviation']):
        XO_val[i] = clockeffects_dict['XO_standardDeviation'] * np.random.randn(1, ) + XO_val[i - 1]


## Clock Effect Mathematical Model

### 1. Parameters and Scaling

Let the reference crystal oscillator (XO) parameters be
\[
f_{\mathrm{XO}} = 10\,\text{MHz}, \quad
\sigma_{\mathrm{XO}} = 10^{-4}, \quad
M_{\mathrm{XO}} = 5 .
\]

Define the scaling factors
\[
\alpha_{\mathrm{LO}} = \frac{f_c}{f_{\mathrm{XO}}}, \qquad
\alpha_{\mathrm{T}} = \frac{\text{clockrate}}{f_{\mathrm{XO}}}.
\]

The corresponding carrier- and sampling-related deviations are
\[
\sigma_{\mathrm{CFO}} = \sigma_{\mathrm{XO}}\,\alpha_{\mathrm{LO}}, \qquad
\sigma_{\mathrm{SRO}} = \sigma_{\mathrm{XO}}\,\alpha_{\mathrm{T}},
\]
\[
M_{\mathrm{CFO}} = M_{\mathrm{XO}}\,\alpha_{\mathrm{LO}}, \qquad
M_{\mathrm{SRO}} = M_{\mathrm{XO}}\,\alpha_{\mathrm{T}}.
\]

---

### 2. XO Bias

The oscillator bias is drawn from a uniform distribution
\[
b \sim \mathcal{U}\!\left(
-M_{\mathrm{XO}} + \sigma_{\mathrm{XO}},
\; M_{\mathrm{XO}} - \sigma_{\mathrm{XO}}
\right).
\]

---

### 3. Sequence Length

The XO sequence length is chosen as
\[
N = \text{digitalsample\_len} \cdot \text{samples\_per\_symbol} + 10 .
\]

---

### 4. XO Value Generation (Bounded Random Walk)

Let \(X_i\) denote the XO value at discrete time index \(i\).
Let \(w_i \sim \mathcal{N}(0,1)\) be i.i.d. Gaussian variables.

#### Initial value
\[
X_0 = b + \sigma_{\mathrm{XO}}\, w_0,
\quad \text{subject to } |X_0| \le M_{\mathrm{XO}} .
\]

#### Recursion
For \(i = 1,2,\dots,N-1\),
\[
X_i = X_{i-1} + \sigma_{\mathrm{XO}}\, w_i,
\quad \text{subject to } |X_i| \le M_{\mathrm{XO}} .
\]

The constraint \(|X_i|\le M_{\mathrm{XO}}\) is enforced via rejection sampling
(i.e., redraw \(w_i\) until the constraint is satisfied).

---

### 5. CFO and SRO Generation

The carrier frequency offset (CFO) and sampling rate offset (SRO) sequences
are obtained by scaling the XO process:
\[
\text{CFO}[i] = \alpha_{\mathrm{LO}}\, X_i,
\qquad
\text{SRO}[i] = \alpha_{\mathrm{T}}\, X_i.
\]

These satisfy the bounds
\[
|\text{CFO}[i]| \le M_{\mathrm{CFO}}, \qquad
|\text{SRO}[i]| \le M_{\mathrm{SRO}}.
\]

---

### Interpretation

The oscillator frequency error is modeled as a bounded discrete-time random
walk with Gaussian increments and a uniformly distributed bias. The same
underlying XO process drives both CFO and SRO through appropriate scaling,
capturing correlated clock impairments in a blind receiver setting.


# We want to change this 

These are the class-level metadata from TorchSig's signal library. Here's a quick summary of what you're looking at:
all_signals — 59 supported modulation types, spanning:

ASK: ook, 4/8/16/32/64ask
FSK/GFSK/MSK/GMSK: 2/4/8/16 variants each
PSK: bpsk, qpsk, 8/16/32/64psk
QAM: 16/32/64/128/256/512/1024qam (some cross variants)
OFDM: 12 subcarrier sizes (64 → 2048)
Analog: fm, am-dsb, am-dsb-sc, am-lsb, am-usb
Chirp: lfm_data, lfm_radar, chirpss
Tone: single tone

family_dict — maps each signal to its family string, e.g. 'qpsk' → 'psk'
family_list — the 10 top-level families: am, ask, chirp, fm, fsk, ofdm, ook, psk, qam, tone

✅ Well-supported in GNU Radio (OOT or built-in)
Family Signals Notes
ASK | ook, 4/8/16/32/64ask | gr-digital has basic ASK; OOK is trivial
PSK | bpsk, qpsk, 8psk     |gr-digital natively supports these
QAM | 16/64/256qam         |gr-digital constellation blocks
FSK |2/4fsk                | gr-digital GFSK, or gr-frequencyadv
FM  |fm                    | gr-analog — analog.fm_mod_bc
AM  | am-dsb, am-dsb-sc, am-lsb, am-usb| gr-analog — SSB/DSB blocks
OFDM |ofdm-64/128/256/512/2048 | gr-digital OFDM transmitter/receiver
Tone | toneTrivial with analog.sig_source
Chirp/LFM | lfm_data, lfm_radar | gr-radar or custom Python block

| TorchSig Signal Family    | Without gr-mapper        | With gr-mapper           | Notes                             |
| ------------------------- | ------------------------ | ------------------------ | --------------------------------- |
| BPSK                      | ✅ gr-digital             | ✅                        | Native GNU Radio support          |
| QPSK                      | ✅ gr-digital             | ✅                        | Native GNU Radio support          |
| 8PSK                      | ✅ gr-digital             | ✅                        | Native GNU Radio support          |
| 16PSK                     | ⚠️ Custom constellation  | ✅ gr-mapper              | High-order PSK support            |
| 32PSK                     | ⚠️ Custom constellation  | ✅ gr-mapper              | High-order PSK support            |
| 64PSK                     | ⚠️ Custom constellation  | ✅ gr-mapper              | High-order PSK support            |
| 16QAM                     | ✅ gr-digital             | ✅                        | Native GNU Radio support          |
| 64QAM                     | ✅ gr-digital             | ✅                        | Native GNU Radio support          |
| 256QAM                    | ✅ gr-digital             | ✅                        | Available in modern GNU Radio     |
| 32QAM                     | ⚠️ Custom constellation  | ✅ gr-mapper              | Arbitrary constellation support   |
| 128QAM                    | ⚠️ Custom constellation  | ✅ gr-mapper              | Arbitrary constellation support   |
| 512QAM                    | ⚠️ Custom constellation  | ✅ gr-mapper              | Arbitrary constellation support   |
| 1024QAM                   | ⚠️ Custom constellation  | ✅ gr-mapper              | Arbitrary constellation support   |
| Cross-QAM variants        | ⚠️ Custom constellation  | ✅ gr-mapper              | Non-square constellations         |
| OOK                       | ⚠️ Simple custom mapping | ✅ gr-mapper              | Trivial but easier with gr-mapper |
| 2/4/8/16-ASK              | ⚠️ Custom constellation  | ✅ gr-mapper              | Multi-level amplitude mapping     |
| FSK                       | ✅ GNU Radio              | ✅ GNU Radio              | gr-mapper not used                |
| GFSK                      | ✅ digital.gfsk_mod       | ✅ digital.gfsk_mod       | gr-mapper not used                |
| MSK                       | ⚠️ Custom / CPFSK        | ⚠️ Custom / CPFSK        | gr-mapper not used                |
| GMSK                      | ✅ digital.gmsk_mod       | ✅ digital.gmsk_mod       | gr-mapper not used                |
| 4FSK                      | ⚠️ Custom modulator      | ⚠️ Custom modulator      | Not a constellation modulation    |
| 8FSK                      | ⚠️ Custom modulator      | ⚠️ Custom modulator      | Not a constellation modulation    |
| 16FSK                     | ⚠️ Custom modulator      | ⚠️ Custom modulator      | Not a constellation modulation    |
| OFDM (power-of-2 FFT)     | ✅ gr-digital OFDM        | ✅                        | Native GNU Radio support          |
| OFDM (non-power-of-2 FFT) | ⚠️ Custom FFT chain      | ⚠️ Custom FFT chain      | gr-mapper not relevant            |
| AM-DSB-SC                 | ✅ gr-analog              | ✅                        | Analog modulation                 |
| AM-DSB-WC                 | ✅ gr-analog              | ✅                        | Analog modulation                 |
| AM-SSB                    | ⚠️ Hilbert/filter chain  | ⚠️ Hilbert/filter chain  | gr-mapper not relevant            |
| FM                        | ✅ gr-analog              | ✅                        | Analog modulation                 |
| Tone                      | ✅ analog.sig_source      | ✅                        | Signal source                     |
| LFM (Linear FM)           | ⚠️ Custom / gr-radar     | ⚠️ Custom / gr-radar     | Not constellation-based           |
| ChirpSS                   | ⚠️ Custom implementation | ⚠️ Custom implementation | Not constellation-based           |



| TorchSig Signal Family | Without gr-mapper       | With gr-mapper | Notes                               |
| ---------------------- | ----------------------- | -------------- | ----------------------------------- |
| PAM4 (4-PAM)           | ⚠️ Custom constellation | ✅ gr-mapper    | Equivalent to 4-level ASK           |
| PAM8 (8-PAM)           | ⚠️ Custom constellation | ✅ gr-mapper    | Multi-level amplitude constellation |
| PAM16                  | ⚠️ Custom constellation | ✅ gr-mapper    | Multi-level amplitude constellation |
