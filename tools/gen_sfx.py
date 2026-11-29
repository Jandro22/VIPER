"""gen_sfx.py - synthesise the showcase viewer's sound effects into assets/sfx/ (16-bit mono .wav).

Everything is built from shaped noise, decaying envelopes, sine tones and sub-bass drops with soft saturation (nothing hard
clips).  Loops are synthesised periodically - noise is filtered in the frequency domain and every tone and swell completes
whole cycles - so they repeat without a seam, and are stored at 22.05 kHz to keep the executable small; transients are
44.1 kHz.  tools/embed_assets.py packs these files into the viewer; drop a real recording with the same name into
assets/sfx/ next to the executable to replace a built-in one.
usage: python tools/gen_sfx.py [out_dir]"""
import os
import sys

import numpy as np
from scipy import signal
from scipy.io import wavfile

SR = 44100
LOOP_SR = 22050
rng = np.random.default_rng(1234)
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "sfx")


def t(sec):
    return np.arange(int(round(sec * SR))) / SR


def white(sec):
    return rng.standard_normal(int(round(sec * SR)))


def shaped(x, lo=0.0, hi=SR / 2, slope=4, tilt=0.0):
    """periodic (frequency-domain) filter: smooth band edges, optional spectral tilt in powers of 1/f; unit peak"""
    spectrum = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    gain = 1.0 / np.sqrt(1.0 + (f / max(hi, 1.0)) ** (2 * slope))
    if lo > 0:
        gain *= 1.0 / np.sqrt(1.0 + (lo / np.maximum(f, 1e-3)) ** (2 * slope))
    if tilt:
        gain *= (np.maximum(f, 20.0) / 100.0) ** (-tilt)
    y = np.fft.irfft(spectrum * gain, len(x))
    return y / (np.max(np.abs(y)) + 1e-9)


def brown(sec, lo, hi):
    return shaped(white(sec), lo, hi, tilt=1.0)


def pink(sec, lo, hi):
    return shaped(white(sec), lo, hi, tilt=0.5)


def env(sec, tau, attack=0.002):
    tt = t(sec)
    return (1 - np.exp(-tt / max(attack, 1e-5))) * np.exp(-tt / tau)


def soft(x, drive=1.4):
    x = x / (np.max(np.abs(x)) + 1e-9)
    return np.tanh(drive * x) / np.tanh(drive)


def sine(freq, sec, phase=0.0):
    return np.sin(2 * np.pi * freq * t(sec) + phase)


def sweep(freqs):
    """sine following an instantaneous-frequency array"""
    return np.sin(2 * np.pi * np.cumsum(freqs) / SR)


def band_sweep(x, centre, width=0.55, block=2048):
    """noise through a band whose centre frequency moves: overlap-added, Hann-windowed blocks"""
    hop = block // 4
    out = np.zeros(len(x) + block)
    window = np.hanning(block)
    f = np.fft.rfftfreq(block, 1 / SR)
    padded = np.concatenate([x, np.zeros(block)])
    for start in range(0, len(x), hop):
        fc = centre[min(start + block // 2, len(centre) - 1)]
        gain = np.exp(-0.5 * (np.log2(np.maximum(f, 20.0) / fc) / width) ** 2)
        out[start:start + block] += np.fft.irfft(np.fft.rfft(padded[start:start + block] * window) * gain, block) * window
    y = out[:len(x)]
    return y / (np.max(np.abs(y)) + 1e-9)


def place(dst, at, src, gain=1.0):
    i = int(at * SR)
    n = min(len(src), len(dst) - i)
    if n > 0:
        dst[i:i + n] += gain * src[:n]


def save(name, x, peak=0.9, loop=False):
    os.makedirs(OUT, exist_ok=True)
    rate = SR
    if loop:
        rate = LOOP_SR
        x = signal.resample(x, int(round(len(x) * LOOP_SR / SR)))      # FFT resampling keeps the loop periodic
    else:
        tail = min(len(x), int(0.012 * SR))
        x = np.array(x, dtype=float)
        x[-tail:] *= np.linspace(1, 0, tail)
    x = x / (np.max(np.abs(x)) + 1e-9) * peak
    wavfile.write(os.path.join(OUT, name), rate, np.round(x * 32767).astype(np.int16))
    print(f"  {name:20s} {len(x) / rate:5.2f} s  {rate} Hz  {len(x) * 2 / 1024:6.0f} KB")


def engine():
    # turbine: a deep hum on a few partials, warm low air, a faint compressor tone; nothing above a few kHz
    d = 4.0
    tt = t(d)

    def cyc(f):
        return round(f * d) / d

    hum = (sine(cyc(55), d) + 0.62 * sine(cyc(82.5), d, 1.1) + 0.36 * sine(cyc(110.4), d, 2.0) + 0.17 * sine(cyc(165.3), d, 0.4)
           + 0.09 * sine(cyc(221), d, 2.7)) * (1 + 0.07 * sine(0.5, d) + 0.04 * sine(1.75, d, 1.3))
    air = brown(d, 35, 420) * 1.5 + pink(d, 250, 1400) * 0.28
    whine = (sine(cyc(884), d) + 0.5 * sine(cyc(1327), d, 0.8)) * (0.016 + 0.005 * np.sin(2 * np.pi * 0.75 * tt))
    save("engine_loop.wav", shaped(soft(hum * 0.55 + air + whine, 1.1), 28, 3200), 0.78, loop=True)
    # afterburner: low-frequency combustion roar with a slow flutter
    flutter = 1 + 0.22 * shaped(white(d), 3, 11) + 0.12 * sine(7.0, d)
    rumble = brown(d, 22, 150) * 1.4 * flutter + brown(d, 60, 420) * 0.55 + 0.25 * sine(cyc(47), d) * flutter
    save("ab_loop.wav", shaped(soft(rumble, 1.3), 20, 900), 0.85, loop=True)


def cannon():
    # M61 at 6,000 rounds a minute: 100 pressure bursts per second, each a saw-shaped thump with a tight crack, ringing
    # the airframe between 140 and 320 Hz.  One second holds exactly 100 shots, so the loop is seamless.
    d = 1.0
    out = np.zeros(int(d * SR))
    crack = np.zeros_like(out)
    n = int(0.0095 * SR)
    u = np.arange(n) / SR
    for k in range(100):
        amp = 1.0 + 0.13 * rng.standard_normal()
        saw = np.minimum(u / 0.0004, 1.0) * np.clip(1.0 - u / 0.0085, 0, 1) ** 1.6
        burst = saw * (np.sin(2 * np.pi * 190 * u) * 0.7 + 0.9 * shaped(rng.standard_normal(n), 180, 1600, 2))
        snap = shaped(rng.standard_normal(n), 1700, 5200, 2) * np.exp(-u / 0.0011) * np.minimum(u / 0.00015, 1.0)
        idx = (k * (SR // 100) + np.arange(n)) % len(out)
        out[idx] += amp * burst
        crack[idx] += amp * snap
    body = shaped(out, 140, 320, 4)
    mix = soft(out / np.max(np.abs(out)) * 0.75 + body * 0.85 + crack / np.max(np.abs(crack)) * 0.5, 2.0)
    save("cannon.wav", shaped(mix, 55, 6500, 3), 0.92)


def thunder(d, decay, echo=1.0):
    roll = brown(d, 22, 230) * (1.0 + 0.8 * np.clip(shaped(white(d), 0.6, 5.0, 2), -1, 1))
    out = roll * env(d, decay, 0.05)
    for at, gain in ((0.34, 0.55), (0.82, 0.38), (1.5, 0.22)):                 # echoes off the canyon walls
        place(out, at, brown(0.7, 25, 190) * env(0.7, 0.22, 0.04), gain * echo)
    return out


def explosion():
    d = 3.2
    tt = t(d)
    crack = shaped(white(d), 500, 9000, 2) * env(d, 0.014, 0.0003)
    metal = sum(a * sine(f, d, rng.uniform(0, 6.28)) * env(d, tau, 0.0004)
                for f, a, tau in ((523, .9, .10), (1187, .7, .075), (1873, .5, .06), (2711, .35, .045), (3527, .25, .03)))
    drop = sweep(45 + 40 * np.exp(-tt / 0.32)) * env(d, 0.7, 0.003)
    body = shaped(white(d), 180, 1300, 2) * env(d, 0.17, 0.001) + 0.6 * shaped(white(d), 90, 650, 2) * env(d, 0.5, 0.01)
    mix = 2.4 * crack + 0.7 * metal + 0.85 * drop + 0.62 * thunder(d, 1.0) + 1.35 * body
    save("explosion.wav", shaped(soft(mix, 1.9), 28, 10000, 2), 0.95)


def player_hit():
    # inside the cockpit: a metallic slam, structure crunching and the pressure drop under it, immediate from sample 0
    d = 1.8
    tt = t(d)
    clang = sum(a * sine(f, d, rng.uniform(0, 6.28)) * env(d, tau, 0.0002)
                for f, a, tau in ((311, 1.0, .22), (742, .8, .17), (1263, .6, .12), (2057, .45, .09), (2890, .25, .05)))
    grains = np.clip(shaped(white(d), 40, 160, 2) * 2.5, 0, 1)
    crunch = shaped(white(d), 150, 2600, 2) * grains * env(d, 0.17, 0.0006)
    crack = shaped(white(d), 1200, 8000, 2) * env(d, 0.01, 0.0001)
    drop = sweep(45 + 42 * np.exp(-tt / 0.2)) * env(d, 0.42, 0.0015)
    mix = 0.95 * clang + 2.4 * crunch + 2.2 * crack + 0.85 * drop + 0.3 * thunder(d, 0.55, 0.6)
    save("player_hit.wav", shaped(soft(mix, 2.3), 32, 9000, 2), 0.97)


def missile_launch():
    d = 2.2
    tt = t(d)
    pop = sine(118, d) * env(d, 0.025, 0.0005) * 1.1 + shaped(white(d), 900, 4200, 2) * env(d, 0.006, 0.0001) * 0.9
    centre = 650 + 2700 * np.exp(-tt / 0.55)
    hiss = band_sweep(white(d), centre, 0.6) * env(d, 0.72, 0.055)
    roar = brown(d, 70, 380) * env(d, 0.55, 0.04)
    save("missile_launch.wav", shaped(soft(pop + 1.05 * hiss + 0.55 * roar, 1.5), 45, 7000, 2), 0.88)


def flare():
    d = 0.9
    tt = t(d)
    pop = sine(205, d) * env(d, 0.018, 0.0004) + shaped(white(d), 700, 3600, 2) * env(d, 0.008, 0.0002)
    centre = np.interp(tt, [0, 0.14, 0.9], [900, 3600, 1400])
    fwoosh = band_sweep(white(d), centre, 0.7) * (1 - np.exp(-np.maximum(tt - 0.025, 0) / 0.05)) * np.exp(-tt / 0.24)
    save("flare.wav", shaped(soft(pop + 1.15 * fwoosh, 1.5), 90, 7500, 2), 0.8)
    d = 1.4
    tt = t(d)
    centre = np.interp(tt, [0, 0.6, 1.4], [650, 2400, 520])
    save("whoosh.wav", band_sweep(white(d), centre, 0.8) * np.exp(-((tt - 0.6) / 0.22) ** 2), 0.8)


def avionics():
    # Sidewinder seeker growl: a coarse low tone chopped by the scanning reticle
    d = 1.0
    am = 0.6 + 0.4 * np.clip(shaped(white(d), 14, 36, 2) * 1.6, -1, 1)
    growl = (sine(340, d) + 0.34 * sine(680, d) + 0.16 * sine(1020, d) + 0.25 * sine(57, d)) * am * (1 + 0.18 * sine(23, d))
    save("ir_growl.wav", soft(growl, 1.2), 0.46, loop=True)
    # lock: a steady tone (the viewer raises its pitch once the seeker is on)
    d = 0.5
    tt = t(d)
    lock = np.sin(2 * np.pi * 820 * tt + 0.45 * np.sin(2 * np.pi * 8 * tt)) + 0.16 * np.sin(2 * np.pi * 1640 * tt)
    save("ir_lock.wav", soft(lock, 1.1), 0.4, loop=True)
    # RWR new contact: three soft-edged beeps
    d = 0.24
    beep = np.zeros(int(d * SR))
    u = t(0.05)
    for k in range(3):
        place(beep, 0.015 + 0.072 * k, np.sin(2 * np.pi * 1450 * u) * np.clip(np.sin(np.pi * u / 0.05), 0, 1) ** 0.45)
    save("rwr_search.wav", soft(beep, 1.1), 0.45)
    # RWR launch: two tones alternating eight times a second
    d = 0.5
    tt = t(d)
    sel = 0.5 + 0.5 * np.tanh(5 * np.sin(2 * np.pi * 8 * tt))
    warble = sel * np.sin(2 * np.pi * 1000 * tt) + (1 - sel) * np.sin(2 * np.pi * 1500 * tt)
    save("rwr_launch.wav", soft(warble, 1.15), 0.45, loop=True)
    # squelch: key click, a short burst of band-limited static, tail click
    d = 0.14
    tt = t(d)
    static = shaped(white(d), 700, 3600, 3) * np.where(tt < 0.095, 1.0, np.exp(-np.maximum(tt - 0.095, 0) / 0.008)) * (1 - np.exp(-tt / 0.002))
    key = shaped(white(d), 1700, 6000, 2) * env(d, 0.004, 0.0002) * 1.6
    tail = np.zeros_like(tt)
    place(tail, 0.1, shaped(white(0.04), 1200, 4800, 2) * env(0.04, 0.005, 0.0002), 1.1)
    save("radio_click.wav", soft(static * 0.5 + key + tail, 1.2), 0.4)


def interface():
    d = 0.055
    hover = (sine(1480, d) + 0.35 * sine(2960, d)) * env(d, 0.014, 0.0004)
    save("ui_hover.wav", hover, 0.28)
    d = 0.085
    click = (sine(780, d) + 0.55 * sine(1170, d)) * env(d, 0.022, 0.0003) + shaped(white(d), 1800, 7000, 2) * env(d, 0.006, 0.0002) * 0.18
    save("ui_click.wav", click, 0.38)
    d = .13
    tt = t(d)
    first = np.sin(2 * np.pi * 880 * tt) * env(d, .026)
    delay = int(.046 * SR)
    second = np.zeros_like(tt)
    second[delay:] = (np.sin(2 * np.pi * 1320 * tt) * env(d, .033))[:-delay]
    save("ui_confirm.wav", first + .72 * second, .36)
    hum = (sine(96, 2) + .32 * sine(144, 2)) * (.84 + .16 * sine(2, 2, np.pi / 2))
    save("replay_hum.wav", hum, .19, loop=True)


def atmosphere():
    # wind rush inside cloud
    d = 4.0
    gust = 1 + 0.26 * sine(0.5, d) + 0.17 * sine(1.75, d, 1.7)
    rush = pink(d, 180, 1900) * gust + 0.55 * brown(d, 55, 280) + 0.07 * shaped(white(d), 2400, 5000, 3) * gust
    save("wind_rush.wav", shaped(rush, 45, 4200, 3), 0.75, loop=True)
    # pad: a low D-minor stack of detuned sines with slow swells
    length = 12.0
    tt = t(length)

    def cyc(f):
        return round(f * length) / length

    pad = np.zeros_like(tt)
    voices = [(36.71, 1.00, 1, 0.0), (73.42, 0.75, 2, 1.3), (110.0, 0.46, 3, 2.1), (146.83, 0.30, 1, 4.0),
              (174.61, 0.20, 2, 0.7), (220.0, 0.11, 3, 5.2)]
    for f, amp, swell, phase in voices:
        for detune in (-0.19, 0.0, 0.23):
            fq = cyc(f + detune)
            tone = np.sin(2 * np.pi * fq * tt + phase) + 0.12 * np.sin(2 * np.pi * cyc(2 * (f + detune)) * tt + 2 * phase)
            pad += amp * tone * (0.68 + 0.32 * np.sin(2 * np.pi * swell * tt / length + phase + 9 * detune)) / 3
    pad = pad / np.max(np.abs(pad)) + 0.035 * shaped(white(length), 280, 900, 2) * (0.6 + 0.4 * np.sin(2 * np.pi * 2 * tt / length))
    save("music_pad.wav", pad, 0.55, loop=True)
    # pulse: a soft two-beat heartbeat at 80 bpm with a faint muted tick
    length = 6.0
    pulse = np.zeros(int(length * SR))
    for beat in range(8):
        base = beat * 0.75
        for offset, gain, f0 in ((0.0, 1.0, 55.0), (0.19, 0.55, 49.0)):
            u = t(0.34)
            thump = sweep(f0 * (1 + 0.5 * np.exp(-u / 0.03))) * env(0.34, 0.085, 0.012)
            place(pulse, base + offset, thump, gain)
        place(pulse, base + 0.375, shaped(white(0.06), 900, 2400, 2) * env(0.06, 0.012, 0.002), 0.07)
    drone = sine(round(73.42 * length) / length, length)
    pulse += 0.10 * drone * (0.5 - 0.5 * np.cos(2 * np.pi * t(length) / 0.75))
    save("music_pulse.wav", pulse, 0.7, loop=True)


def main():
    print("writing", os.path.abspath(OUT))
    engine()
    cannon()
    explosion()
    player_hit()
    missile_launch()
    flare()
    avionics()
    interface()
    atmosphere()
    total = sum(os.path.getsize(os.path.join(OUT, n)) for n in os.listdir(OUT) if n.endswith(".wav"))
    print(f"total {total / 1048576:.2f} MB")


if __name__ == "__main__":
    main()
