"""gen_sfx.py - synthesise the showcase viewer's default sound effects into assets/sfx/ (44.1 kHz, 16-bit mono .wav).

Everything is built from shaped noise (white / pink / brown through band filters), decaying envelopes, smooth sine tones and
sub-bass transients - no square or sawtooth waves.  Drop real recordings with the same file names into assets/sfx/ to
replace any of them; the viewer loads whatever is there at start-up.
usage: python tools/gen_sfx.py [out_dir] [--tactical-only | --atmosphere-only]"""
import os
import sys

import numpy as np
from scipy import signal
from scipy.io import wavfile

SR = 44100
rng = np.random.default_rng(1234)
OUT = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "sfx")


def t(sec):
    return np.arange(int(sec * SR)) / SR


def white(sec):
    return rng.standard_normal(int(sec * SR))


def pink(sec):
    w = white(sec)
    b, a = [0.049922035, -0.095993537, 0.050612699, -0.004408786], [1, -2.494956002, 2.017265875, -0.522189400]
    return signal.lfilter(b, a, w)


def brown(sec):
    x = np.cumsum(white(sec)) * 0.02
    return signal.filtfilt(*signal.butter(1, 15 / (SR / 2), "high"), x)


def band(x, lo, hi, order=4):
    if lo <= 0:
        sos = signal.butter(order, hi / (SR / 2), "low", output="sos")
    elif hi >= SR / 2:
        sos = signal.butter(order, lo / (SR / 2), "high", output="sos")
    else:
        sos = signal.butter(order, [lo / (SR / 2), hi / (SR / 2)], "band", output="sos")
    return signal.sosfilt(sos, x)


def env_exp(sec, tau, attack=0.002):
    tt = t(sec)
    return (1 - np.exp(-tt / max(attack, 1e-4))) * np.exp(-tt / tau)


def norm(x, peak=0.9):
    return x / (np.max(np.abs(x)) + 1e-9) * peak


def loopable(x, fade=0.25):
    """crossfade the tail into the head so the file loops seamlessly"""
    n = int(fade * SR)
    head, tail = x[:n], x[-n:]
    w = np.linspace(0, 1, n)
    y = x[:-n].copy()
    y[:n] = head * w + tail * (1 - w)
    return y


def save(name, x):
    os.makedirs(OUT, exist_ok=True)
    wavfile.write(os.path.join(OUT, name), SR, (np.clip(x, -1, 1) * 32767).astype(np.int16))
    print(f"  {name:20s} {len(x) / SR:5.2f} s")


def main():
    print("writing", os.path.abspath(OUT))
    # turbine: brown-noise body, a resonant band near 110 Hz, a faint compressor whine band
    d = 5.0
    body = band(brown(d), 30, 500)
    res = band(white(d), 95, 130, 2) * 0.6
    whine = band(white(d), 2400, 3600, 2) * 0.05 * (1 + 0.2 * np.sin(2 * np.pi * 0.7 * t(d)))
    save("jet_hum.wav", norm(loopable(body + res + whine), 0.8))
    # afterburner / buffet rumble: deep brown noise, slow swelling
    rum = band(brown(d), 20, 140) * (1 + 0.35 * np.sin(2 * np.pi * 0.9 * t(d)) + 0.2 * band(white(d), 0, 6, 2) * 20)
    save("rumble.wav", norm(loopable(rum), 0.85))
    # M61 at 6,000 rounds/min: a 100 Hz train of short filtered noise bursts with a low thump each, slight jitter
    d = 2.0
    gun = np.zeros(int(d * SR))
    pulse = int(SR / 100)
    for k in range(int(d * 100)):
        i0 = k * pulse + int(rng.integers(-15, 15))
        if i0 < 0:
            continue
        n = min(int(0.008 * SR), len(gun) - i0)
        burst = band(white(0.008), 150, 3500)[:n] * env_exp(0.008, 0.0025)[:n]
        thump = np.sin(2 * np.pi * 70 * t(0.008))[:n] * env_exp(0.008, 0.004)[:n] * 0.8
        gun[i0:i0 + n] += burst + thump
    gun = band(gun, 40, 6000) + 0.15 * band(pink(d), 300, 2500)
    save("gun.wav", norm(loopable(gun, 0.05), 0.9))
    # missile launch: rail crack, then a rocket roar whose brightness falls away (whoosh)
    d = 3.0
    crack = band(white(d), 1500, 12000) * env_exp(d, 0.012, 0.0005) * 1.5
    roar = pink(d) * env_exp(d, 0.9, 0.03)
    sos_bright = signal.butter(2, [400 / (SR / 2), 5000 / (SR / 2)], "band", output="sos")
    roar = signal.sosfilt(sos_bright, roar) * np.linspace(1.0, 0.4, len(roar))
    thump = np.sin(2 * np.pi * 55 * t(d)) * env_exp(d, 0.08) * 0.6
    save("missile_launch.wav", norm(crack + roar + thump, 0.9))
    # explosion: sharp broadband crack, deep sub-bass boom, rolling brown-noise tail and debris crackle
    d = 4.0
    tt = t(d)
    crack = band(white(d), 800, 14000) * env_exp(d, 0.015, 0.0003) * 1.6
    f = 48 * np.exp(-tt / 1.2) + 26
    boom = np.sin(2 * np.pi * np.cumsum(f) / SR) * env_exp(d, 0.7, 0.004) * 1.4
    roll = band(brown(d), 20, 220) * env_exp(d, 1.3, 0.02) * 1.2
    crackle = band(white(d) * (rng.random(len(tt)) < 0.004), 1500, 8000) * env_exp(d, 0.9) * 2.0
    save("explosion.wav", norm(crack + boom + roll + crackle, 0.95))
    # flare: dull pop, then a bright hiss that dies away
    d = 1.0
    pop = band(white(d), 300, 2500) * env_exp(d, 0.02, 0.0005)
    hiss = band(white(d), 3000, 14000) * env_exp(d, 0.35, 0.01) * 0.5
    save("flare.wav", norm(pop + hiss, 0.8))
    # Sidewinder seeker: growl = a low tone whose amplitude is driven by band-limited noise; lock = a steady high tone
    d = 2.0
    tt = t(d)
    am = 0.55 + 0.45 * norm(band(white(d), 18, 45, 2), 1.0)
    growl = (np.sin(2 * np.pi * 380 * tt) + 0.35 * np.sin(2 * np.pi * 760 * tt)) * am
    save("ir_growl.wav", norm(loopable(growl, 0.1), 0.5))
    lock = np.sin(2 * np.pi * (1650 * tt + 4 * np.sin(2 * np.pi * 6 * tt) / (2 * np.pi * 6)))
    save("ir_lock.wav", norm(loopable(lock, 0.05), 0.45))
    # RWR: short rising search chirp; launch warning = smooth warble between two tones
    d = 0.22
    tt = t(d)
    f = np.where(tt < 0.08, 2200 + 9000 * tt, 2200 + 9000 * (tt - 0.12))
    chirp = np.sin(2 * np.pi * np.cumsum(f) / SR) * ((tt < 0.08) | ((tt > 0.12) & (tt < 0.2))) * np.hanning(len(tt)) ** 0.3
    save("rwr_search.wav", norm(chirp, 0.5))
    d = 2.0
    tt = t(d)
    sel = 0.5 + 0.5 * np.tanh(8 * np.sin(2 * np.pi * 8 * tt))
    warble = sel * np.sin(2 * np.pi * 1050 * tt) + (1 - sel) * np.sin(2 * np.pi * 1600 * tt)
    save("rwr_launch.wav", norm(loopable(warble, 0.05), 0.5))
    # missile fly-by whoosh for the Doppler pass
    d = 1.6
    tt = t(d)
    wh = band(pink(d), 300, 6000) * np.exp(-((tt - 0.6) / 0.25) ** 2)
    save("whoosh.wav", norm(wh, 0.8))
    # restrained tactical UI ticks: a short glassy hover transient and a firmer two-tone commit click
    d = 0.055
    tt = t(d)
    hover = (np.sin(2 * np.pi * 1480 * tt) + 0.35 * np.sin(2 * np.pi * 2960 * tt)) * env_exp(d, 0.014, 0.0004)
    save("ui_hover.wav", norm(hover, 0.28))
    d = 0.085
    tt = t(d)
    click = (np.sin(2 * np.pi * 780 * tt) + 0.55 * np.sin(2 * np.pi * 1170 * tt)) * env_exp(d, 0.022, 0.0003)
    click += band(white(d), 1800, 7000) * env_exp(d, 0.006, 0.0002) * 0.18
    save("ui_click.wav", norm(click, 0.38))
    tactical_audio()
    atmosphere_audio()


def atmosphere_audio():
    """radio squelch, cloud wind rush and the ambient score (own seed: the older files stay bit-identical)"""
    global rng
    rng = np.random.default_rng(9009)
    # squelch: a key click, a short burst of band-limited static, a softer tail click
    d = 0.14
    tt = t(d)
    static = band(white(d), 700, 3800) * np.where(tt < 0.095, 1.0, np.exp(-(tt - 0.095) / 0.008)) * (1 - np.exp(-tt / 0.002))
    key = band(white(d), 1800, 6500) * env_exp(d, 0.004, 0.0002) * 2.2
    tail = np.zeros_like(tt)
    i0 = int(0.1 * SR)
    tail[i0:] = band(white(d), 1200, 5000)[:len(tt) - i0] * env_exp(d, 0.005, 0.0002)[:len(tt) - i0] * 1.5
    save("radio_click.wav", norm(static * 0.55 + key + tail, 0.42))
    # wind rush inside cloud: broad pink noise with slow gusts
    d = 6.0
    tt = t(d)
    gust = 1 + 0.28 * np.sin(2 * np.pi * tt * 2 / 5.75) + 0.17 * np.sin(2 * np.pi * tt * 7 / 5.75 + 1.7)
    rush = band(pink(d), 220, 2600) * gust + 0.45 * band(brown(d), 60, 300) + 0.12 * band(white(d), 4000, 9000) * gust
    save("wind_rush.wav", norm(loopable(rush), 0.75))
    # pad: a low D-minor stack of detuned sines with slow swells; every partial and swell completes whole cycles in the loop
    length = 16.0
    tt = t(length)

    def loop_f(f):
        return round(f * length) / length

    pad = np.zeros_like(tt)
    voices = [(36.71, 1.00, 1, 0.0), (73.42, 0.75, 2, 1.3), (110.0, 0.46, 3, 2.1), (146.83, 0.30, 1, 4.0),
              (174.61, 0.20, 2, 0.7), (220.0, 0.11, 3, 5.2)]
    for f, amp, swell, phase in voices:
        for detune in (-0.19, 0.0, 0.23):
            fq = loop_f(f + detune)
            tone = np.sin(2 * np.pi * fq * tt + phase) + 0.12 * np.sin(2 * np.pi * loop_f(2 * (f + detune)) * tt + 2 * phase)
            pad += amp * tone * (0.68 + 0.32 * np.sin(2 * np.pi * swell * tt / length + phase + 9 * detune)) / 3
    air = loopable(band(white(length + 0.5), 280, 900, 2), 0.5)
    pad += 0.035 * air * (0.6 + 0.4 * np.sin(2 * np.pi * 2 * tt / length))
    save("music_pad.wav", norm(pad, 0.55))
    # pulse: a soft two-beat low heartbeat at 80 bpm with a faint muted tick on the off-beat
    length = 12.0
    pulse = np.zeros(int(length * SR))

    def place(at, sound):
        i = int(at * SR)
        n = min(len(sound), len(pulse) - i)
        pulse[i:i + n] += sound[:n]

    for beat in range(16):
        base = beat * 0.75
        for offset, gain, f0 in ((0.0, 1.0, 55.0), (0.19, 0.55, 49.0)):
            u = t(0.34)
            thump = np.sin(2 * np.pi * np.cumsum(f0 * (1 + 0.5 * np.exp(-u / 0.03))) / SR) * env_exp(0.34, 0.085, 0.012)
            place(base + offset, gain * thump)
        place(base + 0.375, 0.07 * band(white(0.06), 900, 2400) * env_exp(0.06, 0.012, 0.002))
    drone = np.sin(2 * np.pi * (round(73.42 * length) / length) * t(length))
    pulse += 0.10 * drone * (0.5 - 0.5 * np.cos(2 * np.pi * t(length) / 0.75))
    save("music_pulse.wav", norm(pulse, 0.7))


def tactical_audio():
    duration = .13
    tt = t(duration)
    first = np.sin(2*np.pi*880*tt) * env_exp(duration,.026)
    delay = int(.046*SR)
    second = np.zeros_like(tt)
    second[delay:] = np.sin(2*np.pi*1320*tt[:-delay]) * env_exp(duration,.033)[:-delay]
    save("ui_confirm.wav",norm(first+.72*second,.36))
    tt = t(2)
    hum = (np.sin(2*np.pi*96*tt)+.32*np.sin(2*np.pi*144*tt)) * (.84+.16*np.cos(2*np.pi*2*tt))
    save("replay_hum.wav",norm(hum,.19))


if __name__ == "__main__":
    if "--tactical-only" in sys.argv:
        tactical_audio()
    elif "--atmosphere-only" in sys.argv:
        atmosphere_audio()
    else:
        main()
