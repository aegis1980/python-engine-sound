import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import sounddevice as sd
from scipy import signal
from scipy.io import wavfile

FIRING_INTERVAL_DEG = 72.0
BASE_GAIN = 0.65  # Leaves headroom to prevent PAM8403 clipping
FADE_SECONDS = 0.015  # Fade at each end of a rendered sweep
TUNING_FILE = Path(__file__).with_name("tuning.json")  # settings saved from the control panel

# The output level is set so a full-throttle sweep over this range peaks at BASE_GAIN.
CALIBRATION_RPM = (800.0, 9000.0)
CALIBRATION_SECONDS = 2.0


@dataclass
class ExhaustSource:
    """The gas leaving each cylinder: the settings the control panel's knobs turn.

    The speakers fire into real pipes, which supply the resonances, the tailpipe
    radiation and any muffling. Nothing here imitates pipework.
    """
    blowdown_seconds: float = 0.0005       # time for the blowdown rush to peak once the exhaust valve opens
    blowdown_at_idle: float = 0.4          # blowdown strength with the throttle closed, relative to wide open
    displacement_level: float = 0.25       # slower flow as the piston pushes the rest out, relative to full blowdown
    displacement_deg: float = 240.0        # crank degrees the exhaust valve stays open
    firing_variation: float = 0.08         # +/- random strength of each firing at full throttle (2.5x that with it closed)
    firing_jitter_seconds: float = 0.0001  # each firing arrives up to this late; turns the top harmonics to noise
    cylinder_spread: float = 0.05          # fixed +/- difference in strength between cylinders
    flow_noise: float = 0.10               # turbulence hiss riding on each pulse, relative to the pulse
    hiss_low_hz: float = 800.0             # frequency range of that hiss
    hiss_high_hz: float = 5000.0
    dc_block_hz: float = 20.0              # removes the steady part of the flow, which a speaker cannot reproduce

    @classmethod
    def load(cls, path=None):
        """The defaults above, overridden by whatever the control panel last saved."""
        source = cls()
        path = path or TUNING_FILE
        if path.exists():
            saved = json.loads(path.read_text())
            for field in fields(cls):
                if field.name in saved:
                    setattr(source, field.name, float(saved[field.name]))
        return source

    def save(self, path=None):
        (path or TUNING_FILE).write_text(json.dumps(asdict(self), indent=2) + "\n")

# Cylinder(s) played by each output channel (the 4-Amp Map), in standard
# Windows 7.1 Surround index order: [0:FL, 1:FR, 2:FC, 3:LFE, 4:BL, 5:BR, 6:SL, 7:SR]
# Both pairs are cylinders that fire 360 degrees apart, so each paired channel
# carries an evenly spaced pulse train and the two sound alike.
CHANNEL_CYLINDERS = (
    (1,),    # Rear Green L  -> Amp 1 L -> Cyl 1 (0°)
    (2,),    # Rear Green R  -> Amp 1 R -> Cyl 2 (72°)
    (7,),    # Rear Pink L   -> Amp 3 L -> Cyl 7 (432°)
    (10,),   # Rear Pink R   -> Amp 3 R -> Cyl 10 (648°)
    (6,),    # Rear Blue L   -> Amp 2 L -> Cyl 6 (360°)
    (5,),    # Rear Blue R   -> Amp 2 R -> Cyl 5 (288°)
    (3, 8),  # Front Green L -> Amp 4 L -> Cyl 3 (144°) + Cyl 8 (504°), paired speakers
    (4, 9),  # Front Green R -> Amp 4 R -> Cyl 4 (216°) + Cyl 9 (576°), paired speakers
)

# Stereo preview: one cylinder bank per side. It is the same raw cylinder signal
# the pipes are fed, so without pipes it sounds duller than the rig.
BANK_CYLINDERS = ((1, 3, 5, 7, 9), (2, 4, 6, 8, 10))


def amp_map_trim(paired_gain_trim):
    """Gain of each 4-Amp Map channel: the trim on the paired-speaker channels, 1 on the rest."""
    return np.array([paired_gain_trim if len(cylinders) > 1 else 1.0
                     for cylinders in CHANNEL_CYLINDERS])


def firing_angle(cylinder):
    """Crank angle (degrees) at which a cylinder fires. Firing order is 1-2-...-10;
    odd cylinders are Bank 1, even cylinders are Bank 2."""
    return (cylinder - 1) * FIRING_INTERVAL_DEG


FIRING_ANGLES = np.array([firing_angle(n) for n in range(1, 11)])


def _firing_random(event, stream):
    """Repeatable pseudo-random numbers in [0, 1), one per firing event.

    Every sample of one exhaust pulse has to see the same variation, so it is
    worked out from the event's number rather than drawn from a generator.
    """
    h = (np.asarray(event, dtype=np.int64) * 4 + stream).astype(np.uint64)
    h ^= h >> np.uint64(33)
    h *= np.uint64(0xFF51AFD7ED558CCD)
    h ^= h >> np.uint64(33)
    h *= np.uint64(0xC4CEB9FE1A85EC53)
    h ^= h >> np.uint64(33)
    return (h >> np.uint64(11)) / float(1 << 53)


ALL_CYLINDERS = np.arange(10)
# Where each cylinder sits within the spread between cylinders, -1..1
CYLINDER_OFFSET = 2.0 * _firing_random(ALL_CYLINDERS, 2) - 1.0


def cylinder_flow(theta, rpm, load, source, cylinders=ALL_CYLINDERS):
    """Exhaust gas flow out of each cylinder: shape (len(theta), len(cylinders)).

    theta: crank angle in degrees, not wrapped (it keeps counting up, so each
           firing can be told apart from the one before)
    rpm, load: engine speed and load (0..1) at the same instants, each either
           one number or an array like theta
    source: the ExhaustSource settings
    cylinders: which cylinders to work out, numbered from 0
    """
    rpm = np.maximum(np.asarray(rpm, dtype=float), 1.0).reshape(-1, 1)
    load = np.asarray(load, dtype=float).reshape(-1, 1)
    since_first_firing = theta[:, None] - FIRING_ANGLES[cylinders]
    cycle = np.floor(since_first_firing / 720.0)
    event = cycle.astype(np.int64) * 10 + cylinders

    # No two firings are alike: each has its own strength and arrives a touch
    # late, and combustion is less steady at light load.
    variation = source.firing_variation * (2.5 - 1.5 * load)
    strength = ((1.0 + source.cylinder_spread * CYLINDER_OFFSET[cylinders])
                * (1.0 + variation * (2.0 * _firing_random(event, 0) - 1.0)))
    late_deg = source.firing_jitter_seconds * _firing_random(event, 1) * 6.0 * rpm  # 1 rpm = 6 deg/s
    angle = np.maximum(since_first_firing - 720.0 * cycle - late_deg, 0.0)

    # Blowdown: cylinder pressure rushing out as the exhaust valve opens. It takes
    # a fixed time rather than a fixed crank angle, and it is what load changes most.
    t = angle / (6.0 * rpm * source.blowdown_seconds)
    blowdown = ((source.blowdown_at_idle + (1.0 - source.blowdown_at_idle) * load)
                * t * np.exp(1.0 - t))

    # Displacement: the piston pushing the remaining gas out over the exhaust stroke.
    displacement = source.displacement_level * np.where(
        angle < source.displacement_deg,
        np.sin(np.pi * angle / source.displacement_deg) ** 2, 0.0)

    return strength * (blowdown + displacement)


class EngineVoice:
    """Turns crank angle, engine speed and load into the output channels.

    It keeps its filter and noise state between calls, so the live engine can
    render block by block and the sweep can render in one go.

    routing: for each output channel, the cylinders it plays (CHANNEL_CYLINDERS
             for the 4-Amp Map, BANK_CYLINDERS for a stereo preview)
    source:  the ExhaustSource settings. They may be changed while the voice is
             in use; call retune() and calibrate() afterwards.
    trim:    gain for each output channel, if they are not all the same
    """

    def __init__(self, sample_rate, routing, source, trim=None):
        self.sample_rate = sample_rate
        self.source = source
        self._cylinders = np.array(sorted({n - 1 for cylinders in routing for n in cylinders}))
        self._mix = np.zeros((len(self._cylinders), len(routing)))  # cylinders to output channels
        for channel, cylinders in enumerate(routing):
            for n in cylinders:
                self._mix[np.searchsorted(self._cylinders, n - 1), channel] = 1.0
        self._trim = np.ones(len(routing)) if trim is None else np.asarray(trim, dtype=float)
        self.retune()
        self.calibrate()
        self.reset()

    def retune(self):
        """Rebuild the filters after the source's hiss band or DC block has changed."""
        high = min(self.source.hiss_high_hz, 0.45 * self.sample_rate)
        band = (min(self.source.hiss_low_hz, 0.9 * high), high)
        self._hiss_band = signal.butter(1, band, "bandpass", fs=self.sample_rate, output="sos")
        self._dc_block = signal.butter(1, self.source.dc_block_hz, "highpass",
                                       fs=self.sample_rate, output="sos")

    def calibrate(self):
        """Set the output level: a full-throttle sweep through the rev range peaks at BASE_GAIN."""
        rpm = np.linspace(*CALIBRATION_RPM, int(CALIBRATION_SECONDS * self.sample_rate))
        sweep, _ = self._render(np.cumsum(rpm) * 6.0 / self.sample_rate, rpm, 1.0,
                                self._silence())
        self.scale = self._trim * BASE_GAIN / np.abs(sweep).max()

    def reset(self):
        """Start again from silence."""
        self._state = self._silence()

    def _silence(self):
        # Noise generator, hiss filter memory, DC block memory
        return (np.random.default_rng(0), np.zeros((1, 2, len(self._cylinders))),
                np.zeros((1, 2, self._mix.shape[1])))

    def _render(self, theta, rpm, load, state):
        rng, hiss_memory, dc_memory = state
        flow = cylinder_flow(theta, rpm, load, self.source, self._cylinders)
        # Turbulence hiss, strongest where the gas is moving fastest.
        hiss, hiss_memory = signal.sosfilt(self._hiss_band, rng.standard_normal(flow.shape),
                                           axis=0, zi=hiss_memory)
        flow += self.source.flow_noise * flow ** 2 * hiss
        out, dc_memory = signal.sosfilt(self._dc_block, flow @ self._mix, axis=0, zi=dc_memory)
        return out, (rng, hiss_memory, dc_memory)

    def render(self, theta, rpm, load):
        """Output samples, shape (len(theta), channels), for the next stretch of crank angle."""
        out, self._state = self._render(theta, rpm, load, self._state)
        return out * self.scale


def generate_lfa_v10_4amp_signal(
    duration=10.0,
    start_rpm=3000,
    end_rpm=9000,
    sample_rate=48000,
    paired_gain_trim=1.0,
    source=None
):
    """
    Generates an 8-channel (7.1 Surround) full-throttle rev sweep for a
    10-cylinder 72-degree even-firing Lexus LFA V10 wired across 4 stereo amps.

    Parameters:
    - paired_gain_trim: Adjusts relative amplitude of Channels 6 & 7 (the paired
      speakers on Amp 4). Use >1.0 (e.g. 1.25) if wired in series (8 ohm total)
      or <1.0 (e.g. 0.85) if wired in parallel to match single-speaker SPL.
    - source: ExhaustSource settings. Left out, it uses the ones saved from the
      control panel, or the defaults if nothing has been saved.
    """
    total_samples = int(duration * sample_rate)

    # 1. Instantaneous RPM sweep & continuous crankshaft angle (1 rpm = 6 deg/s)
    rpm = np.linspace(start_rpm, end_rpm, total_samples)
    theta_crank = np.cumsum(rpm * 6.0 / sample_rate)

    # 2. Synthesize all 10 cylinders and route them per the 4-Amp Map (CHANNEL_CYLINDERS)
    voice = EngineVoice(sample_rate, CHANNEL_CYLINDERS, source or ExhaustSource.load(),
                        amp_map_trim(paired_gain_trim))
    audio_7_1 = voice.render(theta_crank, rpm, 1.0).astype(np.float32)

    # Clip guard
    audio_7_1 = np.clip(audio_7_1, -0.98, 0.98)

    # Fade in and out so playback starts and stops without a click
    fade = np.linspace(0.0, 1.0, min(int(FADE_SECONDS * sample_rate), total_samples // 2),
                       dtype=np.float32)
    if fade.size:
        audio_7_1[:fade.size] *= fade[:, None]
        audio_7_1[-fade.size:] *= fade[::-1, None]
    return audio_7_1, sample_rate


def find_realtek_7_1_device():
    """Finds the 8-channel Realtek output device index on Windows.

    Only the WASAPI entry counts: its channel count is the speaker layout set in
    Windows. The MME and DirectSound entries report 8 channels even when Windows
    is set to stereo or 5.1, and playing through them folds the channels together.
    """
    wasapi = next((idx for idx, api in enumerate(sd.query_hostapis())
                   if 'WASAPI' in api['name']), None)
    for idx, dev in enumerate(sd.query_devices()):
        if (dev['hostapi'] == wasapi and 'Realtek' in dev['name']
                and dev['max_output_channels'] >= 8):
            return idx, dev['name']
    return None, None


if __name__ == "__main__":
    device_idx, device_name = find_realtek_7_1_device()
    # WASAPI plays only at the sample rate Windows has set for the device.
    device_rate = (int(sd.query_devices(device_idx)['default_samplerate'])
                   if device_idx is not None else 48000)

    # Generate 10-second rev sweep from 3,000 RPM to 9,000 RPM
    # Set paired_gain_trim=1.25 if Amp 4 speakers are wired in series (8 ohm),
    # or 0.90 if wired in parallel.
    audio_out, sr = generate_lfa_v10_4amp_signal(
        duration=10.0,
        start_rpm=3000,
        end_rpm=9000,
        sample_rate=device_rate,
        paired_gain_trim=1.0
    )

    # Save 8-channel WAV file for verification or DAW playback
    wavfile.write("lfa_v10_4amp_7_1.wav", sr, audio_out)
    print("Saved 8-channel test file: lfa_v10_4amp_7_1.wav")

    # Play directly to retasked Realtek 7.1 outputs
    if device_idx is not None:
        print(f"Playing live on [{device_idx}] {device_name}...")
        sd.play(audio_out, samplerate=sr, device=device_idx)
        sd.wait()
        print("Playback finished.")
    else:
        print("Error: No 8-channel Realtek device found. Check Windows Sound -> Configure -> 7.1 Surround.")
