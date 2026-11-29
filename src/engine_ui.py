"""Live LFA V10 engine sound with a small control panel.

Run:   python src/engine_ui.py
Keys:  I = ignition, Space = full blip, 1 / 2 / 3 = light / medium / full blip,
       Up / Down = throttle
Knobs: drag up or down to turn, double-click to return one to its default
GT7:   connect to a PlayStation running Gran Turismo 7 and the engine follows
       the game's revs and throttle instead of the controls
"""
import errno
import math
import queue
import random
import socket
import tkinter as tk
from dataclasses import fields
from tkinter import messagebox

import numpy as np
import sounddevice as sd

from gt7 import TELEMETRY_PORT, GT7Client, car_name, load_console, save_console
from sound import (BANK_CYLINDERS, CHANNEL_CYLINDERS, TUNING_FILE, EngineVoice, ExhaustSource,
                   amp_map_trim, find_realtek_7_1_device)

IDLE_RPM = 1000.0
REDLINE_RPM = 9000.0  # the LFA's; a car from GT7 brings its own
CRANK_RPM = 250.0
CRANK_TIME = 0.7      # seconds on the starter before the engine catches
MAX_DECEL = 6000.0    # rpm/s the engine sheds with the throttle closed
RPM_SMOOTHING = 0.12  # seconds; rounds off the approach to the target rpm
IDLE_LOAD = 0.3       # throttle the idle controller holds open to keep the engine turning over
IDLE_WANDER_RPM = 25.0  # how far the idle speed drifts about, so it is never a fixed pitch
IDLE_WANDER_SECONDS = 0.5
GAME_RPM_SMOOTHING = 0.025  # seconds; bridges the steps between telemetry packets (60 a second)

# Button label, throttle opening (0..1), hold time in seconds
BLIPS = (("Light", 0.3, 0.10), ("Medium", 0.6, 0.16), ("Full", 1.0, 0.25))


def loudness(load):
    """Output gain for an engine load of 0..1."""
    return 0.5 + 0.5 * load


class EngineSim:
    """Real-time counterpart of the sweep in sound.py.

    The UI thread writes `throttle`, `ignition`, `muted` and `game`, calls
    `blip()` and reads `rpm`. It may also edit `source` and then call
    `voice.retune()` and `voice.calibrate()`. Everything else belongs to the
    audio callback.
    """

    def __init__(self, sample_rate, channels=8, paired_gain_trim=1.0, source=None):
        self.sample_rate = sample_rate
        self.throttle = 0.0    # 0..1
        self.ignition = False
        self.muted = False     # fades to silence within one block; set before closing the stream
        self.rpm = 0.0
        self.redline = REDLINE_RPM  # where full throttle takes the engine on the controls
        # Anything whose engine_input() returns (rpm, throttle) or None, such as a
        # GT7Client. While it returns values the engine follows them, not the controls.
        self.game = None

        self.source = source or ExhaustSource.load()
        if channels == 8:
            self.voice = EngineVoice(sample_rate, CHANNEL_CYLINDERS, self.source,
                                     amp_map_trim(paired_gain_trim))
        else:
            self.voice = EngineVoice(sample_rate, BANK_CYLINDERS, self.source)
        self._blips = queue.SimpleQueue()
        self._blip_amount = 0.0
        self._blip_left = 0.0  # seconds
        self._theta = 0.0      # crank angle in degrees; keeps counting up
        self._gain = 0.0
        self._load = 0.0       # smoothed throttle; drives loudness and how hard each cylinder fires
        self._wander = 0.0     # current drift of the idle speed, rpm
        self._run_time = 0.0   # seconds since the ignition was switched on
        self._was_on = False

    def blip(self, amount, duration):
        """Open the throttle to `amount` for `duration` seconds."""
        self._blips.put((amount, duration))

    def operating_point(self):
        """(rpm, load, gain, running) to show a pulse for: live values, or idle when stopped."""
        if self.rpm >= 2.0 * CRANK_RPM:
            return self.rpm, self._load, self._gain, True
        return IDLE_RPM, IDLE_LOAD, loudness(IDLE_LOAD), False

    def callback(self, outdata, frames, time_info, status):
        rpm_before, gain_before, load_before = self.rpm, self._gain, self._load
        self._advance(frames / self.sample_rate)
        if rpm_before == 0.0 and self.rpm == 0.0:
            outdata.fill(0.0)
            return

        # Ramp rpm, gain and load across the block so none changes in audible steps.
        ramp = np.arange(1, frames + 1) / frames
        rpm = rpm_before + (self.rpm - rpm_before) * ramp
        gain = gain_before + (self._gain - gain_before) * ramp
        load = load_before + (self._load - load_before) * ramp

        theta = self._theta + np.cumsum(rpm) * (6.0 / self.sample_rate)  # 1 rpm = 6 deg/s
        self._theta = theta[-1]

        wave = self.voice.render(theta, rpm, load)
        outdata[:] = np.clip(wave * gain[:, None], -0.98, 0.98)

    def _advance(self, dt):
        """Move engine speed and loudness forward by dt seconds."""
        while not self._blips.empty():
            self._blip_amount, self._blip_left = self._blips.get_nowait()

        game = self.game
        game_input = game.engine_input() if game is not None else None
        if game_input is not None:
            self._follow_game(dt, *game_input)
            return

        throttle = self.throttle
        if self._blip_left > 0.0:
            throttle = max(throttle, self._blip_amount)
            self._blip_left -= dt

        if self.ignition and not self._was_on:
            # No starter needed if the engine is still spinning fast enough to catch.
            self._run_time = 0.0 if self.rpm < CRANK_RPM else CRANK_TIME
        self._was_on = self.ignition

        if not self.ignition:
            throttle, target, max_accel = 0.0, 0.0, 0.0
        elif self._run_time < CRANK_TIME:
            throttle, target, max_accel = 0.0, CRANK_RPM, 1500.0
            self._run_time += dt
        else:
            # A short flare above idle right after the engine catches.
            flare = 600.0 * math.exp(-(self._run_time - CRANK_TIME) / 0.35)
            # Idle speed drifts slowly at random; the drift fades as the throttle opens.
            step = min(dt / IDLE_WANDER_SECONDS, 1.0)
            self._wander += (IDLE_WANDER_RPM * math.sqrt(2.0 * step) * random.gauss(0.0, 1.0)
                             - self._wander * step)
            target = min(IDLE_RPM + flare + self._wander * (1.0 - throttle)
                         + throttle * (self.redline - IDLE_RPM), self.redline)
            max_accel = 4000.0 + 12000.0 * throttle
            self._run_time += dt

        rate = (target - self.rpm) / RPM_SMOOTHING
        rpm = self.rpm + min(max(rate, -MAX_DECEL), max_accel) * dt
        if not self.ignition and rpm < 20.0:
            rpm = 0.0
        self.rpm = rpm

        self._update_load(throttle, dt, self.ignition)

    def _follow_game(self, dt, rpm, throttle):
        """Track the game's engine speed and throttle instead of simulating them."""
        self._blip_left = 0.0
        self.rpm += (rpm - self.rpm) * (1.0 - math.exp(-dt / GAME_RPM_SMOOTHING))
        if rpm <= 0.0 and self.rpm < 20.0:
            self.rpm = 0.0
        self._update_load(throttle, dt, rpm > 0.0)

    def _update_load(self, throttle, dt, running):
        # Near idle speed the idle controller holds the throttle open a little, so an
        # idling engine fires harder than one coasting down with the throttle shut.
        idle_load = 0.0
        if running:
            idle_load = IDLE_LOAD * min(max((IDLE_RPM + 400.0 - self.rpm) / 400.0, 0.0), 1.0)
        self._load += (max(throttle, idle_load) - self._load) * (1.0 - math.exp(-dt / 0.05))
        # Fade out below 200 rpm so the engine stops without a click.
        self._gain = 0.0 if self.muted else loudness(self._load) * min(self.rpm / 200.0, 1.0)


def pick_output():
    """Return (device, channels, description) for the best available output.

    Uses the Realtek 7.1 output when Windows exposes all 8 channels, otherwise a
    stereo preview on the default output.
    """
    device, name = find_realtek_7_1_device()
    if device is not None:
        return device, 8, f"7.1 output: {name}"

    device = None  # PortAudio's default output
    wasapi = next((api for api in sd.query_hostapis() if "WASAPI" in api["name"]), None)
    if wasapi is not None and wasapi["default_output_device"] >= 0:
        device = wasapi["default_output_device"]

    name = sd.query_devices(device, "output")["name"]
    return device, 2, (f"Stereo preview: {name}\n"
                       "No 8-channel Realtek output found. Set Windows Sound -> "
                       "Configure -> 7.1 Surround to drive the 4 amps.")


BG, PANEL, TEXT, MUTED, AMBER, RED = "#14161a", "#262b33", "#e8eaed", "#8b929c", "#f5a524", "#e5484d"
DIAL_FACE, DIAL_BEZEL = "#0c0e11", "#3a414c"
RED_UNLIT, RED_PRESSED, CHROME = "#b02a31", "#7d1b21", "#6b7480"
AMBER_DIM = "#8a5c14"
FONT = "Segoe UI"
PANEL_WIDTH = 440
THROTTLE_WIDTH, THROTTLE_HEIGHT = 64, 220

DIAL_HEADROOM = 1.1   # the dial runs on past the redline by this much, to the next thousand
DIAL_SIZE = 300
DIAL_START, DIAL_SWEEP = 225.0, 270.0  # needle angle at 0 rpm; degrees swept clockwise to redline
TICK_RADIUS = 132     # outer end of the tick marks
NEEDLE_LENGTH, NEEDLE_TAIL, NEEDLE_HALF_WIDTH = 112, 22, 4
IGNITION_SIZE = 128

# Pulse plot
SCOPE_WIDTH, SCOPE_HEIGHT = 516, 250
SCOPE_LEFT, SCOPE_TOP, SCOPE_RIGHT, SCOPE_BOTTOM = 40, 8, 8, 20  # margins around the traces
SCOPE_LEVELS = (-0.35, 0.95)  # output level at the bottom and top of the plot
SCOPE_LEAD_DEG = 30.0         # crank degrees shown before the cylinder fires
SCOPE_FIRINGS = 5             # consecutive firings drawn faintly behind the ideal pulse

# One row of knobs per tuple. Each knob: ExhaustSource setting, label, lowest,
# highest, multiplier for the number shown, decimals shown, logarithmic travel.
KNOB_ROWS = (
    (("blowdown_seconds", "Blowdown ms", 0.0001, 0.002, 1000.0, 2, True),
     ("blowdown_at_idle", "Idle blowdown", 0.0, 1.0, 1.0, 2, False),
     ("displacement_level", "Displacement", 0.0, 1.0, 1.0, 2, False),
     ("displacement_deg", "Disp. degrees", 120.0, 360.0, 1.0, 0, False),
     ("dc_block_hz", "DC block Hz", 2.0, 200.0, 1.0, 0, True)),
    (("firing_variation", "Variation", 0.0, 0.3, 1.0, 2, False),
     ("firing_jitter_seconds", "Jitter ms", 0.0, 0.0005, 1000.0, 2, False),
     ("cylinder_spread", "Cyl. spread", 0.0, 0.3, 1.0, 2, False),
     ("flow_noise", "Hiss", 0.0, 0.5, 1.0, 2, False),
     ("hiss_low_hz", "Hiss low Hz", 100.0, 3000.0, 1.0, 0, True),
     ("hiss_high_hz", "Hiss high Hz", 1000.0, 12000.0, 1.0, 0, True)),
)
# The settings that make one firing differ from the next
RANDOM_SETTINGS = ("firing_variation", "firing_jitter_seconds", "cylinder_spread", "flow_noise")
KNOB_CELL, KNOB_RADIUS = 86, 16
KNOB_DRAG_PIXELS = 150  # pointer travel that turns a knob from one end to the other


def circle_box(x, y, radius):
    """Bounding box of a circle, in the form Canvas ovals and arcs are given."""
    return x - radius, y - radius, x + radius, y + radius


def caption(parent, text):
    return tk.Label(parent, text=text, font=(FONT, 9), bg=BG, fg=MUTED)


def flat_button(parent, text, command, **options):
    # takefocus=0 keeps Space from also pressing whichever button was tabbed to.
    return tk.Button(parent, text=text, command=command, bg=PANEL, fg=TEXT,
                     activebackground=AMBER, activeforeground=BG, relief="flat",
                     bd=0, cursor="hand2", takefocus=0, **options)


def nice_step(span, about=6):
    """A 1, 2 or 5 times power-of-ten step that splits `span` into roughly `about` parts."""
    rough = span / about
    power = 10.0 ** math.floor(math.log10(rough))
    return min((1.0, 2.0, 5.0, 10.0), key=lambda m: abs(m * power - rough)) * power


class Knob:
    """Rotary control. Drag up or down to turn it; double-click to return it to its default."""

    def __init__(self, parent, label, low, high, multiplier, decimals, log, default, on_turn):
        self._low, self._high, self._log = low, high, log
        self._multiplier, self._decimals = multiplier, decimals
        self._default, self._on_turn = default, on_turn
        self._position = 0.0     # 0..1 around the knob's travel
        self._grabbed = (0, 0.0)  # pointer y and knob position where the drag began

        self._x, self._y = KNOB_CELL / 2, 46
        self.canvas = canvas = tk.Canvas(parent, width=KNOB_CELL, height=94, bg=BG,
                                         highlightthickness=0, cursor="sb_v_double_arrow")
        ring = circle_box(self._x, self._y, KNOB_RADIUS + 6)
        canvas.create_text(self._x, 9, text=label, fill=MUTED, font=(FONT, 9))
        canvas.create_arc(ring, start=DIAL_START - DIAL_SWEEP, extent=DIAL_SWEEP, style="arc",
                          outline=PANEL, width=4)
        self._arc = canvas.create_arc(ring, style="arc", outline=AMBER, width=4)
        canvas.create_oval(circle_box(self._x, self._y, KNOB_RADIUS), fill=PANEL,
                           outline=DIAL_BEZEL, width=2)
        self._pointer = canvas.create_line(0, 0, 0, 0, fill=TEXT, width=2)
        self._readout = canvas.create_text(self._x, 84, fill=TEXT, font=(FONT, 10))

        canvas.bind("<ButtonPress-1>", self._grab)
        canvas.bind("<B1-Motion>", lambda event: self._turn(
            self._grabbed[1] + (self._grabbed[0] - event.y) / KNOB_DRAG_PIXELS))
        canvas.bind("<Double-Button-1>", self._restore)

    def show(self, value):
        """Point the knob at `value` without reporting a change."""
        if self._log:
            position = math.log(max(value, self._low) / self._low) / math.log(self._high / self._low)
        else:
            position = (value - self._low) / (self._high - self._low)
        self._position = position = min(max(position, 0.0), 1.0)

        # Canvas arcs run anticlockwise, so the lit arc starts at the pointer.
        angle = DIAL_START - DIAL_SWEEP * position
        self.canvas.itemconfig(self._arc, start=angle, extent=DIAL_SWEEP * position)
        across, up = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        self.canvas.coords(self._pointer, self._x + 5 * across, self._y - 5 * up,
                           self._x + (KNOB_RADIUS - 3) * across, self._y - (KNOB_RADIUS - 3) * up)
        self.canvas.itemconfig(self._readout,
                               text=f"{value * self._multiplier:.{self._decimals}f}")

    def _turn(self, position):
        position = min(max(position, 0.0), 1.0)
        if self._log:
            value = self._low * (self._high / self._low) ** position
        else:
            value = self._low + (self._high - self._low) * position
        self.show(value)
        self._on_turn(value)

    def _grab(self, event):
        self._grabbed = (event.y, self._position)

    def _restore(self, event):
        self.show(self._default)
        self._on_turn(self._default)
        self._grab(event)


class TuningPanel:
    """A plot of one cylinder's pulse against time, with a knob for each exhaust source setting."""

    def __init__(self, parent, engine):
        self.engine = engine
        self.frame = tk.Frame(parent, bg=BG)
        self._dirty = True
        self._drawn = (0.0, 0.0, 0.0, False)  # operating point the plot was last drawn for
        self._calibration = None              # id of the recalibration waiting to run

        # Cylinder 1 on its own, twice: as the speaker gets it, and with the
        # randomness switched off to show the underlying pulse.
        self._ideal_source = ExhaustSource()
        self._firings = EngineVoice(engine.sample_rate, ((1,),), engine.source)
        self._ideal = EngineVoice(engine.sample_rate, ((1,),), self._ideal_source)
        self._follow_source()
        self._ideal.scale = self._firings.scale

        self._title = caption(self.frame, "")
        self._title.pack(anchor="w")
        self._build_scope()
        notes = caption(self.frame, "Speaker output against milliseconds since the cylinder fired.\n"
                                    "Bright: the pulse with no randomness.   "
                                    f"Faint: {SCOPE_FIRINGS} firings in a row.")
        notes.config(justify="left")
        notes.pack(anchor="w", pady=(4, 12))

        self._knobs = {}
        defaults = ExhaustSource()
        for row in KNOB_ROWS:
            knob_row = tk.Frame(self.frame, bg=BG)
            knob_row.pack(anchor="w", pady=(0, 6))
            for name, label, low, high, multiplier, decimals, log in row:
                knob = Knob(knob_row, label, low, high, multiplier, decimals, log,
                            getattr(defaults, name),
                            lambda value, name=name: self._turned(name, value))
                knob.show(getattr(engine.source, name))
                knob.canvas.pack(side="left")
                self._knobs[name] = knob

        actions = tk.Frame(self.frame, bg=BG)
        actions.pack(anchor="w", pady=(10, 0))
        flat_button(actions, "Save", self._save, font=(FONT, 10), width=9).pack(side="left")
        flat_button(actions, "Defaults", self._restore_defaults, font=(FONT, 10), width=9
                    ).pack(side="left", padx=8)
        self._status = caption(actions, "Drag a knob up or down to turn it; double-click to reset it.")
        self._status.pack(side="left", padx=8)

    def _build_scope(self):
        scope = self.scope = tk.Canvas(self.frame, width=SCOPE_WIDTH, height=SCOPE_HEIGHT,
                                       bg=DIAL_FACE, highlightthickness=1,
                                       highlightbackground=DIAL_BEZEL)
        scope.pack(pady=(4, 0))
        for level in (-0.25, 0.0, 0.25, 0.5, 0.75):
            y = self._scope_y(level)
            scope.create_line(SCOPE_LEFT, y, SCOPE_WIDTH - SCOPE_RIGHT, y,
                              fill=DIAL_BEZEL if level == 0.0 else PANEL)
            scope.create_text(SCOPE_LEFT - 6, y, text=f"{level:g}", anchor="e", fill=MUTED,
                              font=(FONT, 8))
        self._firing_lines = [scope.create_line(0, 0, 0, 0, fill=AMBER_DIM)
                              for _ in range(SCOPE_FIRINGS)]
        self._ideal_line = scope.create_line(0, 0, 0, 0, fill=AMBER, width=2)

    @staticmethod
    def _scope_y(level):
        low, high = SCOPE_LEVELS
        return SCOPE_TOP + ((high - np.clip(level, low, high)) / (high - low)
                            * (SCOPE_HEIGHT - SCOPE_TOP - SCOPE_BOTTOM))

    def _follow_source(self):
        """Carry the engine's settings into the plot's voices and every voice's filters."""
        for field in fields(ExhaustSource):
            setattr(self._ideal_source, field.name, getattr(self.engine.source, field.name))
        for name in RANDOM_SETTINGS:
            setattr(self._ideal_source, name, 0.0)
        for voice in (self.engine.voice, self._firings, self._ideal):
            voice.retune()
        self._dirty = True

    def _settings_changed(self):
        self._follow_source()
        # Resetting the output level takes a moment, so wait until the knob comes to rest.
        if self._calibration is not None:
            self.frame.after_cancel(self._calibration)
        self._calibration = self.frame.after(250, self._calibrate)

    def _calibrate(self):
        self._calibration = None
        self.engine.voice.calibrate()
        self._firings.calibrate()
        self._ideal.scale = self._firings.scale
        self._dirty = True

    def _turned(self, name, value):
        setattr(self.engine.source, name, value)
        self._status.config(text="Not saved")
        self._settings_changed()

    def _save(self):
        self.engine.source.save()
        self._status.config(text=f"Saved to {TUNING_FILE.name}")

    def _restore_defaults(self):
        defaults = ExhaustSource()
        for name, knob in self._knobs.items():
            setattr(self.engine.source, name, getattr(defaults, name))
            knob.show(getattr(defaults, name))
        self._status.config(text="Defaults restored, not saved")
        self._settings_changed()

    def refresh(self):
        """Redraw the plot if the settings or the engine's speed, load or loudness have moved."""
        rpm, load, gain, running = point = self.engine.operating_point()
        was_rpm, was_load, was_gain, was_running = self._drawn
        if not (self._dirty or running != was_running or abs(rpm - was_rpm) > 0.02 * was_rpm
                or abs(load - was_load) > 0.02 or abs(gain - was_gain) > 0.02):
            return
        self._dirty, self._drawn = False, point
        self._title.config(text=f"Cylinder 1 pulse at {round(rpm, -1):,.0f} rpm, {load:.0%} load"
                           if running else "Cylinder 1 pulse at idle (engine stopped)")

        source, rate = self.engine.source, self.engine.sample_rate
        cycle = rate * 120.0 / rpm    # samples in one 720-degree engine cycle
        per_degree = cycle / 720.0
        lead = int(SCOPE_LEAD_DEG * per_degree)
        window = lead + int((max(source.displacement_deg, 240.0) + 60.0) * per_degree)
        # Run some cycles first so the DC block has settled (four of its time constants).
        settle = int(4.0 / (2.0 * math.pi * source.dc_block_hz) * rate / cycle) + 2
        theta = np.arange(1, int((settle + SCOPE_FIRINGS) * cycle) + 1) / per_degree
        self._firings.reset()
        self._ideal.reset()
        firings = self._firings.render(theta, rpm, load)[:, 0] * gain
        ideal = self._ideal.render(theta[:int((settle + 1) * cycle)], rpm, load)[:, 0] * gain

        step = max(1, window // 600)  # no need to draw more points than there are pixels
        ms = (np.arange(0, window, step) - lead) * (1000.0 / rate)
        width = SCOPE_WIDTH - SCOPE_LEFT - SCOPE_RIGHT
        x = SCOPE_LEFT + (ms - ms[0]) / (ms[-1] - ms[0]) * width

        def trace(samples, firing):
            start = int((settle + firing) * cycle) - lead
            y = self._scope_y(samples[start:start + window:step])
            return np.column_stack([x[:len(y)], y]).ravel().tolist()

        for firing, line in enumerate(self._firing_lines):
            self.scope.coords(line, *trace(firings, firing))
        self.scope.coords(self._ideal_line, *trace(ideal, 0))

        self.scope.delete("time")
        tick = nice_step(ms[-1] - ms[0])
        for k in range(math.ceil(ms[0] / tick), math.floor(ms[-1] / tick) + 1):
            tick_x = SCOPE_LEFT + (k * tick - ms[0]) / (ms[-1] - ms[0]) * width
            self.scope.create_line(tick_x, SCOPE_TOP, tick_x, SCOPE_HEIGHT - SCOPE_BOTTOM,
                                   fill=DIAL_BEZEL if k == 0 else PANEL, tags="time")
            self.scope.create_text(tick_x, SCOPE_HEIGHT - SCOPE_BOTTOM + 10, text=f"{k * tick:g}",
                                   fill=MUTED, font=(FONT, 8), tags="time")
        self.scope.tag_lower("time")


class GT7Panel:
    """Connects to Gran Turismo 7 on a PlayStation and shows what the game reports."""

    # Readout key and label; six of them span the width of the pulse plot.
    READOUTS = (("speed", "Speed km/h"), ("gear", "Gear"), ("rpm", "Game rpm"),
                ("throttle", "Throttle"), ("brake", "Brake"), ("rate", "Packets/s"))

    def __init__(self, parent, engine):
        self.engine = engine
        self.client = None
        self._saved = load_console()  # address in the settings file
        self._error = None            # why the last connection attempt failed
        self.frame = tk.Frame(parent, bg=BG)

        top = tk.Frame(self.frame, bg=BG)
        top.pack(anchor="w")
        caption(top, "GRAN TURISMO 7").pack(side="left")
        caption(top, "PS5 address").pack(side="left", padx=(18, 6))
        self.address = tk.Entry(top, width=16, font=(FONT, 11), bg=PANEL, fg=TEXT,
                                insertbackground=TEXT, relief="flat", highlightthickness=1,
                                highlightbackground=DIAL_BEZEL, highlightcolor=AMBER)
        self.address.insert(0, self._saved)
        self.address.pack(side="left", ipady=3)
        self.address.bind("<Return>", lambda event: self.toggle())
        self.button = flat_button(top, "Connect", self.toggle, font=(FONT, 10), width=11)
        self.button.pack(side="left", padx=8)

        self.car = tk.Label(self.frame, font=(FONT, 11, "bold"), bg=BG, fg=TEXT)
        self.car.pack(anchor="w", pady=(8, 0))

        tiles = tk.Frame(self.frame, bg=BG)
        tiles.pack(anchor="w", pady=(4, 0))
        self._values = {}
        for key, label in self.READOUTS:
            tile = tk.Frame(tiles, bg=BG, width=SCOPE_WIDTH // len(self.READOUTS), height=48)
            tile.pack_propagate(False)
            tile.pack(side="left")
            caption(tile, label).pack(anchor="w")
            self._values[key] = tk.Label(tile, font=(FONT, 14, "bold"), bg=BG, fg=TEXT)
            self._values[key].pack(anchor="w")

        self.status = caption(self.frame, "")
        self.status.config(justify="left", wraplength=SCOPE_WIDTH)
        self.status.pack(anchor="w", pady=(6, 0))
        self.refresh()

    def toggle(self):
        if self.client is not None:
            self.disconnect()
            return
        client = GT7Client(self.address.get().strip())
        try:
            client.start()
        except OSError as error:
            self._error = self._explain(error)
        else:
            self._error = None
            self.client = client
            self.engine.game = client
            self.button.config(text="Disconnect")
        # Let the keyboard shortcuts work again.
        self.frame.winfo_toplevel().focus_set()
        self.refresh()

    def disconnect(self):
        if self.client is None:
            return
        self.engine.game = None
        self.engine.redline = REDLINE_RPM
        self.client.stop()
        self.client = None
        self.button.config(text="Connect")
        self.refresh()

    def _explain(self, error):
        if isinstance(error, socket.gaierror):
            return (f"Cannot find '{self.address.get().strip()}'. Enter the PS5's IP address, "
                    "such as 192.168.1.20, or leave it blank to search the network.")
        if error.errno in (errno.EADDRINUSE, getattr(errno, "WSAEADDRINUSE", None)):
            return (f"Port {TELEMETRY_PORT} is already in use. Close any other GT7 telemetry "
                    "app and connect again.")
        return f"Could not start listening for GT7: {error}"

    def refresh(self):
        client = self.client
        telemetry = client.live() if client is not None else None

        if telemetry is None:
            self.car.config(text="-")
            for value in self._values.values():
                value.config(text="-")
        else:
            # The car's own rev range: for the dial, and for the controls after GT7 goes quiet.
            if 1000 <= telemetry.redline <= 25000:
                self.engine.redline = float(telemetry.redline)
            name = car_name(telemetry.car_id) or f"Unknown car (ID {telemetry.car_id})"
            self.car.config(text=f"{name}   redline {telemetry.redline:,} rpm")

            gear = "R" if telemetry.gear == 0 else str(telemetry.gear)
            for key, text in (("speed", f"{telemetry.speed_kmh:.0f}"), ("gear", gear),
                              ("rpm", f"{telemetry.rpm:,.0f}"),
                              ("throttle", f"{telemetry.throttle:.0%}"),
                              ("brake", f"{telemetry.brake:.0%}"),
                              ("rate", f"{client.packet_rate:.0f}")):
                self._values[key].config(text=text)

            # Remember the console, and show the address a search found.
            if client.console != self._saved:
                save_console(client.console)
                self._saved = client.console
            if client.searching and self.address.get().strip() != client.console:
                self.address.delete(0, "end")
                self.address.insert(0, client.console)

        colour, text = MUTED, ""
        if self._error is not None:
            colour, text = RED, self._error
        elif client is None:
            text = ("Enter the PS5's IP address (PS5 Settings > Network > Connection Status) "
                    "or leave it blank to search the network.")
        elif telemetry is not None:
            colour = TEXT
            text = (f"Receiving from {client.console}. The engine follows GT7."
                    if telemetry.driving else
                    f"Receiving from {client.console}. The engine is stopped while GT7 is in "
                    "a menu, paused or loading.")
        elif client.telemetry is not None:
            text = (f"GT7 at {client.console} has stopped sending. "
                    "The engine is back on the controls.")
        elif client.console is None:
            text = ("Searching the network for a PS5 running GT7. If nothing is found, enter "
                    "its IP address. If Windows asks, allow Python through the firewall.")
        else:
            text = (f"Waiting for GT7 at {client.console}. Check GT7 is running, and if "
                    "Windows asks, allow Python through the firewall.")
        self.status.config(text=text, fg=colour)


def shortcut(action):
    """A key binding that does nothing while typing in a text box."""
    return lambda event: None if isinstance(event.widget, tk.Entry) else action()


class ControlPanel:
    def __init__(self, root, engine, output_description):
        self.root = root
        self.engine = engine
        root.title("LFA V10")
        root.configure(bg=BG, padx=24, pady=18)
        root.resizable(False, False)

        controls = tk.Frame(root, bg=BG)
        controls.grid(row=0, column=0, sticky="n")
        right = tk.Frame(root, bg=BG)
        right.grid(row=0, column=1, sticky="n", padx=(32, 0))
        self.tuning = TuningPanel(right, engine)
        self.tuning.frame.pack(anchor="w")
        self.gt7 = GT7Panel(right, engine)
        self.gt7.frame.pack(anchor="w", pady=(20, 0))

        self.dial = tk.Canvas(controls, width=DIAL_SIZE, height=DIAL_SIZE, bg=BG,
                              highlightthickness=0)
        self.dial.grid(row=0, column=0, columnspan=2, pady=(0, 18))
        self._draw_dial()

        throttle_box = tk.Frame(controls, bg=BG)
        throttle_box.grid(row=1, column=0, sticky="n", padx=(0, 28))
        caption(throttle_box, "THROTTLE").pack()
        # Click or drag anywhere in the bar; it fills from the bottom like a pedal.
        self.throttle = tk.Canvas(throttle_box, width=THROTTLE_WIDTH, height=THROTTLE_HEIGHT,
                                  bg=PANEL, highlightthickness=0, cursor="sb_v_double_arrow")
        self.throttle.pack(pady=(6, 4))
        self.throttle_fill = self.throttle.create_rectangle(0, 0, 0, 0, fill=AMBER, width=0)
        self.throttle_text = tk.Label(throttle_box, font=(FONT, 11), bg=BG, fg=TEXT)
        self.throttle_text.pack()
        for gesture in ("<Button-1>", "<B1-Motion>"):
            self.throttle.bind(
                gesture, lambda event: self.set_throttle(1.0 - event.y / THROTTLE_HEIGHT))
        self.set_throttle(0.0)

        buttons = tk.Frame(controls, bg=BG)
        buttons.grid(row=1, column=1, sticky="n")
        self.ignition = self._draw_ignition(buttons)
        self.ignition.pack(pady=(10, 22))
        self._show_ignition()

        caption(buttons, "BLIP").pack()
        blip_row = tk.Frame(buttons, bg=BG)
        blip_row.pack(pady=(6, 0))
        for label, amount, duration in BLIPS:
            flat_button(blip_row, label, lambda a=amount, d=duration: engine.blip(a, d),
                        font=(FONT, 11), width=7, height=2).pack(side="left", padx=3)

        caption(controls, "I  ignition      Space / 1 / 2 / 3  blip      Up / Down  throttle"
                ).grid(row=2, column=0, columnspan=2, pady=(20, 0))
        tk.Label(controls, text=output_description, font=(FONT, 9), bg=BG, fg=MUTED,
                 justify="left", wraplength=PANEL_WIDTH).grid(
                     row=3, column=0, columnspan=2, sticky="w", pady=(12, 0))

        for key in ("i", "I"):
            root.bind(key, shortcut(self.toggle_ignition))
        root.bind("<space>", shortcut(lambda: engine.blip(*BLIPS[-1][1:])))
        for key, (_, amount, duration) in zip("123", BLIPS):
            root.bind(key, shortcut(lambda a=amount, d=duration: engine.blip(a, d)))
        root.bind("<Up>", shortcut(lambda: self.set_throttle(engine.throttle + 0.1)))
        root.bind("<Down>", shortcut(lambda: self.set_throttle(engine.throttle - 0.1)))
        # Clicking anywhere but a text box takes the keyboard back for the shortcuts.
        root.bind_all("<Button-1>", lambda event: None if isinstance(event.widget, tk.Entry)
                      else root.focus_set(), add="+")
        root.protocol("WM_DELETE_WINDOW", self._close)

        self._frames = 0
        self._refresh()

    def _dial_point(self, rpm, radius):
        """Canvas position `radius` pixels from the hub, in the direction the needle points at `rpm`."""
        angle = math.radians(DIAL_START - DIAL_SWEEP * rpm / self.dial_max)
        centre = DIAL_SIZE / 2
        return centre + radius * math.cos(angle), centre - radius * math.sin(angle)

    def _draw_dial(self):
        dial, centre = self.dial, DIAL_SIZE / 2
        dial.create_oval(circle_box(centre, centre, centre - 4), fill=DIAL_FACE,
                         outline=DIAL_BEZEL, width=3)
        dial.create_text(centre, centre - 50, text="x1000 r/min", fill=MUTED, font=(FONT, 9))
        self.readout = dial.create_text(centre, centre + 98, fill=TEXT,
                                        font=("Consolas", 22, "bold"))
        self.needle = dial.create_polygon(0, 0, 0, 0, 0, 0, 0, 0, fill=AMBER)
        dial.create_oval(circle_box(centre, centre, 12), fill=PANEL, outline=DIAL_BEZEL, width=2)
        self.redline = None
        self._draw_scale(self.engine.redline)

    def _draw_scale(self, redline):
        """Mark the dial for an engine that redlines at `redline` rpm (replacing any marks there)."""
        self.redline = redline
        self.dial_max = math.ceil(redline * DIAL_HEADROOM / 1000.0) * 1000.0
        label_step = 1000 if self.dial_max <= 12000 else 2000
        dial, centre = self.dial, DIAL_SIZE / 2
        dial.delete("scale")

        # Scale arc with a red band from the redline to the end. Canvas arcs run
        # anticlockwise, so both start from the top end of the scale.
        scale_end = DIAL_START - DIAL_SWEEP
        dial.create_arc(circle_box(centre, centre, TICK_RADIUS), start=scale_end,
                        extent=DIAL_SWEEP, style="arc", outline=MUTED, width=2, tags="scale")
        dial.create_arc(circle_box(centre, centre, TICK_RADIUS - 3), start=scale_end,
                        extent=DIAL_SWEEP * (self.dial_max - redline) / self.dial_max,
                        style="arc", outline=RED, width=7, tags="scale")

        for rpm in range(0, int(self.dial_max) + 1, label_step // 2):
            major = rpm % label_step == 0
            colour = RED if rpm >= redline else TEXT if major else MUTED
            dial.create_line(*self._dial_point(rpm, TICK_RADIUS - (16 if major else 8)),
                             *self._dial_point(rpm, TICK_RADIUS),
                             fill=colour, width=3 if major else 1, tags="scale")
            if major:
                dial.create_text(*self._dial_point(rpm, TICK_RADIUS - 34), text=str(rpm // 1000),
                                 fill=colour, font=(FONT, 15, "bold"), tags="scale")
        dial.tag_lower("scale", self.readout)  # under the readout, needle and hub

    def _draw_ignition(self, parent):
        """Round engine start/stop button. The ring around its face lights while the ignition is on."""
        centre = IGNITION_SIZE / 2
        button = tk.Canvas(parent, width=IGNITION_SIZE, height=IGNITION_SIZE, bg=BG,
                           highlightthickness=0)
        # Everything tagged "button" is clickable, so the canvas corners are not.
        button.create_oval(circle_box(centre, centre, centre - 2), fill=DIAL_BEZEL,
                           outline=CHROME, width=2, tags="button")
        self.ignition_ring = button.create_oval(circle_box(centre, centre, centre - 9), width=0,
                                                tags="button")
        self.ignition_face = button.create_oval(circle_box(centre, centre, centre - 15), width=0,
                                                tags="button")
        for text, offset, points in (("ENGINE", -25, 8), ("START", -6, 12), ("STOP", 15, 12)):
            button.create_text(centre, centre + offset, text=text, fill="white",
                               font=(FONT, points, "bold"), tags="button")

        button.tag_bind("button", "<ButtonPress-1>", lambda event: button.itemconfig(
            self.ignition_face, fill=RED_PRESSED))
        button.tag_bind("button", "<ButtonRelease-1>", lambda event: self.toggle_ignition())
        button.tag_bind("button", "<Enter>", lambda event: button.config(cursor="hand2"))
        button.tag_bind("button", "<Leave>", lambda event: button.config(cursor=""))
        return button

    def set_throttle(self, value):
        self.engine.throttle = min(max(value, 0.0), 1.0)
        self._show_throttle()

    def _show_throttle(self):
        """Fill the throttle bar: the game's throttle while GT7 drives the engine, else the control's."""
        game = self.engine.game
        game_input = game.engine_input() if game is not None else None
        value = self.engine.throttle if game_input is None else game_input[1]
        self.throttle.coords(self.throttle_fill, 0, THROTTLE_HEIGHT * (1.0 - value),
                             THROTTLE_WIDTH, THROTTLE_HEIGHT)
        self.throttle_text.config(text=f"{value:.0%}" if game_input is None else f"GT7 {value:.0%}")

    def toggle_ignition(self):
        self.engine.ignition = not self.engine.ignition
        self._show_ignition()

    def _close(self):
        # Let the engine fade out before the stream stops, so quitting mid-rev does not click.
        self.engine.muted = True
        self.gt7.disconnect()
        self.root.after(120, self.root.destroy)

    def _show_ignition(self):
        on = self.engine.ignition
        self.ignition.itemconfig(self.ignition_ring, fill=AMBER if on else DIAL_FACE)
        self.ignition.itemconfig(self.ignition_face, fill=RED if on else RED_UNLIT)

    def _refresh(self):
        if self.engine.redline != self.redline:
            self._draw_scale(self.engine.redline)
        rpm = min(self.engine.rpm, self.dial_max)
        self.dial.itemconfig(self.readout, text=f"{round(rpm, -1):,.0f}",
                             fill=RED if rpm >= self.redline else TEXT)

        # Tapered needle: tip, one side of the hub, tail, other side of the hub.
        centre = DIAL_SIZE / 2
        tip_x, tip_y = self._dial_point(rpm, NEEDLE_LENGTH)
        tail_x, tail_y = self._dial_point(rpm, -NEEDLE_TAIL)
        along_x, along_y = (tip_x - centre) / NEEDLE_LENGTH, (tip_y - centre) / NEEDLE_LENGTH
        side_x, side_y = -along_y * NEEDLE_HALF_WIDTH, along_x * NEEDLE_HALF_WIDTH
        self.dial.coords(self.needle, tip_x, tip_y, centre + side_x, centre + side_y,
                         tail_x, tail_y, centre - side_x, centre - side_y)

        self._show_throttle()
        self._frames += 1
        if self._frames % 6 == 0:  # the plot and readouts need updating far less often than the needle
            self.tuning.refresh()
            self.gt7.refresh()
        self.root.after(16, self._refresh)


def main():
    root = tk.Tk()
    try:
        device, channels, description = pick_output()
        sample_rate = int(sd.query_devices(device, "output")["default_samplerate"])
        engine = EngineSim(sample_rate, channels)
        stream = sd.OutputStream(device=device, channels=channels, samplerate=sample_rate,
                                 dtype="float32", latency="low", callback=engine.callback)
    except sd.PortAudioError as error:
        root.withdraw()
        messagebox.showerror("LFA V10", f"Could not open an audio output:\n{error}")
        return

    ControlPanel(root, engine, description)
    with stream:
        root.mainloop()


if __name__ == "__main__":
    main()
