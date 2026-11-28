"""Live LFA V10 engine sound with a small control panel.

Run:   python src/engine_ui.py
Keys:  I = ignition, Space = full blip, 1 / 2 / 3 = light / medium / full blip,
       Up / Down = throttle
"""
import math
import queue
import random
import tkinter as tk
from tkinter import messagebox

import numpy as np
import sounddevice as sd

from sound import EngineVoice, find_realtek_7_1_device

IDLE_RPM = 1000.0
REDLINE_RPM = 9000.0
CRANK_RPM = 250.0
CRANK_TIME = 0.7      # seconds on the starter before the engine catches
MAX_DECEL = 6000.0    # rpm/s the engine sheds with the throttle closed
RPM_SMOOTHING = 0.12  # seconds; rounds off the approach to the target rpm
IDLE_LOAD = 0.3       # throttle the idle controller holds open to keep the engine turning over
IDLE_WANDER_RPM = 25.0  # how far the idle speed drifts about, so it is never a fixed pitch
IDLE_WANDER_SECONDS = 0.5

# Button label, throttle opening (0..1), hold time in seconds
BLIPS = (("Light", 0.3, 0.10), ("Medium", 0.6, 0.16), ("Full", 1.0, 0.25))


class EngineSim:
    """Real-time counterpart of the sweep in sound.py.

    The UI thread writes `throttle`, `ignition` and `muted`, calls `blip()` and
    reads `rpm`. Everything else belongs to the audio callback.
    """

    def __init__(self, sample_rate, channels=8, paired_gain_trim=1.0):
        self.sample_rate = sample_rate
        self.throttle = 0.0    # 0..1
        self.ignition = False
        self.muted = False     # fades to silence within one block; set before closing the stream
        self.rpm = 0.0

        self._voice = EngineVoice(sample_rate, channels, paired_gain_trim)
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

        wave = self._voice.render(theta, rpm, load)
        outdata[:] = np.clip(wave * gain[:, None], -0.98, 0.98)

    def _advance(self, dt):
        """Move engine speed and loudness forward by dt seconds."""
        while not self._blips.empty():
            self._blip_amount, self._blip_left = self._blips.get_nowait()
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
                         + throttle * (REDLINE_RPM - IDLE_RPM), REDLINE_RPM)
            max_accel = 4000.0 + 12000.0 * throttle
            self._run_time += dt

        rate = (target - self.rpm) / RPM_SMOOTHING
        rpm = self.rpm + min(max(rate, -MAX_DECEL), max_accel) * dt
        if not self.ignition and rpm < 20.0:
            rpm = 0.0
        self.rpm = rpm

        # Near idle speed the idle controller holds the throttle open a little, so an
        # idling engine fires harder than one coasting down with the throttle shut.
        idle_load = 0.0
        if self.ignition:
            idle_load = IDLE_LOAD * min(max((IDLE_RPM + 400.0 - rpm) / 400.0, 0.0), 1.0)
        self._load += (max(throttle, idle_load) - self._load) * (1.0 - math.exp(-dt / 0.05))
        # Fade out below 200 rpm so the engine stops without a click.
        self._gain = 0.0 if self.muted else (0.5 + 0.5 * self._load) * min(rpm / 200.0, 1.0)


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
FONT = "Segoe UI"
PANEL_WIDTH = 440
THROTTLE_WIDTH, THROTTLE_HEIGHT = 64, 220

REDZONE_RPM = 8000.0  # where the dial markings turn red
DIAL_SIZE = 300
DIAL_START, DIAL_SWEEP = 225.0, 270.0  # needle angle at 0 rpm; degrees swept clockwise to redline
TICK_RADIUS = 132     # outer end of the tick marks
NEEDLE_LENGTH, NEEDLE_TAIL, NEEDLE_HALF_WIDTH = 112, 22, 4
IGNITION_SIZE = 128


def circle_box(centre, radius):
    """Bounding box of a circle, in the form Canvas ovals and arcs are given."""
    return centre - radius, centre - radius, centre + radius, centre + radius


class ControlPanel:
    def __init__(self, root, engine, output_description):
        self.root = root
        self.engine = engine
        root.title("LFA V10")
        root.configure(bg=BG, padx=24, pady=18)
        root.resizable(False, False)

        self.dial = tk.Canvas(root, width=DIAL_SIZE, height=DIAL_SIZE, bg=BG,
                              highlightthickness=0)
        self.dial.grid(row=0, column=0, columnspan=2, pady=(0, 18))
        self._draw_dial()

        throttle_box = tk.Frame(root, bg=BG)
        throttle_box.grid(row=1, column=0, sticky="n", padx=(0, 28))
        self._caption(throttle_box, "THROTTLE").pack()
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

        buttons = tk.Frame(root, bg=BG)
        buttons.grid(row=1, column=1, sticky="n")
        self.ignition = self._draw_ignition(buttons)
        self.ignition.pack(pady=(10, 22))
        self._show_ignition()

        self._caption(buttons, "BLIP").pack()
        blip_row = tk.Frame(buttons, bg=BG)
        blip_row.pack(pady=(6, 0))
        for label, amount, duration in BLIPS:
            self._button(blip_row, label, lambda a=amount, d=duration: engine.blip(a, d),
                         font=(FONT, 11), width=7, height=2).pack(side="left", padx=3)

        self._caption(root, "I  ignition      Space / 1 / 2 / 3  blip      Up / Down  throttle"
                      ).grid(row=2, column=0, columnspan=2, pady=(20, 0))
        tk.Label(root, text=output_description, font=(FONT, 9), bg=BG, fg=MUTED,
                 justify="left", wraplength=PANEL_WIDTH).grid(
                     row=3, column=0, columnspan=2, sticky="w", pady=(12, 0))

        for key in ("i", "I"):
            root.bind(key, lambda event: self.toggle_ignition())
        root.bind("<space>", lambda event: engine.blip(*BLIPS[-1][1:]))
        for key, (_, amount, duration) in zip("123", BLIPS):
            root.bind(key, lambda event, a=amount, d=duration: engine.blip(a, d))
        root.bind("<Up>", lambda event: self.set_throttle(engine.throttle + 0.1))
        root.bind("<Down>", lambda event: self.set_throttle(engine.throttle - 0.1))
        root.protocol("WM_DELETE_WINDOW", self._close)

        self._refresh()

    @staticmethod
    def _caption(parent, text):
        return tk.Label(parent, text=text, font=(FONT, 9), bg=BG, fg=MUTED)

    @staticmethod
    def _button(parent, text, command, **options):
        # takefocus=0 keeps Space from also pressing whichever button was tabbed to.
        return tk.Button(parent, text=text, command=command, bg=PANEL, fg=TEXT,
                         activebackground=AMBER, activeforeground=BG, relief="flat",
                         bd=0, cursor="hand2", takefocus=0, **options)

    @staticmethod
    def _dial_point(rpm, radius):
        """Canvas position `radius` pixels from the hub, in the direction the needle points at `rpm`."""
        angle = math.radians(DIAL_START - DIAL_SWEEP * rpm / REDLINE_RPM)
        centre = DIAL_SIZE / 2
        return centre + radius * math.cos(angle), centre - radius * math.sin(angle)

    def _draw_dial(self):
        dial, centre = self.dial, DIAL_SIZE / 2
        dial.create_oval(circle_box(centre, centre - 4), fill=DIAL_FACE, outline=DIAL_BEZEL,
                         width=3)

        # Scale arc with a red band from the red zone up to the redline. Canvas arcs
        # run anticlockwise, so both start from the redline end of the scale.
        scale_end = DIAL_START - DIAL_SWEEP
        dial.create_arc(circle_box(centre, TICK_RADIUS), start=scale_end, extent=DIAL_SWEEP,
                        style="arc", outline=MUTED, width=2)
        dial.create_arc(circle_box(centre, TICK_RADIUS - 3), start=scale_end,
                        extent=DIAL_SWEEP * (REDLINE_RPM - REDZONE_RPM) / REDLINE_RPM,
                        style="arc", outline=RED, width=7)

        for rpm in range(0, int(REDLINE_RPM) + 1, 500):
            major = rpm % 1000 == 0
            colour = RED if rpm >= REDZONE_RPM else TEXT if major else MUTED
            dial.create_line(*self._dial_point(rpm, TICK_RADIUS - (16 if major else 8)),
                             *self._dial_point(rpm, TICK_RADIUS),
                             fill=colour, width=3 if major else 1)
            if major:
                dial.create_text(*self._dial_point(rpm, TICK_RADIUS - 34), text=str(rpm // 1000),
                                 fill=colour, font=(FONT, 15, "bold"))

        dial.create_text(centre, centre - 50, text="x1000 r/min", fill=MUTED, font=(FONT, 9))
        self.readout = dial.create_text(centre, centre + 98, fill=TEXT,
                                        font=("Consolas", 22, "bold"))
        self.needle = dial.create_polygon(0, 0, 0, 0, 0, 0, 0, 0, fill=AMBER)
        dial.create_oval(circle_box(centre, 12), fill=PANEL, outline=DIAL_BEZEL, width=2)

    def _draw_ignition(self, parent):
        """Round engine start/stop button. The ring around its face lights while the ignition is on."""
        centre = IGNITION_SIZE / 2
        button = tk.Canvas(parent, width=IGNITION_SIZE, height=IGNITION_SIZE, bg=BG,
                           highlightthickness=0)
        # Everything tagged "button" is clickable, so the canvas corners are not.
        button.create_oval(circle_box(centre, centre - 2), fill=DIAL_BEZEL, outline=CHROME,
                           width=2, tags="button")
        self.ignition_ring = button.create_oval(circle_box(centre, centre - 9), width=0,
                                                tags="button")
        self.ignition_face = button.create_oval(circle_box(centre, centre - 15), width=0,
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
        value = min(max(value, 0.0), 1.0)
        self.engine.throttle = value
        self.throttle.coords(self.throttle_fill, 0, THROTTLE_HEIGHT * (1.0 - value),
                             THROTTLE_WIDTH, THROTTLE_HEIGHT)
        self.throttle_text.config(text=f"{value:.0%}")

    def toggle_ignition(self):
        self.engine.ignition = not self.engine.ignition
        self._show_ignition()

    def _close(self):
        # Let the engine fade out before the stream stops, so quitting mid-rev does not click.
        self.engine.muted = True
        self.root.after(120, self.root.destroy)

    def _show_ignition(self):
        on = self.engine.ignition
        self.ignition.itemconfig(self.ignition_ring, fill=AMBER if on else DIAL_FACE)
        self.ignition.itemconfig(self.ignition_face, fill=RED if on else RED_UNLIT)

    def _refresh(self):
        rpm = min(self.engine.rpm, REDLINE_RPM)
        self.dial.itemconfig(self.readout, text=f"{round(rpm, -1):,.0f}",
                             fill=RED if rpm >= REDZONE_RPM else TEXT)

        # Tapered needle: tip, one side of the hub, tail, other side of the hub.
        centre = DIAL_SIZE / 2
        tip_x, tip_y = self._dial_point(rpm, NEEDLE_LENGTH)
        tail_x, tail_y = self._dial_point(rpm, -NEEDLE_TAIL)
        along_x, along_y = (tip_x - centre) / NEEDLE_LENGTH, (tip_y - centre) / NEEDLE_LENGTH
        side_x, side_y = -along_y * NEEDLE_HALF_WIDTH, along_x * NEEDLE_HALF_WIDTH
        self.dial.coords(self.needle, tip_x, tip_y, centre + side_x, centre + side_y,
                         tail_x, tail_y, centre - side_x, centre - side_y)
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
