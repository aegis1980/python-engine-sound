"""Gran Turismo 7 telemetry from a PlayStation on the same network.

GT7 streams the state of the player's car over UDP, in what the community calls
the Simulator Interface. Send a one-byte heartbeat to the console on port 33739
and it sends about 60 encrypted packets a second to the sender on port 33740,
for as long as the heartbeat keeps coming.

Polyphony Digital does not document this. The layout and encryption follow the
community reverse engineering in Nenkai/PDTools (PDTools.SimulatorInterface)
and MacManley/gt7-udp.
"""
import json
import socket
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from Crypto.Cipher import Salsa20

HEARTBEAT_PORT = 33739   # the console listens for the heartbeat here
TELEMETRY_PORT = 33740   # and sends telemetry to this port on the heartbeat's sender
BIND_ADDRESS = "0.0.0.0"  # receive on every network adapter
HEARTBEAT = b"A"         # asks for the original 296-byte packet, which every GT7 version sends
HEARTBEAT_SECONDS = 1.5  # the console stops sending if the heartbeat stops
STALE_SECONDS = 1.0      # telemetry older than this counts as lost

KEY = b"Simulator Interface Packet GT7 ver 0.0"[:32]  # Salsa20 takes the first 32 bytes
NONCE_XOR = 0xDEADBEAF   # for heartbeat "A" packets; note it is not 0xDEADBEEF
MAGIC = 0x47375330       # first 4 bytes of every decrypted GT7 packet
PACKET_SIZE = 0x128      # 296 bytes

# Bits of the flags field
ON_TRACK, PAUSED, LOADING, IN_GEAR, HAS_TURBO, REV_LIMITER = (1 << bit for bit in range(6))

SETTINGS_FILE = Path(__file__).with_name("gt7.json")  # remembers the console's address


def decrypt(packet):
    """The decrypted packet, or None if it is not GT7 telemetry."""
    if len(packet) < PACKET_SIZE:
        return None
    # The nonce is built from 4 bytes the console leaves unencrypted at 0x40.
    seed = bytes(packet[0x40:0x44])
    nonce = (int.from_bytes(seed, "little") ^ NONCE_XOR).to_bytes(4, "little") + seed
    plain = Salsa20.new(key=KEY, nonce=nonce).decrypt(bytes(packet[:PACKET_SIZE]))
    if int.from_bytes(plain[:4], "little") != MAGIC:
        return None
    return plain


@dataclass(frozen=True)
class Telemetry:
    """The fields of one packet that this app uses."""
    received_at: float   # time.monotonic() when it arrived
    packet_id: int
    rpm: float
    speed_kmh: float
    throttle: float      # 0..1
    brake: float         # 0..1
    gear: int            # 0 is reverse
    suggested_gear: int  # 15 when the game suggests none
    flags: int

    @property
    def driving(self):
        """True while the car is on track and the game is neither paused nor loading."""
        return bool(self.flags & ON_TRACK) and not self.flags & (PAUSED | LOADING)


def parse(plain, received_at):
    """Read a decrypted packet."""
    (rpm,) = struct.unpack_from("<f", plain, 0x3C)
    (speed,) = struct.unpack_from("<f", plain, 0x4C)  # metres per second
    (packet_id,) = struct.unpack_from("<i", plain, 0x70)
    flags, gears, throttle, brake = struct.unpack_from("<HBBB", plain, 0x8E)
    return Telemetry(received_at, packet_id, rpm, speed * 3.6, throttle / 255.0, brake / 255.0,
                     gears & 0x0F, gears >> 4, flags)


def broadcast_addresses():
    """Where to send the heartbeat when the console's address is not known."""
    addresses = {"255.255.255.255"}
    try:
        for *_, (ip, _port) in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            if not ip.startswith("127."):
                # Assumes the usual home network, where only the last number differs.
                addresses.add(ip.rsplit(".", 1)[0] + ".255")
    except OSError:
        pass
    return sorted(addresses)


def load_console():
    """The console address saved last time, or an empty string."""
    try:
        return str(json.loads(SETTINGS_FILE.read_text()).get("console", ""))
    except (OSError, ValueError, AttributeError):
        return ""


def save_console(address):
    SETTINGS_FILE.write_text(json.dumps({"console": address}, indent=2) + "\n")


class GT7Client:
    """Keeps GT7 sending telemetry and holds the latest packet.

    start() opens the port and runs a background thread; stop() ends it. Other
    threads read `telemetry`, `console`, `searching` and `packet_rate`.

    console: the PlayStation's IP address or host name. Leave it out to search
             the local network by broadcasting the heartbeat.
    """

    def __init__(self, console=None):
        self.console = console or None
        self.searching = self.console is None
        self.telemetry = None
        self.packet_rate = 0.0
        self._socket = None
        self._thread = None
        self._stopping = False

    def start(self):
        """Raises OSError if the address cannot be resolved or the port is taken."""
        if self.console is not None:
            self.console = socket.gethostbyname(self.console)
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            sock.bind((BIND_ADDRESS, TELEMETRY_PORT))
        except OSError:
            sock.close()
            raise
        sock.settimeout(0.2)
        self._socket = sock
        self._thread = threading.Thread(target=self._run, name="GT7 telemetry", daemon=True)
        self._thread.start()

    def stop(self):
        self._stopping = True
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._socket is not None:
            self._socket.close()

    def live(self):
        """The latest telemetry, or None if nothing has arrived for STALE_SECONDS."""
        telemetry = self.telemetry
        if telemetry is None or time.monotonic() - telemetry.received_at > STALE_SECONDS:
            return None
        return telemetry

    def engine_input(self):
        """(rpm, throttle 0..1) for the engine sound, or None while GT7 is not sending.

        In menus, paused or loading, the engine is stopped.
        """
        telemetry = self.live()
        if telemetry is None:
            return None
        if not telemetry.driving:
            return 0.0, 0.0
        return telemetry.rpm, telemetry.throttle

    def _send_heartbeat(self, targets):
        for target in targets:
            try:
                self._socket.sendto(HEARTBEAT, (target, HEARTBEAT_PORT))
            except OSError:
                pass  # e.g. no network yet; the next heartbeat tries again

    def _run(self):
        broadcasts = broadcast_addresses()
        next_heartbeat = 0.0
        window_start, window_packets = time.monotonic(), 0
        while not self._stopping:
            now = time.monotonic()
            if now >= next_heartbeat:
                self._send_heartbeat([self.console] if self.console else broadcasts)
                next_heartbeat = now + HEARTBEAT_SECONDS
            if now - window_start >= 1.0:
                self.packet_rate = window_packets / (now - window_start)
                window_start, window_packets = now, 0

            try:
                packet, (host, _port) = self._socket.recvfrom(1024)
            except (socket.timeout, ConnectionResetError):
                # Windows reports an earlier heartbeat that nothing received as a reset.
                continue
            except OSError:
                break  # the socket was closed
            if self.console is not None and host != self.console:
                continue
            plain = decrypt(packet)
            if plain is None:
                continue
            self.console = host  # when searching, the first console to answer is the one
            self.telemetry = parse(plain, time.monotonic())
            window_packets += 1
