"""
Petoi Bittle controller stub.

Petoi serial protocol: ASCII tokens, 'k' + skill name calls a skill, e.g.
  kbalance  stand still (balanced)      kwkF  walk forward
  kwkL      walk left (curving)         kwkR  walk right (curving)
  kbk       walk backward               krest lie down / rest
  d         rest + power down servos
Default baud 115200. Docs: https://docs.petoi.com/apis/serial-protocol

Modes:
  dry     print commands only (default, safe, no robot needed)
  serial  USB cable or a paired Bluetooth dongle that shows up as a serial port
          (Mac: /dev/cu.usbserial-*, /dev/cu.Bittle*; Windows: COM3, COM5 ...)
  ble     BLE UART via `bleak` (UNTESTED: characteristic UUID may differ per dongle)
"""
import threading
import time


class BittleController:
    STOP = "kbalance"
    LEFT = "kwkL"
    RIGHT = "kwkR"
    BACK = "kbk"
    FORWARD = "kwkF"

    def __init__(self, mode="dry", port=None, baud=115200, step_time=1.2, cooldown=2.0,
                 ble_address=None, ble_char="6e400002-b5a3-f393-e0a9-e50e24dcca9e"):
        self.mode, self.port, self.baud = mode, port, baud
        self.step_time, self.cooldown = step_time, cooldown
        self.last_action_t = 0.0
        self.log = []      # (time, command) for benchmarking actuation latency
        self.ser = None
        self._timer = None
        if mode == "serial":
            import serial  # pyserial
            if port is None:
                port = self.guess_port()
            print(f"[Bittle] opening {port} @ {baud}")
            self.ser = serial.Serial(port, baud, timeout=0.1)
            time.sleep(2.5)   # board resets when the port opens
        elif mode == "ble":
            self._ble = _BleLink(ble_address, ble_char)

    @staticmethod
    def guess_port():
        from serial.tools import list_ports
        ports = list(list_ports.comports())
        for p in ports:
            d = (p.device + " " + (p.description or "")).lower()
            if any(k in d for k in ("usbserial", "ch340", "wch", "bittle", "cp210", "usbmodem")):
                return p.device
        if ports:
            return ports[0].device
        raise SystemExit("No serial port found. Plug in Bittle (USB adapter) or pass --port")

    # ----------------------------------------------------------------- low level
    def send(self, token):
        t = time.time()
        self.log.append((t, token))
        if self.mode == "dry":
            print(f"[Bittle dry-run] {token}")
        elif self.mode == "serial":
            self.ser.write((token + "\n").encode())
        elif self.mode == "ble":
            self._ble.write((token + "\n").encode())

    # ----------------------------------------------------------------- actions
    def stop(self):
        self.send(self.STOP)

    def _step(self, token):
        self.send(token)
        if self._timer:
            self._timer.cancel()
        self._timer = threading.Timer(self.step_time, self.stop)  # walk briefly, then stand
        self._timer.daemon = True
        self._timer.start()

    def step_left(self):
        self._step(self.LEFT)

    def step_right(self):
        self._step(self.RIGHT)

    def back_off(self):
        self._step(self.BACK)

    def react(self, detection):
        """Guide-dog policy: stop, then move AWAY from the side the threat comes from."""
        if not detection.danger:
            return None
        now = time.time()
        if now - self.last_action_t < self.cooldown:
            return None
        self.last_action_t = now
        d = detection.direction
        if d == "left":
            self.step_right(); return "step_right"
        if d == "right":
            self.step_left(); return "step_left"
        self.stop(); return "stop"     # head-on: freeze (safest for the person)

    def close(self):
        if self._timer:
            self._timer.cancel()
        if self.ser:
            self.ser.write(b"kbalance\n")
            self.ser.close()


class _BleLink:
    """Very small BLE writer using bleak in a background asyncio loop (untested on Bittle)."""

    def __init__(self, address, char_uuid):
        import asyncio
        from bleak import BleakClient, BleakScanner
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()

        async def connect():
            addr = address
            if addr is None:
                devs = await BleakScanner.discover(timeout=5)
                cands = [d for d in devs if d.name and ("bittle" in d.name.lower()
                                                        or "petoi" in d.name.lower())]
                if not cands:
                    raise SystemExit("No BLE device named Bittle/Petoi found")
                addr = cands[0].address
                print(f"[Bittle BLE] connecting to {cands[0].name} {addr}")
            c = BleakClient(addr)
            await c.connect()
            return c

        self.client = asyncio.run_coroutine_threadsafe(connect(), self.loop).result(20)
        self.char = char_uuid

    def write(self, data):
        import asyncio
        asyncio.run_coroutine_threadsafe(
            self.client.write_gatt_char(self.char, data, response=False), self.loop)
