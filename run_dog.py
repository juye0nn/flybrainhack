"""Run the fly navigator on the real Bittle, any OS. Finds the dog's USB port by itself.

  python run_dog.py --auto --cam 0 --target red   # MISSION: remember home, scan, walk to the
                                          # red-strapped bottle, walk back home (no key presses)
  python run_dog.py                       # dog on USB + Petoi AI vision module (default)
  python run_dog.py --cam http://<xiao-ip>/capture   # dog on USB + XIAO camera instead
  python run_dog.py --ble                 # dog over Bluetooth + vision module
  python run_dog.py --dry-run             # no hardware: simulated dog
  python run_dog.py --port COM5 ...       # pick the port yourself
Any other option is passed on to `python -m homing.live` (e.g. --classes 1,2,3 --flip --gif).
Keys: h = remember home, l = landmark then home, v = what the eye sees, g = go home, q = quit.
"""
import glob
import subprocess
import sys

PATTERNS = ["/dev/cu.usbmodem*", "/dev/cu.wchusbserial*", "/dev/cu.usbserial*", "/dev/cu.SLAB*",
            "/dev/ttyUSB*", "/dev/ttyACM*"]


def find_ports():
    ports = []
    if sys.platform.startswith(("darwin", "linux")):
        for p in PATTERNS:
            ports += sorted(glob.glob(p))
    try:
        from serial.tools import list_ports
        for p in list_ports.comports():
            if p.device not in ports and (sys.platform.startswith("win") or "Bluetooth" not in p.device):
                if sys.platform.startswith("win") or any(k in p.device for k in ("usb", "USB", "ACM", "SLAB")):
                    ports.append(p.device)
    except Exception:
        pass
    return ports


def main():
    args = sys.argv[1:]
    if "--auto" in args:                 # whole mission without key presses
        args = [a for a in args if a != "--auto"] + ["--script", "hl"]
    cmd = [sys.executable, "-m", "homing.live"]
    hw = not any(a in args for a in ("--dry-run", "--mock", "--ble"))
    if hw and "--port" not in args:
        ports = find_ports()
        if not ports:
            sys.exit("No dog found on USB. Plug in the USB cable, switch the dog on, or use --ble / --dry-run.")
        print("dog port:", ports[0], "(others: %s)" % ", ".join(ports[1:]) if len(ports) > 1 else "")
        cmd += ["--port", ports[0]]
    if "--cam" not in args and "--eye" not in args and "--dry-run" not in args:
        cmd += ["--eye", "module"]
    sys.exit(subprocess.call(cmd + args))


if __name__ == "__main__":
    main()
