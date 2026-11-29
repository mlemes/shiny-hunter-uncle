import time

import board
import busio
import usb_hid

# UART0: TX=GP0, RX=GP1
uart = busio.UART(board.GP0, board.GP1, baudrate=115200, timeout=0.01)

gamepad = usb_hid.devices[0]

NEUTRAL = bytes([0x00, 0x00, 0x08, 0x80, 0x80, 0x80, 0x80, 0x00])


def send(report):
    """Send one 8-byte HID report, retrying an OSError("USB busy") for up to ~1 s.

    Gives up silently (and drops that report) after 100 attempts of 10 ms.
    """
    # send_report raises OSError("USB busy") until the host has finished
    # setting up the HID endpoint; at power-up that race crashed code.py
    # before it reached the read loop. Retry for up to ~1 s.
    for _ in range(100):
        try:
            gamepad.send_report(report)
            return
        except OSError:
            time.sleep(0.01)


send(NEUTRAL)

# Frame from PC: 0xAA 0x55 header + 8 report bytes = 10 bytes
buf = bytearray()
while True:
    data = uart.read(64)
    if not data:
        continue
    buf.extend(data)
    while len(buf) >= 10:
        if buf[0] == 0xAA and buf[1] == 0x55:
            send(bytes(buf[2:10]))
            buf = buf[10:]
        else:
            buf = buf[1:]  # resynchronize
