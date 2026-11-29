# Hardware and game setup

| Part | Use |
| --- | --- |
| Nintendo Switch with HDMI output | Runs Pokémon Brilliant Diamond and accepts the Pico as a wired controller. |
| Raspberry Pi Pico 2 W with CircuitPython | Converts UART commands from the PC into USB gamepad reports for the Switch. |
| USB-C to serial module | Connects the PC to the Pico's UART. The vendored PC driver defaults to the original CH343 adapter's device link. |
| HDMI-to-USB capture dongle | Sends Switch video to the PC. Use `/dev/video0` if that is the dongle's video node on your PC. |
| USB 3 port or hub | Connects the capture dongle to the PC. |
| Linux home PC | Runs the edge process, reads HDMI frames, and sends controller reports over serial. |

## Wiring and Pico firmware

```text
Video      Switch HDMI out -> HDMI capture dongle -> USB 3 port/hub -> PC
Controls   PC USB -> USB-to-serial module -> Pico UART -> Pico USB -> Switch USB
```

On the UART side, connect the adapter's TX to Pico RX (`GP1`), adapter RX to Pico TX (`GP0`), and connect ground. The PC driver and firmware use 115200 baud. The Pico's USB port carries the controller reports to the Switch. [`pico/code.py`](../vendor/switch-shiny-hunt/pico/code.py) · [`control/controller.py`](../vendor/switch-shiny-hunt/switchbot/control/controller.py)

1. Install CircuitPython for the Pico 2 W. The repository does not pin a CircuitPython version. [`REPLICATE.md`](../REPLICATE.md#4-run-the-edge-on-real-hardware)
2. Connect the Pico to the PC and copy [`boot.py`](../vendor/switch-shiny-hunt/pico/boot.py) and [`code.py`](../vendor/switch-shiny-hunt/pico/code.py) from `vendor/switch-shiny-hunt/pico/` to the root of the `CIRCUITPY` drive. If the firmware already hides the drive, connect `GP2` to ground before powering the Pico to keep the drive and console available.
3. Remove the maintenance jumper and power up the Pico on the Switch's USB connection. In this mode, `boot.py` presents a HORIPAD S gamepad and disables the drive, USB serial console, and MIDI. The separate UART connection still carries the PC's commands. [`pico/boot.py`](../vendor/switch-shiny-hunt/pico/boot.py) · [`pico/code.py`](../vendor/switch-shiny-hunt/pico/code.py)

## Find the Linux devices

```sh
ls -l /dev/serial/by-id/
ls /dev/video*
```

**Serial.** Find the adapter's stable link under `/dev/serial/by-id/` and export it as `SWITCH_SERIAL_PORT` (the default is the original CH343 adapter). Use the by-id link, not `/dev/ttyACMn`: the number moves across replugs and `ttyACM0` is the Pico's own console. The live CLI calls `SwitchController(source="hunt")` and has no serial port flag. [`control/controller.py`](../vendor/switch-shiny-hunt/switchbot/control/controller.py) · [`edge/live.py`](../edge/live.py)

**Video.** The driver scans `/sys/class/video4linux` for the node name and index. `choose_video_dev` offers index-0 nodes that can deliver frames and filters out UVC metadata nodes. It takes the sole candidate automatically or asks you to choose from a numbered list. Pass `--video-dev 0` to open `/dev/video0` directly if that is the correct node. [`capture/vision.py`](../vendor/switch-shiny-hunt/switchbot/capture/vision.py) · [`edge/live.py`](../edge/live.py)

## Set up the encounter

Start Pokémon Brilliant Diamond in the Old Chateau with Gastly encounters available. Leave the character in the overworld where it can walk left and right. The entry point targets `bdsp_gastly` and loads the left/right loop from `buttons.csv`. The game profile defines the screen regions for the battle menu, the Run highlight, and the dialogue box. The live walker uses those cues for fleeing. [`REPLICATE.md`](../REPLICATE.md#4-run-the-edge-on-real-hardware) · [`edge/live.py`](../edge/live.py) · [`games/bdsp.json`](../vendor/switch-shiny-hunt/games/bdsp.json) · [`targets/bdsp_gastly/`](../vendor/switch-shiny-hunt/targets/bdsp_gastly/)

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Capture fails with `uvcvideo` error `-71` | In the reported setup, moving the USB 2 dongle to a USB 3 port or hub fixed the failure. The checkout has no kernel log for this incident. If capture still fails, confirm the selected node provides video and check for `capture read failed during warm-up` or `capture did not settle`. [`edge/live.py`](../edge/live.py) |
| The walk does not start | Check the serial module's device link, the Pico's USB controller connection, and the selected video input. The PC opens the serial device and waits for capture to settle before running the walker. If `walking started` is followed by `fleeing current battle`, the controller is still handling a battle. [`edge/live.py`](../edge/live.py) · [`edge/walk.py`](../edge/walk.py) |
| Fleeing opens the wrong menu or stalls | The timed `flee.csv` macro could open the Items page. The live code reads the menu instead. A missed menu on the first attempt, an unconfirmed Run highlight, or an exhausted escape retry makes the walker stop before moving. Look for the `flee:` lines to see which cue failed and inspect the game before proceeding. [`methods/menu_flee.py`](../vendor/switch-shiny-hunt/switchbot/methods/menu_flee.py) · [`edge/walk.py`](../edge/walk.py) |

See [Home PC and relay](local.md) for launch commands and logs.
