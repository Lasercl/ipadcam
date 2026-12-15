# iPadCam

Use your iPad (or iPhone) as a **USB webcam** on Windows, for free. You don't need a Mac, Wi-Fi or a paid Apple account.

```
iPad camera ──USB cable──▶ run.bat on Windows ──▶ "OBS Virtual Camera" ──▶ Zoom / Meet / Teams / OBS
```

- **iPad app** (`ios/`): captures the camera, encodes JPEG and serves it on port 5000.
- **Windows receiver** (`desktop/`): reads the frames over USB and sends them to the OBS Virtual Camera.

---

## 1. One-time setup (Windows)

Install these four free programs:

| Program | Why | Where |
|---|---|---|
| **Apple Devices** (or iTunes) | USB driver for the iPad | Microsoft Store → search "Apple Devices" |
| **OBS Studio** | Provides the "OBS Virtual Camera" device. Install it only. You don't need to open it. | https://obsproject.com |
| **Python 3.10 or newer** | Runs the receiver. Tick **"Add python.exe to PATH"** during setup. | https://www.python.org/downloads/ |
| **Sideloadly** | Installs the app on the iPad with your free Apple ID | https://sideloadly.io |

Open **Apple Devices** once with the iPad plugged in. On the iPad, tap **Trust** and enter your passcode.

## 2. Get the app file (IPA)

The app is built automatically by GitHub Actions. There is nothing to compile on your PC.

1. Open this repository on GitHub → **Actions** tab → **Build iOS IPA**.
2. Open the latest run that has a green ✔. If there is none, click **Run workflow**.
3. At the bottom, under **Artifacts**, download **IPadCam-ipa**.
4. Unzip it. You get `IPadCam.ipa`.

## 3. Put the app on the iPad (sideloading)

1. Connect the iPad with the USB cable and unlock it.
2. Open **Sideloadly**. Drag `IPadCam.ipa` into it, check that your iPad is selected, enter your **Apple ID** email, and click **Start**. Sign in when it asks.
3. On the iPad, go to **Settings → General → VPN & Device Management**, tap your Apple ID and tap **Trust**.
4. If iPadOS asks for **Developer Mode**, go to **Settings → Privacy & Security → Developer Mode**, turn it on, and restart the iPad.
5. Open **iPadCam** and allow camera access.

## 4. Daily use

1. Plug in the iPad and open **iPadCam**. It says *"Waiting for laptop…"*.
2. On Windows, double-click **`desktop\run.bat`**. The first run installs everything, which takes a few minutes.
3. The iPad now says **Connected** and shows the fps.
4. In Zoom / Meet / Teams, pick **"OBS Virtual Camera"** as your camera.

Hold the iPad in **landscape**. Use the buttons on the iPad to:
- **Front / Back**: switch cameras.
- **Rotate 180°**: use this if the picture is upside down.
- **Dim screen**: saves battery. Tap the screen to wake it.

Keep iPadCam in the foreground. iPadOS pauses the camera when you switch apps.

### Receiver options

Pass these to `run.bat` (or to `python receiver.py`):

```
run.bat --preview               show a preview window with fps (press q to close)
run.bat --camera front          start with the front camera
run.bat --mirror                flip the picture left/right
run.bat --width 1920 --height 1080 --fps 30
run.bat --quality 0.8           JPEG quality (higher = sharper, more data)
run.bat --transport tcp         connect to 127.0.0.1:5000 instead of USB (see below)
run.bat --udid <id>             choose an iPad when several are plugged in
```

## 5. Every 7 days

A free Apple ID signs apps for **7 days**. When iPadCam stops opening, repeat **step 3** with the same `IPadCam.ipa`. You don't need a new build.

## 6. Troubleshooting

| Problem | Fix |
|---|---|
| `No iPad found over USB` | Unlock the iPad and tap **Trust**. Try another cable or port. Make sure **Apple Devices** (or iTunes) is installed. |
| `Cannot reach the Apple Mobile Device Service` | Install **Apple Devices** from the Microsoft Store and open it once. |
| `iPad found but port 5000 refused the connection` | Open **iPadCam** on the iPad and keep it in the foreground. |
| `Could not start the virtual camera` | Install **OBS Studio**. If OBS is open, click **Stop Virtual Camera** in OBS. |
| Camera not listed in Zoom / Meet | Start `run.bat` **before** Zoom, or restart Zoom. In the browser (Meet), reload the page. |
| Black frame or "Waiting for iPad…" picture | The iPad app is closed, in the background, or the screen locked. Open iPadCam again. The receiver reconnects by itself. |
| Picture upside down | Tap **Rotate 180°** on the iPad. |
| App won't open / "Unable to verify app" | The 7-day signature expired. Sideload again (step 5). |
| Low fps | Run `run.bat --preview` to see the incoming fps. Try `--quality 0.5` or `--width 960 --height 540`. Use a USB 3 port or cable if you have one. Older iPads encode more slowly. |

**Fallback if USB mode fails**: in one window run
`desktop\.venv\Scripts\pymobiledevice3 usbmux forward 5000 5000`, then run `run.bat --transport tcp`.

---

## For developers

### Test without an iPad

```
cd desktop
.venv\Scripts\python fake_sender.py                 # test pattern on 127.0.0.1:5000
.venv\Scripts\python fake_sender.py --source webcam # or your laptop webcam
.venv\Scripts\python receiver.py --transport tcp --preview
```

### Wire protocol (v1)

The iPad is a TCP server on port 5000. It accepts one client at a time, and a new client replaces the old one.

- **Device → laptop**: each frame is `"IPCM"` + `uint32 big-endian length` + JPEG bytes. The maximum frame size is 4 MB.
- **Laptop → device**: one JSON object per line, for example
  `{"cmd":"config","camera":"front","width":1280,"height":720,"fps":30,"quality":0.7}`

The iPad drops a new frame if the previous one is still being sent, so latency stays low.

### Building iOS

There is no Mac in this setup. GitHub Actions (`.github/workflows/build-ios.yml`) runs XcodeGen on `ios/project.yml`, builds an unsigned Release `.app`, and zips it into `IPadCam.ipa`. The generated `.xcodeproj` is not committed.
