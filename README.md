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
run.bat --fps 60                smoother motion (the iPad picks a 60 fps camera mode)
run.bat --quality 0.8           JPEG quality (higher = sharper, more data)
run.bat --transport tcp         connect to 127.0.0.1:5000 instead of USB (see below)
run.bat --udid <id>             choose an iPad when several are plugged in
```

### Live filters (for streaming)

The receiver can apply filters before the picture reaches Zoom, OBS, TikTok Live Studio and similar apps. Start with a preset:

```
run.bat --filter beauty
run.bat --filter cinematic --zoom 1.5
```

| # | Preset | Look |
|---|---|---|
| 0 | `none` | No filter (default) |
| 1 | `natural` | Slight contrast, colour and sharpness boost |
| 2 | `beauty` | Skin smoothing, a bit brighter and warmer |
| 3 | `bright` | For dark rooms |
| 4 | `vivid` | Strong colours |
| 5 | `warm` | Orange/golden tone |
| 6 | `cool` | Blue tone |
| 7 | `cinematic` | Contrast, muted colours, dark corners |
| 8 | `vintage` | Sepia, faded, dark corners |
| 9 | `mono` | Black and white |

**Change filters live** while streaming: click the `run.bat` console window (or the `--preview` window) and press:

| Key | Action |
|---|---|
| `f` / `g` | Next / previous preset |
| `0`–`9` | Pick a preset by number (`0` = off) |
| `b` / `n` | Darker / brighter |
| `a` / `d` | Cooler / warmer |
| `[` / `]` | Less / more skin smoothing |
| `-` / `=` | Zoom out / in |
| `m` | Mirror on/off |
| `h` | Show help |
| `q` | Quit |

Every preset runs in about 13 ms per frame at 720p or less, so 30 fps is kept.

### Fun & AI effects

Effects come **before** the colour filter, so you can combine them (for example `--effect bg-blur --filter beauty`). Everything runs **on your laptop**: no cloud, no account. The AI models download once, the first time you pick an effect (0.2–7 MB each, into `desktop\models\`).

```
run.bat --effect cartoon
run.bat --effect bg-replace --background C:\path\to\beach.jpg
run.bat --list-effects
```

| Effect | What it does |
|---|---|
| `cartoon`, `sketch`, `pixel` | Comic, pencil drawing, 8-bit pixel art |
| `thermal`, `nightvision` | Thermal camera, night-vision goggles |
| `glitch`, `neon-edges` | Glitchy RGB split, glowing rainbow outlines |
| `bg-blur` | **AI**: blurs the room behind you |
| `bg-colorpop` | **AI**: you stay in colour, the room goes black & white |
| `bg-replace` | **AI**: new background (your image with `--background`, or a built-in studio look) |
| `neon-aura` | **AI**: a colour-changing glow around your body |
| `invisible` | **AI**: you vanish! Press `c`, step out of view for 3 seconds, then walk back in |
| `ghost` | **AI**: like `invisible`, but you stay faintly see-through |
| `big-eyes`, `shades` | **AI face**: huge cartoon eyes, cool sunglasses |
| `face-pixel` | **AI face**: pixelates faces (privacy) |
| `supervillain` | **AI hero**: steel battle mask with glowing red eyes, plus green lightning around your body |
| `iron-mask` | **AI hero**: just the steel mask (it turns with your head) |
| `laser-eyes` | **AI hero**: glowing laser eyes with lens flares |
| `cyber-visor` | **AI hero**: glowing cyber visor with a scanning HUD |
| `hero-mask` | **AI hero**: red vigilante eye mask |
| `power-aura` | **AI hero**: crackling blue lightning around your body |
| `outfit` | **AI**: changes the colour of the clothes you're wearing. Wrinkles, shadows, zips and prints stay real, and skin, face and hair are untouched. Press `k` to change colour |
| `hooded-cloak` | **AI**: your real clothes are dyed into a robe and a hood goes over your head. Green by default; `--cloak-color green\|white\|gold\|black\|purple\|red\|blue`, or press `k` live |

`outfit` and `hooded-cloak` use a clothes-recognition AI (MediaPipe multi-class segmenter, about 16 MB, run with `ai-edge-litert`). The AI runs in the background. Between its updates, **optical flow** tracks how you move every frame, so the colour and the hood stay stuck to you while you move. Face detection for the hood also runs in the background. Each AI run also learns *which colours* are your clothes and which are skin or background, and that is checked on every frame. A hand waved in front of your shirt stays skin-coloured, and a fast-moving sleeve keeps its new colour. This works best when your clothes are a different colour from your skin. Beige, orange or brown clothes fall back to AI + optical flow only. Without it, `hooded-cloak` falls back to drawing plain cloth over the whole body.
| `art-mosaic`, `art-candy`, `art-udnie`, `art-rain-princess`, `art-pointilism` | **AI painting**: turns the video into a painting. The painting updates about 5–8 times per second; the stream itself stays at 30 fps. |

#### 3D face tracking

The face effects use a **3D face mesh** with 478 points, from the MediaPipe Face Landmarker (Apache-2.0). It's the same kind of tracking video-call AR effects use, and it runs on every frame in about 5 ms. Masks such as `iron-mask`, `hero-mask`, `shades`, `cyber-visor`, `custom-mask`, the `hooded-cloak` hood and `supervillain` are wrapped onto the mesh, so they bend when you turn or tilt your head and move with your mouth. `laser-eyes` and `big-eyes` follow your irises. **`dragon-breath`** breathes fire when you open your mouth wide. The model (about 3.7 MB) downloads on first use. `data/canonical_face.npz` is MediaPipe's canonical face model (Apache-2.0).

#### ⚡ Zeus lightning (`--zeus` or press `z`)

Make a **finger gun** 👉 **with your thumb folded**: index finger straight, the other fingers and the thumb folded. Lightning gathers at your fingertip, and it grows bigger and wilder the longer you charge (full power after about 1.2 s). **Lift your thumb** and the bolt shoots out where your finger points. A longer charge gives a thicker bolt, a bigger explosion and a stronger shake. To shoot again, fold your thumb to recharge, then lift it.

The hand is read in **3D** (real finger shape in centimetres, not just the flat picture), so the finger gun is recognised even when you point straight at the camera, where the finger looks short on screen. Where you point decides the shot:
- **Sideways / up / down:** the bolt crosses the screen and hits the first object.
- **At the camera:** the bolt hits *the viewer's screen*, with a burst of lightning and a **cracked-glass** mark that fades after about 3 s.
- **Away from you, into the room:** the bolt shrinks into the distance in perspective and explodes small, far away. It strikes the **first object in its path** with a flash, sparks, a short screen shake and a glowing scorch mark that fades. If nothing is in the way, it hits the edge of the picture. Zeus works **on top of any effect**, for example `run.bat --effect hooded-cloak --zeus`.

The hand is tracked with the MediaPipe Hand Landmarker (21 points per hand, Apache-2.0, about 7.8 MB, downloaded on first use). Until the model is there, a fast hand throw fires instead.

If the finger gun is sometimes not recognised, run `run.bat --effect zeus --zeus-debug`. It writes per-frame measurements (numbers only, no images) to `desktop\zeus_debug.log`, which show whether the hand was lost or which finger was misread.

Tips:
- Point sideways, away from your face, with your hand fully in view.
- Keep the iPad still on a stand.
- The heavy effects (`hooded-cloak`, `supervillain`) make the frame rate drop on a busy PC. If throws are missed, close other apps or use a lighter effect.

#### 🟢 Magic orb (`--orb`, press `o`, or `--effect magic-orb`)

- **Open your hand** with all five fingers straight: a green energy orb forms in front of your palm and grows while you hold it (up to about the size of your palm), with swirls and orbiting sparkles.
- **Fold your thumb into your palm** (four fingers stay straight): the orb is thrown **the way your palm faces**, read in 3D:
  - **Palm sideways, up or down:** the orb flies that way, leaving a trail, and explodes on the first object with a shockwave, sparks and a green glow that fades.
  - **Palm towards the camera:** the orb hits the screen with a green flash, and the glass cracks with green magic glowing in the cracks (fades after about 3 s).
  - **Palm away from the camera:** the orb flies off into the distance, shrinking, and pops.

The magic orb and Zeus use the same hand tracker and can be on at the same time, since the gestures are different. Both read your hand from the clean camera picture, so they work on top of any effect, for example `run.bat --effect supervillain --zeus --orb`.

#### Your own mask (`custom-mask`)

Put **any mask image you made or are allowed to use** on your face. It follows your head like `iron-mask` does.

```
run.bat --mask C:\path\to\mymask.png                       (same as --effect custom-mask)
run.bat --effect custom-power --mask C:\path\to\mymask.png (your mask + green lightning)
run.bat --mask mymask.png --mask-scale 1.2 --mask-up 0.1   (20% bigger, a bit higher)
```

For the best fit:
- Use a **PNG with a transparent background**. With JPG, white is treated as see-through.
- Use a **front view**, and crop it close to the mask.
- Place the eyes at about **42% of the height**, and **1/3 and 2/3 of the width**.
- Fine-tune live with `,` / `.` (smaller / bigger) and `;` / `'` (lower / higher). The console shows the values to reuse with `--mask-scale` / `--mask-up`.

Live keys for effects: `e` / `r` next / previous effect, `x` effect off, `c` capture the empty room (for `invisible` and `ghost`).

Tips: for `invisible` and `ghost`, keep the iPad perfectly still on a stand. The AI background effects work best with good light and a plain background.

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
