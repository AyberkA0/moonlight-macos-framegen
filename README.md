# Moonlight — MetalFX & Frame Generation fork

A fork of the [Moonlight](https://moonlight-stream.org) game streaming client for Apple
Silicon Macs, built around a single idea: **take load off the network connection.** It asks
the host for a lower resolution and a lower frame rate than you actually want to see, then
rebuilds the missing detail and smoothness locally using the Mac's own hardware — MetalFX
and VideoToolbox. The goal is not to spend more bandwidth, but to make the same bandwidth
look better.

Just as important is what this fork *doesn't* do: it stays as close to upstream Moonlight
as possible. Everything here is added on top of the original client rather than rewritten
around it — the additions live in the macOS Metal renderer and a handful of settings, the
rest of the code is untouched. You get the same client you already know, with a few extra
options that can be switched off at any time, and upstream changes remain easy to merge.

The upstream project's README is preserved as [README-upstream.md](README-upstream.md).

## What this fork adds

**MetalFX spatial upscaling.** You pick the resolution requested from the host
independently of the resolution rendered on screen, and MetalFX closes the gap. Streaming
1280×832 for a 2560×1664 output spends the same bitrate on a quarter of the pixels, which
means far more bits per pixel. The source resolution can be typed in directly or set from
the 0.4x / 0.5x / 0.75x presets.

**MetalFX frame generation.** The host is asked for half the frame rate and the in-between
frames are generated locally with `MTLFXFrameInterpolator`. Since no game engine motion
vectors are available, motion is estimated from the image itself by VideoToolbox's motion
estimation engine on a 16×16 block grid, cleaned up with a vector median filter, and UI
elements (HUD, menus) are protected by a separate mask.

**Apple VT low-latency frame interpolation.** An alternative path through Apple's own
frame interpolator. For the reasons described below it does not work as well as the
MetalFX path in practice, but it is kept available for comparison.

**Quality of life.** Send ⌘ to the host as Ctrl, so ⌘C/⌘V muscle memory keeps working on
a Windows host, and an option to keep the mouse cursor visible at all times.

## Shortcuts

While streaming, hold `Ctrl+Option+Shift` and press:

- **U** — cycle upscaling: off → MetalFX → Apple VT
- **G** — cycle frame generation: off → MetalFX → Apple VT low-latency
- **C** — toggle "always show the mouse cursor"

The statistics overlay reports which engine is actually running, and says so plainly when
a generated frame misses its deadline.

## Honest limitations

Everything here was measured, and the measurements are not always flattering. Knowing
where each feature breaks down is part of using it well, so none of this is hidden.

**Frame generation works from 2D video, not 3D scene data.** A real in-engine frame
generator knows the depth buffer and exactly where every pixel is heading. This one only
has compressed video, so motion is inferred from the image — and that inference is
sometimes wrong. Fast camera turns can produce incorrect pixels along object edges, and
fine detail can shimmer. Masking and calibration reduce this considerably, but they do not
eliminate it. The gain in perceived smoothness is real; occasional visible artifacts are
the price.

**Your display's refresh rate is a ceiling, and it cuts both ways.** To show 60 FPS on a
60 Hz display, the host is asked for 30 real frames and the gaps are filled in. Frame
generation therefore costs you half of your real frames. If the host cannot reach 60 FPS
anyway, that is a pure win — but if it comfortably can, turning frame generation on makes
things worse. Check how many frames the host is actually sending in the statistics overlay
before enabling it.

**Apple's VT frame interpolator is limited to a 720p budget.**
`VTLowLatencyFrameInterpolation` refuses to process any frame larger than
1280×720 = 921,600 pixels, counted after rounding each dimension up to a multiple of 16.
Above that limit the session still reports success while every frame silently fails — this
is not a documented constraint, it was found by measurement. In this mode the frame is
therefore downscaled to fit the budget, interpolated there, and scaled back up with
MetalFX. The interpolator also accepts 4:2:0 chroma only, so on a 4:4:4 stream the
generated frames would carry coarser color detail than the real ones; to avoid that
pulsing, the real frames are deliberately dropped to 4:2:0 as well while this mode is
active. The result works, but produces softer frames and noticeably less of a smoothness
gain than the MetalFX path.

**The host is often the real bottleneck.** When network latency is a couple of
milliseconds, packet loss is zero and host processing time is 2–3 ms, yet only 30 frames
arrive instead of 60, neither the Mac nor the connection is at fault — the game simply
isn't rendering faster. No client-side setting can fix that; the answer is in the game's
own settings on the host.

## Requirements

An Apple Silicon Mac running macOS 26 or later: both frame generation engines ship with
that release. MetalFX upscaling works on earlier versions as well. Both features require
the Metal renderer, which the client selects automatically once either is enabled.

## Building

Same as upstream: `qmake moonlight-qt.pro && make`. See
[README-upstream.md](README-upstream.md) for the full build instructions and dependencies.

## License

GPLv3, unchanged from upstream. See [LICENSE](LICENSE).
