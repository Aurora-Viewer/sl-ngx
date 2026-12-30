# sl-ngx

NVIDIA DLSS, DLSS Ray Reconstruction and DLSS Frame Generation for Vulkan
on Linux, behind NVIDIA Streamline's public interface.

[Streamline](https://github.com/NVIDIA-RTX/Streamline) is NVIDIA's
integration layer for DLSS. Its public headers are MIT licensed, but NVIDIA
ships Streamline for Windows only. This library implements the part of that
interface an application needs for DLSS Super Resolution, Ray
Reconstruction and Frame Generation, on top of NVIDIA NGX, so a program
written against Streamline's headers can use DLSS on Linux.

## What is in this repository

- `include/sl/`: fourteen of Streamline's public headers (v2.14.16), unchanged,
  under NVIDIA's MIT licence (`include/sl/LICENSE-Streamline.txt`).
- `include/sl_ngx/present.h`: sl-ngx's own presenter for frame generation, and
  `include/sl_ngx/number.h`: a way to numbers of NGX's that Streamline has no
  field for, both MIT.
- `src/`: the implementation, MIT (`LICENSE`).
- `tests/`: a struct layout probe, export and source checks, tests that need
  no GPU, a GPU smoke test and a presenter test.

Nothing of the NVIDIA DLSS SDK is in this repository. You build the library
against your own copy of the SDK, which you download from NVIDIA and use
under NVIDIA's licence. The built library contains NVIDIA's NGX core: keep
it for your own use and do not redistribute it unless NVIDIA's licence
allows it.

## Build

You need g++, make, the Vulkan headers and loader, and the
[NVIDIA DLSS SDK](https://github.com/NVIDIA/DLSS). The library builds
with older Vulkan headers too (`tests/present` needs current ones): the presenter's parts that need `VK_NV_low_latency2`,
`VK_KHR_present_id2` or `VK_EXT_present_timing` are left out where the
headers lack them (without `VK_NV_low_latency2`, no Reflex or PCL).

```bash
make DLSS_SDK=/path/to/DLSS
make check DLSS_SDK=/path/to/DLSS
make unit DLSS_SDK=/path/to/DLSS   # the library against stand-ins for Vulkan and NGX: no GPU, no driver
make unit WINDOWS=1 DLSS_SDK=/path/to/DLSS   # the same with what the presenter does on Windows alone
```

CMake works too (`cmake -B build -DDLSS_SDK=/path/to/DLSS && cmake --build build`).
It also has a Windows (MSVC) recipe that builds `sl_ngx.dll` against the
SDK's `nvsdk_ngx_d.lib`. `tests/layout` and `tests/unit` pass there, and
`tests/smoke` and `tests/present` on an RTX 4080 (one generated frame) with a
60 Hz screen; one check of `tests/present`, the shown counts with no frame
after them, often fails, as the driver reports them later than it waits. No
application has presented through it there yet. `-DSLNGX_TESTS=ON` builds
the tests but for `smoke`.

Put `libsl_ngx.so` in a folder together with the SDK's
`lib/Linux_x86_64/rel/libnvidia-ngx-dlss.so.*`. NGX loads the models from
the folders given in `Preferences::pathsToPlugins`, or from the library's own
folder when there are none. Recent NVIDIA drivers ship a Ray Reconstruction
model of their own (`libnvidia-ngx-builtin-dlssd.so`); the SDK's
`libnvidia-ngx-dlssd.so.*` in the same folder is used where they don't.
Frame generation needs the SDK's `libnvidia-ngx-dlssg.so.*` there too;
without it `slIsFeatureSupported(kFeatureDLSS_G)` says it is not supported.

To check it on your GPU:

```bash
make tests/smoke-build DLSS_SDK=/path/to/DLSS
tests/smoke /folder/with/the/models        # DLSS
tests/smoke /folder/with/the/models rr     # Ray Reconstruction
tests/smoke /folder/with/the/models rr-guides  # the same with its two optional guides tagged
tests/smoke /folder/with/the/models abandon  # DLSS again on a second device
tests/smoke /folder/with/the/models fg     # Frame Generation
tests/smoke /folder/with/the/models fg-multi  # one to five generated frames for a rendered one, each at its place
tests/smoke /folder/with/the/models fg-abandon  # Frame Generation again on a second device
tests/smoke /folder/with/the/models exposure  # DLSS with its exposure tagged, allocated before the tags
tests/smoke /folder/with/the/models auto-exposure  # the same with no exposure tagged
tests/smoke /folder/with/the/models late-exposure  # allocations after the tags, the exposure tagged from Performance on
tests/smoke /folder/with/the/models late-submit    # a replaced feature kept until the GPU is done with it
tests/smoke /folder/with/the/models fg-evaluate-fails  # Frame Generation's first evaluate refused
tests/smoke /folder/with/the/models fg-fails-run       # refused 601 times: two failure lines
tests/smoke /folder/with/the/models optimal-refused    # a refused size and an answered one by turns
tests/smoke /folder/with/the/models rr-inputs   # Ray Reconstruction with the inputs only some applications have
tests/smoke /folder/with/the/models dlss-bias   # DLSS with its current colour bias
tests/smoke /folder/with/the/models fg-numbers  # numbers of NGX's set for Frame Generation
```

The presenter test needs SDL3 and opens a window; with the Vulkan
validation layer installed it runs under synchronisation and thread-safety
validation and fails on any error:

```bash
make tests/present-build DLSS_SDK=/path/to/DLSS
tests/present
tests/present blocked   # only a window that takes no frames
tests/present hidden    # only a window whose presents are not shown
tests/present late      # only a Reflex sleep and a copy that do not end in time
tests/present choices   # only the hook around each present, and the present modes
tests/present window    # Windows: only the window minimised, maximised, resized, and a presenter made meanwhile or later
tests/present drag 100  # Windows: only quick changes of size, 100 rounds
# when the display showed each present, from an application that runs with a library built with -DSLNGX_PACING_LOG:
# SLNGX_PACING_LOG=/tmp/pacing.log the-application; tests/pacing.py /tmp/pacing.log 120
```

## What is implemented

`slInit`, `slShutdown`, `slSetVulkanInfo`, `slGetFeatureRequirements`,
`slIsFeatureSupported`, `slGetFeatureVersion`, `slGetFeatureFunction`,
`slGetNewFrameToken`, `slSetConstants`, `slSetTagForFrame`,
`slAllocateResources`, `slFreeResources` and `slEvaluateFeature`, for
`kFeatureDLSS`, `kFeatureDLSS_RR` and `kFeatureDLSS_G` (frame generation,
below). Through `slGetFeatureFunction`:
`slDLSSGetOptimalSettings`, `slDLSSGetState`, `slDLSSSetOptions` and their
`slDLSSD*` counterparts, so the inline helpers in `sl_dlss.h` and
`sl_dlss_d.h` work as they do with Streamline. `kFeatureReflex`
(`slReflexSetOptions`, `slReflexSleep`, `slReflexGetState`) and
`kFeaturePCL` (`slPCLSetMarker`) work on the presenter's swapchain (below).

Ray Reconstruction reads two more tags where the application gives them,
as Streamline does: `kBufferTypeSpecularHitDistance`, how far the
reflected rays went, and `kBufferTypeResponsivityMask`, how far each pixel
should follow the new frame over the history (NVIDIA's guide has it for
preset F). Without them nothing changes; the log says which are tagged,
once per change. These further inputs are handed on too, where the
application gives them: for Ray Reconstruction
`kBufferTypeBiasCurrentColorHint`, `kBufferTypeTransparencyLayer` and its
`Opacity`, `kBufferTypeColorBeforeTransparency`,
`kBufferTypeScreenSpaceSubsurfaceScatteringGuide` with the colour before and
after it, `kBufferTypeDepthOfFieldGuide`, `kBufferTypeDisocclusionMask`,
`kBufferTypeSpecularMotionVectors`, `kBufferTypeParticleHint` and
`kBufferTypeAnimatedTextureHint`; for DLSS `kBufferTypeBiasCurrentColorHint`;
for Frame Generation `kBufferTypeUIColorAndAlpha` and `kBufferTypeUIAlpha`.
For Frame Generation NGX makes use of the interface only where the feature
was made for it: tag one of the two and `kBufferTypeHUDLessColor`, and set
`DLSSG.UserInterfaceRecompositionEnabled` to 1 with `slngxSetNgxNumber`,
`atCreate` not 0.
NVIDIA's guides and headers say what each should hold. Not handed on, though
NGX has a place for them: the transparency layer's own motion, for which
Streamline has no tag; `kBufferTypeBidirectionalDistortionField`; and most of
what NVIDIA's header marks as for research only, such as the alpha channels
apart, the colour before and after particles, fog, refraction and depth of
field, the reflected albedo, the diffuse hit distance and the ray directions.

Differences from Streamline:

- Vulkan only, manual hooking only. Linux is tested, Windows in part (*Build*). There is no interposer, no hook into the
  application's own swapchain or presents, no D3D, and no features beyond the ones above.
- Frame generation is evaluated by the application, as DLSS is: there is
  no swapchain hook to present the generated frame, and no
  `sl_dlss_g.h` or its options. For each rendered frame, tag
  `kBufferTypeHUDLessColor` (the frame at display size, without the
  interface), depth and motion vectors (as for DLSS), then call
  `slEvaluateFeature(kFeatureDLSS_G, …)` with the viewport and, as
  `ResourceTag`s in its inputs, the output (`kBufferTypeScalingOutputColor`,
  a storage image) and optionally the frame as shown, with its interface
  (`kBufferTypeScalingInputColor`; NGX then finds the interface where the
  two frames differ and carries it into the generated frame as it is,
  instead of interpolating it). Present the output, then the rendered
  frame. Colour buffers in LDR.
  Multi frame generation is an evaluate for each generated frame:
  `slngxGetMultiFrame` says how many the card allows, up to five, and
  `slngxSetGeneratedFrame` which one the next evaluate makes
  (`include/sl_ngx/present.h`). Without it an evaluate makes the only one.
  The feature is made at the first evaluate and again when the sizes or
  format change; `slAllocateResources` does nothing for it. A failed
  evaluate returns `eErrorNGXFailed` only when NGX did not make the
  feature: none is kept, and the next evaluate makes it. Every other error
  leaves the feature as it was: `eErrorComputeFailed` when NGX made the
  feature, or had it, and refused the frame (the next evaluate uses that
  feature with a reset, as its first frame if none was taken yet), and the missing-input
  errors before NGX is called. Submit the command buffer after an error
  too: making the feature records into it. DLSS and Ray Reconstruction
  still return `eErrorNGXFailed` for a refused evaluate, their feature kept.
  A new device (`slSetVulkanInfo`) leaves every feature behind with the
  old one: the next evaluate makes it, whatever the last one returned.
- A number of NGX's that Streamline's interface has no field for is set with
  `slngxSetNgxNumber` (`include/sl_ngx/number.h`), for one viewport's DLSS,
  Ray Reconstruction or Frame Generation, by the name NVIDIA's headers give
  it. What NGX says itself (what the card can do, how many frames it may
  generate) is refused, and so is what `slngxSetGeneratedFrame` sets. None is set unless the application does.
- **Failures in a row.** A failure that repeats each frame (a feature NGX
  will not make, an evaluate it refuses, a missing tag, the optimal
  settings refused) is logged at the first and then once in 600 of the
  same line in a row, with the count of that line; lines are told apart by
  their kind and code, not their sizes. A different line is logged at once,
  and the first success after them once, with the count of every failure.
  Each viewport counts DLSS, Ray Reconstruction and Frame Generation apart;
  freeing a feature clears its count, and a feature an allocation makes
  ends the repeat of a creation failure. The optimal settings query is
  counted for DLSS and Ray Reconstruction apart, across viewports; a size
  answered before counts as a success, and a new device starts every count
  again. The errors `slSetTagForFrame`
  returns are logged each time.
- Instead of Streamline's swapchain hooks and pacer, sl-ngx has a presenter
  of its own (`include/sl_ngx/present.h`, found with `dlsym`): the
  application gives it a surface it does not present to itself and, once
  per rendered frame, the generated frame and the rendered one. On a queue
  of its own (`slGetFeatureRequirements(kFeatureDLSS_G)` asks for one more
  graphics queue) it copies the generated frame into its swapchain and
  presents it, then the rendered one half a frame later, in FIFO. Several
  generated frames are handed over with `slngxPresentMulti` and shown evenly
  spaced over the frame, the rendered one last. Where one of these is late,
  the next waits behind the one that waits already, and generated frames are
  left out rather than a rendered one. The
  requirements name the device extensions it uses where the device has
  them; the application enables each with its feature
  (`presentId`, `presentId2`, `presentWait2`, `presentTiming`,
  `swapchainMaintenance1`) and says which in `SlngxPresenterDesc::deviceBits`.
  `presentId2` and `presentTiming` are used where the surface supports them;
  `presentWait2` is not used yet. A window the compositor takes no frames
  from (off screen, covered) does not hold the application up: past a wait
  of 250 ms the presenter drops the frame it holds for a newer one, and
  `slngxPresenterGetWindow` says so. The application then goes on with one
  frame at a time, each once the one before is released: the window counts
  as taking frames again only after eight were shown. On Wayland without
  `wp_fifo_manager_v1` the driver's present itself waits for a hidden window,
  with no limit, and Reflex's calls, a pause and the end behind it: an
  application that can tell when the window showed a present hands the
  presenter a gate (`slngxPresenterSetGate`), which it asks before each
  present, and it then never enters one that would block. An application
  with something that must not run beside a `vkQueuePresentKHR` hands it a
  hook around each present (`slngxPresenterSetPresentHook`). One that uses
  the presenter for Reflex alone may choose Mailbox, Immediate or relaxed
  FIFO instead of FIFO (`slngxPresenterSetPresentMode`): the first generated frame takes it
  back to FIFO. A frame whose `ready`
  is a second late, or whose copy needs a slot the GPU has kept for a second,
  is dropped too, and released by the GPU after the frames before it: the
  presenter's thread does not wait for the queue. The calling contract
  (queue families, formats, frame numbers, error codes) is in `present.h`.
- Reflex and PCL need the presenter: they use `VK_NV_low_latency2` on its
  swapchain, with the present id `8 × frame + 8` (the rendered frame's
  present; the generated frames' come right before it), and do nothing
  without one. `slReflexSleep` returns at once while Reflex is off with no
  frame limit. `ReflexOptions::frameLimitUs`
  becomes the swapchain's minimum frame interval, which the driver applies
  per rendered frame (between Reflex sleeps), not per present:
  `tests/present` measures 100 ms rendered frames with both frames of each
  presented. A sleep the driver does not end within 5 s and the frame limit
  returns `eErrorReflexAPI`: the presenter goes on, and the application does
  best to call it no more, since the next one may wait as long.
- `slSetVulkanInfo` may be called with an instance and physical device but no
  device. `slGetFeatureRequirements` then also reports the device extensions
  NGX needs on that device, so the application can create its device with
  them (Streamline makes a device of its own for this).
  A call without a device leaves NGX running on the current one.
- `slSetVulkanInfo` with a different device while NGX runs (a new device
  after a device loss) leaves NGX on the old device without calling it there
  and starts it on the new one. Keep the old `VkDevice` alive: NGX still
  holds objects on it. Call `slShutdown` instead to end NGX on a device that
  still works and is idle.
- Resources are never copied: a tag must be `eValidUntilEvaluate` or
  `eValidUntilPresent` and stay valid until the evaluate it is used in.
  `eOnlyValidNow` is refused.
- Tags need the Vulkan image, its view, size and format.
- `slAllocateResources` makes DLSS or Ray Reconstruction as the first
  evaluate will want it, from the tags of the frame whose constants it
  takes, once its colour in is tagged. Until then, the motion vectors are
  taken to be at the render size, and the exposure follows
  `useAutoExposure` alone: with it off, the exposure must be tagged at each
  evaluate (as NVIDIA's DLSS guide asks), or the first evaluate makes the
  feature again with automatic exposure. Once a feature is made, an allocation keeps
  what it took from the last evaluate's tags (those handed with the
  evaluate included), unless it makes the feature again for another
  change (a mode or size): it then takes this frame's tags, once its colour
  in is tagged.
- `slFreeResources` releases the feature at once: the GPU must be done with
  the viewport's last evaluate and allocation. It releases the ones that
  feature replaced on the viewport too.
- A feature replaced inside `slEvaluateFeature` or `slAllocateResources` (a
  mode or size change) is released by a later `slGetNewFrameToken`, at least
  four frame tokens on, once the GPU has come to the replacement in the
  command buffer that made it: an event set there says so, so nothing waits.
  Submit a viewport's command buffers in the order they were recorded, on
  one queue. One never submitted leaves the replaced feature in memory until
  `slFreeResources` or `slShutdown`.

The mapping from Streamline's fields to NGX parameters follows Streamline's
own MIT DLSS and DLSS-D plugins.

## Licence

MIT for this repository's own code; Streamline's headers are MIT under
NVIDIA's copyright. NVIDIA, DLSS and Streamline are trademarks of NVIDIA
Corporation. This project is not affiliated with or endorsed by NVIDIA.
