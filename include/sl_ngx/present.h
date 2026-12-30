// SPDX-License-Identifier: MIT
//
// sl-ngx's presenter: frame generation shown without swapchain hooks.
//
// Streamline presents generated frames by hooking the application's
// swapchain. sl-ngx has no hooks; instead the application hands the
// presenter a surface it does not present to itself, and once per rendered
// frame the generated frame and the rendered one. A thread of the presenter,
// on a queue of its own, copies each into its swapchain and presents the
// generated frame first and the rendered one half a frame later, with
// VK_NV_low_latency2 on that swapchain so that Reflex (slReflexSleep,
// slReflexSetOptions, slPCLSetMarker) works as it does with Streamline.
//
// These functions are sl-ngx's own, not Streamline's: find them with
// dlsym/GetProcAddress, so an older sl-ngx without them is told apart.

#pragma once

#include <stdint.h>
#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SLNGX_PRESENTER_VERSION 1

typedef struct SlngxPresenter SlngxPresenter;

// What the application enabled on its device for the presenter: the
// extension and its feature both. PRESENT_ID2 and PRESENT_TIMING need
// VK_KHR_get_surface_capabilities2 on the instance (their extensions
// depend on it) and are used only where the surface supports them;
// PRESENT_TIMING only with PRESENT_ID2. A bit whose extension the Vulkan
// headers sl-ngx was built with lack is ignored.
typedef enum SlngxPresenterDeviceBits
{
    SLNGX_DEVICE_LOW_LATENCY2 = 1 << 0,  // VK_NV_low_latency2 (and VK_KHR_present_id, presentId)
    SLNGX_DEVICE_PRESENT_ID2 = 1 << 1,   // VK_KHR_present_id2, presentId2
    SLNGX_DEVICE_PRESENT_WAIT2 = 1 << 2, // VK_KHR_present_wait2, presentWait2: accepted, not used yet
    SLNGX_DEVICE_PRESENT_TIMING = 1 << 3, // VK_EXT_present_timing, presentTiming (and VK_KHR_swapchain_maintenance1)
    // VK_KHR_swapchain_maintenance1 (or EXT), swapchainMaintenance1: the presenter destroys a
    // swapchain once its present fences say the presentation engine is done with it; without
    // it, once its queue is idle, which is all VK_KHR_swapchain offers
    SLNGX_DEVICE_SWAPCHAIN_MAINTENANCE1 = 1 << 4
} SlngxPresenterDeviceBits;

typedef struct SlngxPresenterDesc
{
    uint32_t version;           // SLNGX_PRESENTER_VERSION
    VkSurfaceKHR surface;       // the application's; no other swapchain on it while the presenter lives;
                                // it must allow VK_IMAGE_USAGE_TRANSFER_DST_BIT
    uint32_t queueFamily;       // a graphics queue no one else submits to or presents on, of the
                                // family that writes the images, unless they are VK_SHARING_MODE_CONCURRENT
                                // (the presenter does no queue family ownership transfer)
    uint32_t queueIndex;        // one of the queues the device was created with in that family (the
                                // presenter can check it only against the family's queueCount)
    uint32_t deviceBits;        // SlngxPresenterDeviceBits
    uint32_t width, height;     // the swapchain size, where the surface leaves it to the application
    VkFormat format;            // the swapchain format, with VK_FORMAT_FEATURE_BLIT_DST_BIT; it and
    VkColorSpaceKHR colorSpace; // the colour space are one of the surface's formats
    uint32_t minImageCount;     // 0: three
} SlngxPresenterDesc;

typedef struct SlngxPresentImage
{
    VkImage image;              // VK_IMAGE_USAGE_TRANSFER_SRC_BIT, format with VK_FORMAT_FEATURE_BLIT_SRC_BIT,
                                // and VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT where its size can
                                // differ from the swapchain's (the copy is then a linear blit)
    VkImageLayout layout;       // its layout when `ready` is reached, not UNDEFINED or PREINITIALIZED (no
                                // barrier goes to either); the presenter leaves it in that layout
    uint32_t width, height;     // not zero
} SlngxPresentImage;

// One rendered frame. Both images must stay untouched by the application
// from the moment `ready` is signalled until `released` is: they are read
// on the presenter's queue in between. Keep at least three sets in a ring, and
// wait for a set's `released` before it is drawn into again.
typedef struct SlngxPresentFrame
{
    uint32_t version;           // SLNGX_PRESENTER_VERSION
    uint32_t frame;             // the frame token's value, as given to slReflexSleep and slPCLSetMarker;
                                // it increases from frame to frame (present ids and
                                // Reflex's markers are made from it): a frame whose number does not is
                                // presented without either
    SlngxPresentImage generated; // image VK_NULL_HANDLE: the rendered frame alone
    SlngxPresentImage real;
    VkSemaphore ready;          // a timeline the application signals once both images are written
    uint64_t readyValue;
    VkSemaphore released;       // a timeline the presenter signals, in frame order, once it has read both
    uint64_t releasedValue;     // greater than the frame before's
} SlngxPresentFrame;

typedef struct SlngxPresenterStats
{
    uint32_t version;           // SLNGX_PRESENTER_VERSION
    uint64_t framesAccepted;    // by slngxPresent
    uint64_t framesSkipped;     // released without the rendered frame shown (their ready came late, an
                                // earlier copy still ran, the window took no frames, or the presenter
                                // paused or stopped)
    uint64_t generatedPresented, realPresented;
    uint64_t generatedShown, realShown; // with present timing: the frames the display started to show
    uint32_t presentTiming;     // 1: the shown counts are measured
    uint32_t lowLatency;        // 1: VK_NV_low_latency2 is on the swapchain (Reflex can work)
    uint32_t latencyReports;    // frame reports vkGetLatencyTimingsNV returned at this call
    uint32_t swapchainsMade;
    uint32_t width, height;     // the swapchain's
    float copyGpuMs;            // the GPU time of the presenter's copies for one rendered frame, averaged
    float intervalMs;           // between rendered frames as they reached `ready`, averaged
    float presentHalfMs;        // the wait between the generated frame's present and the rendered one's
    int32_t lastError;          // the last VkResult that stopped a frame, VK_SUCCESS if none; one that
                                // stopped the presenter too is what slngxPresent answers
    uint32_t deviceLost;        // 1: the presenter stopped on a lost device
} SlngxPresenterStats;

// Makes the swapchain and starts the presenter's thread. One presenter at
// a time, on the device given to slSetVulkanInfo. Errors:
// VK_ERROR_INCOMPATIBLE_DRIVER: another SLNGX_PRESENTER_VERSION.
// VK_ERROR_INITIALIZATION_FAILED: a null argument, no device yet, one
// running already, or no such graphics queue able to present to the surface.
// VK_ERROR_FEATURE_NOT_PRESENT: the surface's images cannot be copied to.
// VK_ERROR_FORMAT_NOT_SUPPORTED: the format or colour space.
// VK_NOT_READY: the window has no size (minimised, on Windows): try again
// once it has one. A presenter made before that stays, and presents again.
// Any other: what Vulkan returned.
VkResult slngxPresenterCreate(const SlngxPresenterDesc* desc, SlngxPresenter** presenter);

// Hands over one rendered frame and returns at once, or once the frame
// before it has been taken up (at most `timeoutNs`; UINT64_MAX: no limit).
// VK_TIMEOUT: not taken, the images and the release stay the caller's, as
// with every result but VK_SUCCESS. VK_NOT_READY: paused.
// VK_ERROR_INITIALIZATION_FAILED: the frame is not valid as described above.
// VK_ERROR_DEVICE_LOST: the device is lost or the presenter was ended.
// Any other: the presenter stopped on that error; destroy it (and, for
// VK_ERROR_SURFACE_LOST_KHR, make a new surface). A frame stops on a late
// `ready` or an earlier copy still on the GPU (each after 1 s; it is then
// released once the GPU is done with the frames before it), a window that
// takes no frames (slngxPresenterGetWindow) or is minimised, or a swapchain
// out of date or suboptimal, and the presenter goes on; on any other error
// (a lost surface, no memory, a lost device) it stops.
VkResult slngxPresent(SlngxPresenter* presenter, const SlngxPresentFrame* frame, uint64_t timeoutNs);

// The size the swapchain is made at next, where the surface leaves it to
// the application. The swapchain is remade before the next frame.
void slngxPresenterResize(SlngxPresenter* presenter, uint32_t width, uint32_t height);

// Returns once the presenter's queue is idle and every frame handed over
// is released; until slngxPresenterResume it submits nothing. Call it
// around anything that waits for the whole device (vkDeviceWaitIdle: a
// wgpu surface configured or dropped).
// VK_ERROR_DEVICE_LOST: the device is lost or the presenter was ended.
// Any other: the wait for its queue failed; the presenter stopped on that
// error, as slngxPresent's, and frames it had not taken are not released.
VkResult slngxPresenterPause(SlngxPresenter* presenter);
void slngxPresenterResume(SlngxPresenter* presenter);

// Stops the thread, releases every frame handed over, waits for its queue
// and destroys the swapchain. The surface stays the application's.
// slShutdown, and slSetVulkanInfo with another device, end a presenter
// still running; its handle then answers VK_ERROR_DEVICE_LOST, and Destroy
// only frees it. slShutdown destroys its Vulkan objects; slSetVulkanInfo
// leaves them on the old device without a call there (it may be lost), as
// it does NGX's, and Destroy then waits for the presenter's thread, which
// may be in a call on the old device: call it before that VkDevice is
// destroyed. Call those from the thread that calls the presenter.
void slngxPresenterDestroy(SlngxPresenter* presenter);

// Collects the shown counts present timing has reported since, whether
// frames follow or not. VK_ERROR_INITIALIZATION_FAILED: a null argument or
// another version. VK_ERROR_DEVICE_LOST: the presenter was ended.
VkResult slngxPresenterGetStats(SlngxPresenter* presenter, SlngxPresenterStats* stats);

// The pace. The presenter shows two frames per rendered one at the display's
// refresh (FIFO), so it takes rendered frames at half that rate at most. An
// application that renders faster has each frame wait for the presenter:
// first in slngxPresent, until the frame before is taken, then in the
// queue, until the presenter has shown the frame before. The frame's input
// was read before both waits, one presenter interval and more before the
// frame is shown. Call slngxPresenterPace just before the application reads
// the input of frame `frame` (the number its SlngxPresentFrame will carry,
// as given to slReflexSleep), from any thread: while the presenter sets the
// pace, it returns once the presenter has taken frame `frame` - 1 (handed
// over or not yet), so that the input is read as late as the presenter
// allows and the frame's hand-over does not wait. The presenter sets the
// pace while frames wait in its queue and their `ready` comes before it
// takes them; not while it waits for frames or for their `ready` (the
// application or its GPU sets the pace then, and a wait before the input
// would only slow it); it starts once ten frames in a row would have
// started it, after a start, a pause, its stop and a pace that timed out.
// Otherwise, paused, or stopped, it returns at once. The wait is never
// longer than `timeoutNs`, nor than two and a half of the presenter's
// frame intervals. VK_TIMEOUT: the frame before was not taken by then (it
// was not handed over, or the presenter fell behind); no pace then until
// it starts again. VK_ERROR_DEVICE_LOST: the device is lost or the
// presenter was ended (the handle stays valid until slngxPresenterDestroy,
// which waits for a pace under way).
VkResult slngxPresenterPace(SlngxPresenter* presenter, uint32_t frame, uint64_t timeoutNs);

#define SLNGX_PACE_VERSION 1

typedef struct SlngxPresenterPaceStats
{
    uint32_t version;           // SLNGX_PACE_VERSION
    uint32_t pacing;            // 1: the presenter sets the pace, slngxPresenterPace waits
    float queuedMs;             // a rendered frame's time in the queue before the presenter took it, averaged
    float idleMs;               // the presenter's wait for a rendered frame, averaged
    float readyWaitMs;          // the presenter's wait for a frame's `ready` once taken, averaged
    uint64_t pacedFrames;       // the calls that waited
    uint64_t paceTimeouts;      // those that returned VK_TIMEOUT
} SlngxPresenterPaceStats;

// VK_ERROR_INITIALIZATION_FAILED: a null argument or another version.
// VK_ERROR_DEVICE_LOST: the presenter was ended.
VkResult slngxPresenterGetPace(SlngxPresenter* presenter, SlngxPresenterPaceStats* stats);

// The window. A compositor may take no frames from a window it does not
// show (off screen, covered), or one now and then. The presenter then waits,
// for a swapchain image mostly, and cannot release the frame it holds. Once
// a wait has lasted 250 ms the window is `blocked`. The presenter drops
// (releases, unshown) the frame it holds:
// - for a newer one handed over, once the wait has lasted 250 ms, or 100 ms
//   of a window blocked before it;
// - for a pause or the end, once it has lasted 100 ms, or at once of a window
//   blocked before it;
// - with none of these, once it has lasted 1 s.
// (On Windows an image comes at once and the presenter waits for the copy
// before instead, as long as that. The frame is not dropped then: it goes on.)
// `blocked` ends after eight frames in a row presented without a wait of
// 100 ms. Meanwhile an application does best to render a frame
// for the window only once the presenter has released every one before it
// (its `released` timeline), without waiting for that: it then renders about
// one frame a second that is not shown, holds up nothing else it draws, and
// shows its frames again as soon as the window takes them.
#define SLNGX_WINDOW_VERSION 1

typedef enum SlngxWindowWait
{
    SLNGX_WINDOW_WAIT_NONE = 0,
    SLNGX_WINDOW_WAIT_PRESENTED = 1, // an earlier present's fence (SLNGX_DEVICE_SWAPCHAIN_MAINTENANCE1)
    SLNGX_WINDOW_WAIT_IMAGE = 2,     // a swapchain image
    SLNGX_WINDOW_WAIT_PRESENT = 3,   // vkQueuePresentKHR to return: not given up for a newer frame
    SLNGX_WINDOW_WAIT_QUEUE = 4,     // the presenter's queue, to release a frame it cannot show (the window
                                     // minimised, the presenter stopped): nor this one
    SLNGX_WINDOW_WAIT_SHOWN = 5      // the last frame to be shown, as the application's gate says
                                     // (slngxPresenterSetGate; its waits of 1 s are in framesDropped alone)
} SlngxWindowWait;

typedef struct SlngxPresenterWindow
{
    uint32_t version;           // SLNGX_WINDOW_VERSION
    uint32_t blocked;           // 1: the window takes no frames, or did until a moment ago
    uint32_t waitingFor;        // SlngxWindowWait, at this moment
    float waitMs;               // that wait so far
    uint64_t blocks;            // the times the window became blocked
    uint64_t framesDropped;     // given up, for a newer frame, a pause, the end, or after 1 s
    uint64_t imageTimeouts;     // the waits of 1 s, by what they waited for
    uint64_t presentedTimeouts;
} SlngxPresenterWindow;

// Cheap enough for every frame. It waits for no window, and for no Reflex or
// PCL call that a vkQueuePresentKHR holds up on another thread. From any
// thread, but not during slngxPresenterDestroy.
// VK_ERROR_INITIALIZATION_FAILED: a null argument or another version.
// VK_ERROR_DEVICE_LOST: the presenter was ended.
VkResult slngxPresenterGetWindow(SlngxPresenter* presenter, SlngxPresenterWindow* window);

// The gate. On Wayland, where the compositor has no wp_fifo_manager_v1, a
// FIFO vkQueuePresentKHR waits in the driver until the compositor has shown
// the present before it, which it does not for a hidden window: with no
// limit. Vulkan lets nothing else use the swapchain meanwhile, so
// slReflexSleep, slPCLSetMarker, slReflexSetOptions, slReflexGetState,
// slngxPresenterGetStats, slngxPresenterPause and slngxPresenterDestroy wait
// too. An application that can tell when the window showed a present (a
// wl_surface.frame callback of its own, asked for right before it) says so
// through a gate: the presenter then waits for that before it takes a
// swapchain image, as it waits for the window otherwise (above: `blocked`,
// the frame dropped for a newer one, for a pause or the end, or after 1 s),
// and never enters a present that would block. Without one nothing changes.
#define SLNGX_GATE_VERSION 1

typedef struct SlngxPresentGate
{
    uint32_t version;           // SLNGX_GATE_VERSION
    void* user;                 // handed to both functions
    // Whether the last present told of was shown, waiting at most
    // `timeoutNs` for it. Not 0: shown, or nothing can tell.
    uint32_t (*shown)(void* user, uint64_t timeoutNs);
    // A present follows at once: the generated frame's or the rendered one's.
    void (*present)(void* user);
} SlngxPresentGate;

// Sets the presenter's gate; null: none. Both functions are called on the
// presenter's thread, one at a time. They call no function of sl-ngx, and
// take no lock that a thread holds while it calls one of the presenter's.
// The gate before is not called again once this returns, nor any after
// slngxPresenterDestroy. A swapchain made again keeps the gate, and the
// present it waits for. A present made before the gate was set is not waited
// for: set it before the first frame. From any thread, but not during
// slngxPresenterDestroy. VK_ERROR_INITIALIZATION_FAILED: a null presenter
// or function, or another version. VK_ERROR_DEVICE_LOST: the presenter was
// ended.
VkResult slngxPresenterSetGate(SlngxPresenter* presenter, const SlngxPresentGate* gate);

// Around each present. The presenter presents on a thread of its own, at
// moments the application does not know. An application with something that
// must not run beside a vkQueuePresentKHR (memory it allocates or frees, a
// queue another thread uses) keeps the two apart with a hook: `begin` before
// each present, a generated frame's or a rendered one's, and `end` after it,
// with what vkQueuePresentKHR returned.
#define SLNGX_PRESENT_HOOK_VERSION 1

typedef struct SlngxPresentHook
{
    uint32_t version;           // SLNGX_PRESENT_HOOK_VERSION
    void* user;                 // handed to both functions
    void (*begin)(void* user);
    void (*end)(void* user, VkResult result);
} SlngxPresentHook;

// Sets the presenter's hook; null: none. Both functions are called on the
// presenter's thread, always in pairs, `end` for a present that failed too.
// A wait in `begin` holds up the present, and neither slReflexSleep nor
// slPCLSetMarker, which wait for the present alone. The functions call no
// function of sl-ngx, and wait for no lock that a thread holds while it calls
// one of the presenter's (slngxPresenterPause waits for the presenter's
// thread). The hook before is not called again once this returns: it waits
// for a present under way. From any thread, but not during
// slngxPresenterDestroy. VK_ERROR_INITIALIZATION_FAILED: a null presenter or
// function, or another version. VK_ERROR_DEVICE_LOST: the presenter was ended.
VkResult slngxPresenterSetPresentHook(SlngxPresenter* presenter, const SlngxPresentHook* hook);

// The present mode. A presenter starts with VK_PRESENT_MODE_FIFO_KHR, which
// generated frames need: each has to be shown, in its turn. An application
// that generates none (Reflex alone) may choose another: MAILBOX or IMMEDIATE
// do not hold the rendered frames to the display's refresh, nor has the
// application's gate (slngxPresenterSetGate) anything to say then, since
// their presents do not wait for the one before. `used`, which may be null,
// gets the mode the next frame handed over is shown in: `wanted`, or FIFO
// where the surface did not offer it as the last swapchain was made. The
// first frame handed over with generated ones takes the presenter back to
// FIFO, where it stays until this is called again; one handed over before
// this call is still shown in FIFO. From any thread, but not during slngxPresenterDestroy.
// VK_ERROR_INITIALIZATION_FAILED: a null presenter, or a mode that is not
// FIFO, FIFO_RELAXED, MAILBOX or IMMEDIATE. VK_ERROR_DEVICE_LOST: the
// presenter was ended.
VkResult slngxPresenterSetPresentMode(SlngxPresenter* presenter, VkPresentModeKHR wanted, VkPresentModeKHR* used);
// The mode of the swapchain in use now: what a frame limit goes by.
VkResult slngxPresenterGetPresentMode(SlngxPresenter* presenter, VkPresentModeKHR* mode);

// Several generated frames. DLSS Multi Frame Generation makes up to five
// frames between two rendered ones, as many as the card allows
// (slngxGetMultiFrame). Each takes an evaluate of its own, told which one it
// makes (slngxSetGeneratedFrame), and slngxPresentMulti hands them over with
// the rendered frame. The presenter then shows count + 1 frames per rendered
// one, evenly spaced over the time between two rendered frames, the first at
// once. At the display's refresh (FIFO) it takes rendered frames at
// refresh / (count + 1) at most, and what is said above of a half of the
// refresh rate, of two frames per rendered one and of the generated frame
// holds for all of them. The three functions come together: an sl-ngx
// without them makes and shows one generated frame.
#define SLNGX_MULTI_VERSION 1
#define SLNGX_MULTI_MAX 5

typedef struct SlngxMultiFrame
{
    uint32_t version;           // SLNGX_MULTI_VERSION
    uint32_t maxGenerated;      // the generated frames per rendered one this card and driver allow, at
                                // most SLNGX_MULTI_MAX; 1: no multi frame generation; 0: no frame generation
} SlngxMultiFrame;

// VK_ERROR_INITIALIZATION_FAILED: a null argument or another version.
// VK_ERROR_DEVICE_LOST: no device yet (slSetVulkanInfo), or NGX did not
// start on it.
VkResult slngxGetMultiFrame(SlngxMultiFrame* out);

// Which generated frame the viewport's next slEvaluateFeature of
// kFeatureDLSS_G makes: `index`, from 1 on, of `count`. It holds for that
// evaluate alone; one it was not called for makes the first of one. The
// frames of one rendered frame are evaluated in order, 1 to `count`, with the
// same `count` and inputs. One output image may serve all of them, if each is
// read before the next evaluate writes it. An index out of that order is
// refused there (sl::Result::eErrorInvalidParameter), as every index after a
// refused one, up to the next 1. A rendered frame left before its last one
// costs the next its missing evaluates. `count` may change with each rendered
// frame. VK_ERROR_INITIALIZATION_FAILED: `index` is 0 or above `count`, or
// `count` above what the card allows.
VkResult slngxSetGeneratedFrame(uint32_t viewport, uint32_t index, uint32_t count);

// SlngxPresentFrame with more than one generated frame: all of it holds here
// for every image.
typedef struct SlngxPresentFrames
{
    uint32_t version;           // SLNGX_MULTI_VERSION
    uint32_t frame;             // as SlngxPresentFrame's
    uint32_t generatedCount;    // at most SLNGX_MULTI_MAX; 0: the rendered frame alone
    const SlngxPresentImage* generated; // `generatedCount` of them, in the order they are shown; read
                                // during the call alone
    SlngxPresentImage real;
    VkSemaphore ready;          // once every image is written
    uint64_t readyValue;
    VkSemaphore released;       // once every image was read
    uint64_t releasedValue;
} SlngxPresentFrames;

// As slngxPresent, and mixed with it at will. With two or more generated
// frames, one still not taken up after `timeoutNs` (not 0) is taken all the
// same, unless two wait already, a rendered frame alone waits, or the window
// takes no frames (slngxPresenterGetWindow). While two wait and the first of
// them is `ready`, the frame in hand gives up its generated frames it has not
// begun, where it has two or more, and its rendered frame comes next. So the
// images of one frame more may be the presenter's than with slngxPresent;
// `released` alone says when a frame's are the caller's again. Give a
// `timeoutNs` no shorter than a frame with its generated ones is shown for:
// with less, frames that are not late run out of it too, and most give up
// generated ones.
VkResult slngxPresentMulti(SlngxPresenter* presenter, const SlngxPresentFrames* frames, uint64_t timeoutNs);

typedef VkResult (*PFN_slngxPresenterCreate)(const SlngxPresenterDesc*, SlngxPresenter**);
typedef VkResult (*PFN_slngxPresent)(SlngxPresenter*, const SlngxPresentFrame*, uint64_t);
typedef void (*PFN_slngxPresenterResize)(SlngxPresenter*, uint32_t, uint32_t);
typedef VkResult (*PFN_slngxPresenterPause)(SlngxPresenter*);
typedef void (*PFN_slngxPresenterResume)(SlngxPresenter*);
typedef void (*PFN_slngxPresenterDestroy)(SlngxPresenter*);
typedef VkResult (*PFN_slngxPresenterGetStats)(SlngxPresenter*, SlngxPresenterStats*);
typedef VkResult (*PFN_slngxPresenterPace)(SlngxPresenter*, uint32_t, uint64_t);
typedef VkResult (*PFN_slngxPresenterGetPace)(SlngxPresenter*, SlngxPresenterPaceStats*);
typedef VkResult (*PFN_slngxPresenterGetWindow)(SlngxPresenter*, SlngxPresenterWindow*);
typedef VkResult (*PFN_slngxPresenterSetGate)(SlngxPresenter*, const SlngxPresentGate*);
typedef VkResult (*PFN_slngxPresenterSetPresentHook)(SlngxPresenter*, const SlngxPresentHook*);
typedef VkResult (*PFN_slngxPresenterSetPresentMode)(SlngxPresenter*, VkPresentModeKHR, VkPresentModeKHR*);
typedef VkResult (*PFN_slngxPresenterGetPresentMode)(SlngxPresenter*, VkPresentModeKHR*);
typedef VkResult (*PFN_slngxGetMultiFrame)(SlngxMultiFrame*);
typedef VkResult (*PFN_slngxSetGeneratedFrame)(uint32_t, uint32_t, uint32_t);
typedef VkResult (*PFN_slngxPresentMulti)(SlngxPresenter*, const SlngxPresentFrames*, uint64_t);

#ifdef __cplusplus
}
#endif
