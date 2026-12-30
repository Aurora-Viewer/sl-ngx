// Presenter test: drives the presenter (include/sl_ngx/present.h) and
// Reflex through libsl_ngx.so on a real NVIDIA Vulkan device and a window,
// under the validation layer (synchronisation and thread safety) when it is
// installed. Each rendered frame is two flat colours, the generated one and
// the real one, cleared on the application's queue.
//
//   tests/present [frames]
//   tests/present swap
//   tests/present blocked
//   tests/present hidden
//   tests/present late
//   tests/present choices
//   tests/present window          (Windows)
//   tests/present drag [rounds] [plain]   (Windows; plain: no extension but VK_NV_low_latency2)
// Runs: Reflex off; a window that takes no frames, then takes them again
// (the acquire answers VK_NOT_READY from this test's own
// vkAcquireNextImageKHR; "blocked" runs only this); a window whose presents
// are not shown, by a gate of this test's ("hidden" runs only this); a Reflex sleep the
// driver does not end, a copy still on the GPU after 1 s (this test's own
// vkWaitSemaphores and vkWaitForFences) and a frame never ready ("late" runs
// only these); the application's hook around each present, with a thread
// that allocates memory under the hook's lock, and the present modes
// ("choices" runs only these); the viewer's configuration (VK_NV_low_latency2 alone,
// images held in TRANSFER_SRC_OPTIMAL, real frames first, a frame number
// that repeats); a Reflex frame limit; the error codes of create and of
// frames that break the contract; generated and real frames; real
// frames alone; the pace (frames faster than the presenter, paced, a pace
// whose frame never comes, an application slower than it, and the pace's
// start after a pause); pause around a vkDeviceWaitIdle, and what a paused
// presenter answers; pause straight after a frame; a resize; a frame whose
// `ready` never comes; an unbounded hand-over wait; a hand-over with no
// wait while one waits; destroy with a frame queued; the shown counts
// without a next frame (where the window is on screen); a presenter
// without VK_NV_low_latency2 (no latency reports); slShutdown with a
// presenter alive.
// "swap" runs only this: a presenter on a device NGX did not start on (it
// is given a project id NGX refuses), ended by slSetVulkanInfo with another
// device (the devices are left as they are, so the validation layer's leak
// report is not reached).
// Exit 0: every check held and the validation layer reported no error.
// Exit 2: no NVIDIA device or not supported here.
#ifdef _WIN32
#include "win32.h" // a window without SDL, and dlsym
#else
#include <vulkan/vulkan.h>

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>

#include <dlfcn.h>
#endif

#include "sl/sl.h"
#include "sl/sl_helpers_vk.h"
#include "sl/sl_pcl.h"
#include "sl/sl_reflex.h"
#include "sl_ngx/present.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#define VK(x)                                                                                                   \
    do                                                                                                          \
    {                                                                                                           \
        VkResult r_ = (x);                                                                                      \
        if (r_ != VK_SUCCESS)                                                                                   \
        {                                                                                                       \
            std::fprintf(stderr, "%s:%d %s = %d\n", __FILE__, __LINE__, #x, r_);                               \
            std::exit(1);                                                                                       \
        }                                                                                                       \
    } while (0)
#define SL(x)                                                                                                   \
    do                                                                                                          \
    {                                                                                                           \
        sl::Result r_ = (x);                                                                                    \
        if (r_ != sl::Result::eOk)                                                                              \
        {                                                                                                       \
            std::fprintf(stderr, "%s:%d %s = %d\n", __FILE__, __LINE__, #x, (int)r_);                          \
            std::exit(1);                                                                                       \
        }                                                                                                       \
    } while (0)

namespace
{

int failures = 0;
// the images the window still gives, -1: as many as asked for
// (vkAcquireNextImageKHR below)
std::atomic<int> images{-1};
// the presents answered as out of date, though made (vkQueuePresentKHR below)
std::atomic<int> rejects{0};
std::atomic<int> presentCalls{0}; // the calls of vkQueuePresentKHR
// this thread is in slReflexSleep, and until when the driver leaves it there
// (vkWaitSemaphores below)
thread_local bool sleeping = false;
std::chrono::steady_clock::time_point sleepsUntil{};
// the presenter's waits of 1 s for a slot's last copy answered as timed out
// (vkWaitForFences below), and the waits for a whole queue made (vkQueueWaitIdle)
std::atomic<int> lateCopies{0}, queueWaits{0};
std::atomic<int> validationErrors{0};

void check(bool ok, const char* what)
{
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok)
        failures++;
}

void logMessage(sl::LogType type, const char* msg)
{
    if (type != sl::LogType::eInfo)
        std::printf("  sl: %s\n", msg);
}

VKAPI_ATTR VkBool32 VKAPI_CALL onValidation(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT, const VkDebugUtilsMessengerCallbackDataEXT* data, void*)
{
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT)
    {
        validationErrors++;
        std::printf("  validation: %s\n", data->pMessage);
    }
    return VK_FALSE;
}

bool hasLayer(const char* name)
{
    uint32_t n = 0;
    vkEnumerateInstanceLayerProperties(&n, nullptr);
    std::vector<VkLayerProperties> l(n);
    vkEnumerateInstanceLayerProperties(&n, l.data());
    for (auto& p : l)
        if (!std::strcmp(p.layerName, name))
            return true;
    return false;
}

struct Gpu
{
    VkInstance instance;
    VkPhysicalDevice pd;
    VkDevice dev;
    VkQueue queue;
    uint32_t presenterBits = 0;
    VkCommandPool pool;
};

struct FrameSet
{
    VkImage image[2];
    VkDeviceMemory memory[2];
    VkCommandBuffer cb;
    VkFence fence;
};

constexpr uint32_t W = 640, H = 360, kSets = 3;
constexpr VkImageLayout kHeld = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL; // what the presenter is told

uint32_t memoryType(const Gpu& g, uint32_t bits, VkMemoryPropertyFlags flags)
{
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(g.pd, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & flags) == flags)
            return i;
    std::fprintf(stderr, "no memory type\n");
    std::exit(1);
}

void makeSet(const Gpu& g, FrameSet& s)
{
    for (int i = 0; i < 2; i++)
    {
        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = VK_FORMAT_R8G8B8A8_UNORM;
        ci.extent = {W, H, 1};
        ci.mipLevels = ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        VK(vkCreateImage(g.dev, &ci, nullptr, &s.image[i]));
        VkMemoryRequirements mr;
        vkGetImageMemoryRequirements(g.dev, s.image[i], &mr);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = memoryType(g, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VK(vkAllocateMemory(g.dev, &ai, nullptr, &s.memory[i]));
        VK(vkBindImageMemory(g.dev, s.image[i], s.memory[i], 0));
    }
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = g.pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VK(vkAllocateCommandBuffers(g.dev, &ai, &s.cb));
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fi.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    VK(vkCreateFence(g.dev, &fi, nullptr, &s.fence));
}

void barrier(VkCommandBuffer cb, VkImage image, VkImageLayout from, VkImageLayout to)
{
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0,
        nullptr, 1, &b);
}

bool waitValue(const Gpu& g, VkSemaphore s, uint64_t v, uint64_t atMostMs = 5000)
{
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &s;
    wi.pValues = &v;
    const VkResult r = vkWaitSemaphores(g.dev, &wi, atMostMs * 1000000ull);
    if (r != VK_TIMEOUT)
        VK(r);
    check(r == VK_SUCCESS, "a frame handed over is released in time");
    return r == VK_SUCCESS;
}

// The same where the images are written again, or the value after it is
// signalled, next: not while the presenter still holds the frame.
void mustRelease(const Gpu& g, VkSemaphore s, uint64_t v)
{
    if (waitValue(g, s, v))
        return;
    std::fprintf(stderr, "frame %llu was not released: the test cannot go on\n", (unsigned long long)v);
    std::exit(1);
}

uint64_t value(const Gpu& g, VkSemaphore s)
{
    uint64_t v = 0;
    VK(vkGetSemaphoreCounterValue(g.dev, s, &v));
    return v;
}

VkSemaphore timeline(const Gpu& g)
{
    VkSemaphoreTypeCreateInfo t{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    t.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo ci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    ci.pNext = &t;
    VkSemaphore s;
    VK(vkCreateSemaphore(g.dev, &ci, nullptr, &s));
    return s;
}

struct Api
{
    PFun_slReflexSetOptions* setOptions;
    PFun_slReflexSleep* sleep;
    PFun_slReflexGetState* getState;
    PFun_slPCLSetMarker* marker;
};

// One application frame: Reflex sleep and markers, the two images cleared
// on the application's queue (signalling `ready` = n), handed over.
struct Run
{
    const Gpu& g;
    const Api& api;
    FrameSet* sets;
    VkSemaphore ready, released;
    uint64_t n = 0;     // frames handed over or released by the caller so far
    uint64_t timeouts = 0;
    VkImageLayout held = kHeld; // the layout the images are handed over in
    int64_t fixedFrame = -1;    // >= 0: the frame number given instead of the token's
    bool pace = false;          // slngxPresenterPace before the frame's "input"
    double handedMs = 0;        // the time spent in slngxPresent, summed
    double pacedMs = 0;         // the time spent in slngxPresenterPace, summed
    uint32_t several = 0;       // > 0: this many generated frames, the one image for each (slngxPresentMulti)
    uint32_t workMs = 0;        // the frame's "work" before its images are cleared

    VkResult frame(SlngxPresenter* p, bool generated, VkSemaphore readyOverride = VK_NULL_HANDLE,
        uint64_t timeoutNs = 2000000000ull)
    {
        SDL_PumpEvents(); // or the desktop takes the window for a hung one
        n++;
        // the set comes back once the presenter released the frame three before
        if (n > kSets)
            mustRelease(g, released, n - kSets);
        FrameSet& s = sets[n % kSets];
        // and once our own clear of it is done (a frame released unread may be released before)
        VK(vkWaitForFences(g.dev, 1, &s.fence, VK_TRUE, 5000000000ull));
        VK(vkResetFences(g.dev, 1, &s.fence));
        sl::FrameToken* token;
        SL(slGetNewFrameToken(token, nullptr));
        if (pace)
        {
            const auto t = std::chrono::steady_clock::now();
            slngxPresenterPace(p, (uint32_t)*token, 100000000ull);
            pacedMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
        }
        SL(api.sleep(*token));
        if (workMs)
            std::this_thread::sleep_for(std::chrono::milliseconds(workMs));
        SL(api.marker(sl::PCLMarker::eSimulationStart, *token));
        SL(api.marker(sl::PCLMarker::eSimulationEnd, *token));
        SL(api.marker(sl::PCLMarker::eRenderSubmitStart, *token));
        vkResetCommandBuffer(s.cb, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK(vkBeginCommandBuffer(s.cb, &bi));
        for (int i = 0; i < 2; i++)
        {
            barrier(s.cb, s.image[i], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            float t = (float)(n % 120) / 120.0f;
            VkClearColorValue c{{i ? t : 1.0f - t, i ? 0.2f : 0.6f, i ? 1.0f - t : t, 1.0f}};
            VkImageSubresourceRange r{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdClearColorImage(s.cb, s.image[i], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &c, 1, &r);
            barrier(s.cb, s.image[i], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, held);
        }
        VK(vkEndCommandBuffer(s.cb));
        VkTimelineSemaphoreSubmitInfo ts{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
        ts.signalSemaphoreValueCount = readyOverride ? 0 : 1;
        ts.pSignalSemaphoreValues = &n;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.pNext = &ts;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &s.cb;
        si.signalSemaphoreCount = readyOverride ? 0 : 1;
        si.pSignalSemaphores = &ready;
        VK(vkQueueSubmit(g.queue, 1, &si, s.fence));
        SL(api.marker(sl::PCLMarker::eRenderSubmitEnd, *token));
        SL(api.marker(sl::PCLMarker::ePresentStart, *token));
        SlngxPresentFrame f{SLNGX_PRESENTER_VERSION};
        f.frame = fixedFrame >= 0 ? (uint32_t)fixedFrame : (uint32_t)*token;
        if (generated)
            f.generated = {s.image[0], held, W, H};
        f.real = {s.image[1], held, W, H};
        f.ready = readyOverride ? readyOverride : ready;
        f.readyValue = readyOverride ? 1 : n;
        f.released = released;
        f.releasedValue = n;
        const auto t = std::chrono::steady_clock::now();
        std::vector<SlngxPresentImage> images(generated ? several : 0, f.generated);
        SlngxPresentFrames fs{SLNGX_MULTI_VERSION};
        fs.frame = f.frame;
        fs.generatedCount = (uint32_t)images.size();
        fs.generated = images.data();
        fs.real = f.real;
        fs.ready = f.ready, fs.readyValue = f.readyValue;
        fs.released = f.released, fs.releasedValue = f.releasedValue;
        VkResult r = images.empty() ? slngxPresent(p, &f, timeoutNs) : slngxPresentMulti(p, &fs, timeoutNs);
        handedMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
        SL(api.marker(sl::PCLMarker::ePresentEnd, *token));
        if (r != VK_SUCCESS)
        {
            // not taken: the release is ours, after the frame before's
            timeouts++;
            mustRelease(g, released, n - 1);
            vkQueueWaitIdle(g.queue);
            VkSemaphoreSignalInfo sig{VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO};
            sig.semaphore = released;
            sig.value = n;
            VK(vkSignalSemaphore(g.dev, &sig));
        }
        return r;
    }
};

SlngxPresenterPaceStats pace(SlngxPresenter* p)
{
    SlngxPresenterPaceStats s{SLNGX_PACE_VERSION};
    VK(slngxPresenterGetPace(p, &s));
    return s;
}

SlngxPresenterStats stats(SlngxPresenter* p)
{
    SlngxPresenterStats s{SLNGX_PRESENTER_VERSION};
    VK(slngxPresenterGetStats(p, &s));
    return s;
}

void print(const char* when, const SlngxPresenterStats& s)
{
    std::printf("  %s: accepted %llu skipped %llu presented %llu+%llu shown %llu+%llu timing %u lowLatency %u reports "
                "%u swapchains %u %ux%u copy %.3f ms interval %.2f ms half %.2f ms error %d\n",
        when, (unsigned long long)s.framesAccepted, (unsigned long long)s.framesSkipped,
        (unsigned long long)s.generatedPresented, (unsigned long long)s.realPresented,
        (unsigned long long)s.generatedShown, (unsigned long long)s.realShown, s.presentTiming, s.lowLatency,
        s.latencyReports, s.swapchainsMade, s.width, s.height, s.copyGpuMs, s.intervalMs, s.presentHalfMs,
        s.lastError);
}

VkResult createPresenter(const Gpu& g, VkSurfaceKHR surface, uint32_t bits, SlngxPresenter** p)
{
    SlngxPresenterDesc d{SLNGX_PRESENTER_VERSION};
    d.surface = surface;
    d.queueFamily = 0;
    d.queueIndex = 1;
    d.deviceBits = bits;
    d.width = W;
    d.height = H;
    d.format = VK_FORMAT_B8G8R8A8_UNORM;
    d.colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    return slngxPresenterCreate(&d, p);
}

SlngxPresenter* makePresenter(const Gpu& g, VkSurfaceKHR surface, uint32_t bits)
{
    SlngxPresenter* p = nullptr;
    VK(createPresenter(g, surface, bits, &p));
    return p;
}

double msSince(std::chrono::steady_clock::time_point t)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

// A window that takes no frames: frames given up for newer ones, a pause
// and the end that do not wait for it, and frames shown again after it.
void blockedWindow(const Gpu& g, VkSurfaceKHR surface, Run& run)
{
    // found by name, as an application must: an older library has none
    auto getWindow = (PFN_slngxPresenterGetWindow)dlsym(RTLD_DEFAULT, "slngxPresenterGetWindow");
    check(getWindow, "blocked: slngxPresenterGetWindow is there");
    SlngxPresenter* p = makePresenter(g, surface, g.presenterBits);
    auto window = [&] {
        SlngxPresenterWindow w{SLNGX_WINDOW_VERSION};
        if (getWindow)
            VK(getWindow(p, &w));
        return w;
    };
    const auto ms = [](int n) { std::this_thread::sleep_for(std::chrono::milliseconds(n)); };
    const auto prompt = [&](int n) {
        for (int i = 0; i < n; i++)
        {
            run.frame(p, true);
            waitValue(g, run.released, run.n);
        }
        // a frame is released by its copy, before its present returns and
        // it is counted: a pause waits for that
        VK(slngxPresenterPause(p));
        slngxPresenterResume(p);
    };
    {
        SlngxPresenterWindow w{SLNGX_WINDOW_VERSION + 1};
        check(getWindow && getWindow(p, &w) == VK_ERROR_INITIALIZATION_FAILED, "blocked: another version is refused");
    }
    for (int i = 0; i < 30; i++)
        run.frame(p, true);
    waitValue(g, run.released, run.n);
    auto w = window();
    check(!w.blocked && !w.blocks && !w.framesDropped, "a window that takes frames is not blocked");

    // frames go on: each is given up for the next, none waits for long
    images = 0;
    double longest = 0;
    const uint64_t timeoutsBefore = run.timeouts;
    for (int i = 0; i < 20; i++)
    {
        const auto t = std::chrono::steady_clock::now();
        run.frame(p, true);
        longest = std::max(longest, msSince(t));
    }
    w = window();
    std::printf("  blocked: the longest of 20 frames %.1f ms, waiting for %u since %.1f ms, %llu dropped\n", longest,
        w.waitingFor, w.waitMs, (unsigned long long)w.framesDropped);
    check(longest < 350 && run.timeouts == timeoutsBefore, "blocked: frames are taken without a long wait");
    check(w.blocked == 1 && w.blocks == 1 && w.framesDropped > 10, "blocked: the window is reported, the old frames dropped");

    // no frame follows: the last is released after a second, the window
    // stays blocked
    const auto last = std::chrono::steady_clock::now();
    waitValue(g, run.released, run.n);
    ms(20);
    w = window();
    std::printf("  blocked: the last frame released after %.0f ms, waiting for %u\n", msSince(last), w.waitingFor);
    check(msSince(last) < 1500 && w.imageTimeouts == 1, "blocked: a frame with none after it is released after a second");
    check(w.blocked == 1 && w.waitingFor == SLNGX_WINDOW_WAIT_NONE, "blocked: it stays blocked with no frame to show");

    // a pause gives up the wait
    run.frame(p, true);
    ms(130);
    auto t = std::chrono::steady_clock::now();
    VK(slngxPresenterPause(p));
    const double paused = msSince(t);
    check(paused < 100 && value(g, run.released) == run.n, "blocked: a pause does not wait for the window");
    slngxPresenterResume(p);
    std::printf("  blocked: a pause took %.1f ms\n", paused);

    // images again: blocked until enough frames went through
    images = -1;
    const uint64_t shown = stats(p).realPresented, dropped = window().framesDropped;
    run.frame(p, true);
    waitValue(g, run.released, run.n);
    ms(5);
    check(window().blocked == 1, "unblocked: one frame shown is not enough");
    prompt(12);
    w = window();
    check(!w.blocked && w.framesDropped == dropped && stats(p).realPresented == shown + 13,
        "unblocked: every frame is shown again and the window takes frames");
    check(stats(p).lastError == VK_SUCCESS, "blocked: a window that takes no frames is not an error");

    // the generated frame shown, no image for the real one: the frame is
    // released all the same
    {
        const auto before = stats(p);
        images = 1;
        run.frame(p, true);
        const bool released = waitValue(g, run.released, run.n, 2000);
        ms(20);
        const auto after = stats(p);
        check(released && after.generatedPresented == before.generatedPresented + 1 &&
                after.realPresented == before.realPresented && after.framesSkipped == before.framesSkipped + 1,
            "blocked: a frame whose real half found no image is released");
        // ("in a row": it was dropped after some presented)
        images = -1;
        prompt(7);
        images = 0;
        run.frame(p, true);
        waitValue(g, run.released, run.n, 2000);
        images = -1;
        prompt(2);
        check(window().blocked == 1, "blocked: a frame dropped starts the count again");
        prompt(5);
        rejects = 1;
        prompt(1);
        check(!rejects && window().blocked == 1, "blocked: a frame the window rejects is not one it takes");
        prompt(7);
        check(window().blocked == 1, "blocked: and it starts the count again");
        prompt(1);
        check(!window().blocked, "unblocked: after eight frames in a row");
        // blocked again, for what follows
        images = 0;
        run.frame(p, true);
        waitValue(g, run.released, run.n, 2000);
        images = -1;
        check(window().blocked == 1, "blocked: again");
    }

    // a window that takes a few frames a second, as one off screen may, is
    // not taken for shown
    {
        const auto before = window();
        for (int i = 0; i < 12; i++)
        {
            images = 0;
            run.frame(p, true);
            ms(150);
            images = 2;
            waitValue(g, run.released, run.n);
        }
        w = window();
        check(w.blocked == 1 && w.blocks == before.blocks && w.framesDropped == before.framesDropped,
            "blocked: a window that takes 6 frames a second stays so, its frames shown");
    }

    // a shown window's hitches (KWin's on a busy GPU): no frame is dropped
    images = -1;
    prompt(12);
    {
        const auto before = window();
        for (int i = 0; i < 6; i++)
        {
            images = 0;
            run.frame(p, true);
            run.frame(p, true);
            ms(120);
            images = -1;
            prompt(4);
        }
        w = window();
        std::printf("  six hitches of 120 ms: blocked %llu times, %llu dropped\n", (unsigned long long)(w.blocks - before.blocks),
            (unsigned long long)(w.framesDropped - before.framesDropped));
        check(!w.blocked && w.blocks == before.blocks && w.framesDropped == before.framesDropped,
            "a window that hitches is not blocked");
    }

    images = 0;
    run.frame(p, true);
    waitValue(g, run.released, run.n, 2000);
    // blocked already, a pause as a wait starts returns at once
    images = 0;
    run.frame(p, true);
    ms(20);
    t = std::chrono::steady_clock::now();
    VK(slngxPresenterPause(p));
    const double early = msSince(t);
    std::printf("  blocked: a pause as the wait starts took %.1f ms\n", early);
    check(early < 50 && value(g, run.released) == run.n, "blocked: a pause as the wait starts returns at once");
    slngxPresenterResume(p);

    // the end gives up the wait
    run.frame(p, true);
    ms(130);
    t = std::chrono::steady_clock::now();
    slngxPresenterDestroy(p);
    const double ended = msSince(t);
    images = -1;
    std::printf("  blocked: the end took %.1f ms\n", ended);
    check(ended < 300 && value(g, run.released) == run.n, "blocked: the end does not wait for the window");
}

// The gate of a window the test hides: a present is shown while it is not.
struct FakeGate
{
    std::atomic<bool> hidden{false};
    std::atomic<bool> waits{true}; // false: "not shown" is answered at once
    std::atomic<int> asked{0}, told{0};

    static uint32_t shown(void* user, uint64_t timeoutNs)
    {
        auto* g = (FakeGate*)user;
        g->asked++;
        if (g->hidden && g->waits)
            std::this_thread::sleep_for(std::chrono::nanoseconds(timeoutNs));
        return g->hidden ? 0 : 1;
    }
    static void present(void* user) { ((FakeGate*)user)->told++; }
};

// A window whose presents are not shown, where the next present would block
// in the driver: none is made, and nothing on the application's thread waits.
void hiddenWindow(const Gpu& g, VkSurfaceKHR surface, Run& run)
{
    auto getWindow = (PFN_slngxPresenterGetWindow)dlsym(RTLD_DEFAULT, "slngxPresenterGetWindow");
    auto setGate = (PFN_slngxPresenterSetGate)dlsym(RTLD_DEFAULT, "slngxPresenterSetGate");
    check(getWindow && setGate, "hidden: slngxPresenterSetGate is there");
    if (!getWindow || !setGate)
        return;
    SlngxPresenter* p = makePresenter(g, surface, g.presenterBits);
    FakeGate fake;
    const SlngxPresentGate gate{SLNGX_GATE_VERSION, &fake, FakeGate::shown, FakeGate::present};
    const auto ms = [](int n) { std::this_thread::sleep_for(std::chrono::milliseconds(n)); };
    const auto window = [&] {
        SlngxPresenterWindow w{SLNGX_WINDOW_VERSION};
        VK(getWindow(p, &w));
        return w;
    };
    // a frame is released by the GPU, perhaps before its present is made: once
    // it is released, a pause returns with the presenter done with it
    const auto settle = [&] {
        waitValue(g, run.released, run.n);
        VK(slngxPresenterPause(p));
        slngxPresenterResume(p);
    };
    // frames one by one, each presented before the next
    const auto prompt = [&](int n) {
        for (int i = 0; i < n; i++)
        {
            run.frame(p, true);
            waitValue(g, run.released, run.n);
        }
        settle();
    };
    {
        SlngxPresentGate bad = gate;
        bad.version++;
        const bool version = setGate(p, &bad) == VK_ERROR_INITIALIZATION_FAILED;
        bad = gate;
        bad.shown = nullptr;
        check(version && setGate(p, &bad) == VK_ERROR_INITIALIZATION_FAILED &&
                setGate(nullptr, &gate) == VK_ERROR_INITIALIZATION_FAILED,
            "hidden: a gate of another version or without a function is refused");
    }

    VK(setGate(p, &gate));
    int calls = presentCalls;
    prompt(30);
    auto w = window();
    check(fake.told == presentCalls - calls && fake.told == 60 && fake.asked >= 59,
        "hidden: the gate is told of every present, and asked before the next");
    check(!w.blocked && !w.framesDropped, "hidden: a window that shows its frames is not blocked");

    // hidden: no present, and frames go on
    fake.hidden = true;
    calls = presentCalls;
    double longest = 0;
    for (int i = 0; i < 20; i++)
    {
        const auto t = std::chrono::steady_clock::now();
        run.frame(p, true);
        longest = std::max(longest, msSince(t));
    }
    // (between two frames it waits for nothing, or drops the older one)
    for (int i = 0; (w = window()).waitingFor != SLNGX_WINDOW_WAIT_SHOWN && i < 100; i++)
        ms(1);
    std::printf("  hidden: the longest of 20 frames %.1f ms, waiting for %u, %llu dropped, %d presents\n", longest,
        w.waitingFor, (unsigned long long)w.framesDropped, presentCalls - calls);
    check(presentCalls == calls, "hidden: no present is made while the last is not shown");
    check(longest < 350 && w.blocked == 1 && w.waitingFor == SLNGX_WINDOW_WAIT_SHOWN && w.framesDropped > 10,
        "hidden: the window is reported, the old frames dropped");
    {
        const auto t = std::chrono::steady_clock::now();
        const auto st = stats(p);
        sl::ReflexState rs{};
        SL(run.api.getState(rs));
        check(msSince(t) < 50 && st.lastError == VK_SUCCESS, "hidden: the stats and Reflex's state do not wait for the window");
    }
    auto t = std::chrono::steady_clock::now();
    waitValue(g, run.released, run.n);
    check(msSince(t) < 1500, "hidden: a frame with none after it is released after a second");

    // a swapchain made again keeps the wait
    slngxPresenterResize(p, W, H - 16);
    t = std::chrono::steady_clock::now();
    run.frame(p, true);
    waitValue(g, run.released, run.n);
    check(msSince(t) < 2000 && presentCalls == calls, "hidden: nor after a resize, whose frame is released");
    slngxPresenterResize(p, W, H);

    // a gate that answers without waiting does not make the thread spin
    fake.waits = false;
    const int asked = fake.asked;
    run.frame(p, true);
    waitValue(g, run.released, run.n);
    std::printf("  hidden: a gate that does not wait was asked %d times in a second\n", fake.asked - asked);
    check(fake.asked - asked < 1200, "hidden: a gate that does not wait is asked once a millisecond at most");
    fake.waits = true;

    run.frame(p, true);
    ms(130);
    t = std::chrono::steady_clock::now();
    VK(slngxPresenterPause(p));
    check(msSince(t) < 100 && value(g, run.released) == run.n, "hidden: a pause does not wait for the window");
    slngxPresenterResume(p);

    // shown again: the next frame is presented at once
    fake.hidden = false;
    t = std::chrono::steady_clock::now();
    run.frame(p, true);
    waitValue(g, run.released, run.n);
    settle();
    std::printf("  hidden: shown again, the next frame was presented after %.1f ms\n", msSince(t));
    check(msSince(t) < 100 && presentCalls >= calls + 1, "hidden: shown again, the next frame is presented at once");
    prompt(12);
    w = window();
    check(!w.blocked && stats(p).lastError == VK_SUCCESS, "hidden: the window takes frames again");

    // a present that failed shows nothing: the next does not wait for it
    run.frame(p, false);
    settle();
    rejects = 1;
    run.frame(p, false);
    settle();
    fake.hidden = true;
    calls = presentCalls;
    run.frame(p, false);
    settle();
    check(!rejects && presentCalls == calls + 1, "hidden: a present that failed is not waited for");

    // no gate: as without one
    VK(setGate(p, nullptr));
    const int told = fake.told, before = fake.asked;
    calls = presentCalls;
    prompt(5);
    check(presentCalls == calls + 10 && fake.told == told && fake.asked == before, "hidden: a gate taken back is not called");

    // the end
    VK(setGate(p, &gate));
    fake.hidden = false;
    prompt(2);
    fake.hidden = true;
    run.frame(p, true);
    ms(130);
    t = std::chrono::steady_clock::now();
    slngxPresenterDestroy(p);
    std::printf("  hidden: the end took %.1f ms\n", msSince(t));
    check(msSince(t) < 300 && value(g, run.released) == run.n, "hidden: the end does not wait for the window");
}

// A Reflex sleep the driver does not end: given up with an error after 5 s,
// and the presenter goes on. (Ended here after 8 s, so that a library that
// waits for good fails the check instead of hanging the test.)
void lateSleep(const Gpu& g, VkSurfaceKHR surface, Run& run)
{
    if (!(g.presenterBits & SLNGX_DEVICE_LOW_LATENCY2))
        return;
    SlngxPresenter* p = makePresenter(g, surface, g.presenterBits);
    for (int i = 0; i < 10; i++)
        run.frame(p, true);
    sl::FrameToken* token;
    SL(slGetNewFrameToken(token, nullptr));
    const auto t = std::chrono::steady_clock::now();
    sleepsUntil = t + std::chrono::seconds(8);
    sleeping = true;
    const sl::Result r = run.api.sleep(*token);
    sleeping = false;
    std::printf("  a Reflex sleep that does not end: %d after %.0f ms\n", (int)r, msSince(t));
    check(r == sl::Result::eErrorReflexAPI && msSince(t) > 4900 && msSince(t) < 5500,
        "late: a Reflex sleep the driver does not end is given up after 5 s, with an error");
    const uint64_t before = stats(p).realPresented;
    for (int i = 0; i < 10; i++)
        run.frame(p, true);
    VK(slngxPresenterPause(p));
    slngxPresenterResume(p);
    // the pause may release the last frame unshown
    check(stats(p).realPresented >= before + 9 && stats(p).lastError == VK_SUCCESS,
        "late: the presenter goes on after it");
    slngxPresenterDestroy(p);
}

// A copy still on the GPU after 1 s, and a frame whose `ready` never comes:
// the frame is released with no wait for the queue, and the ones after it
// are shown.
void lateCopy(const Gpu& g, VkSurfaceKHR surface, Run& run)
{
    SlngxPresenter* p = makePresenter(g, surface, g.presenterBits);
    for (int i = 0; i < 10; i++)
        run.frame(p, true);
    waitValue(g, run.released, run.n);
    // a frame is released before it is counted: a pause waits for that
    VK(slngxPresenterPause(p));
    slngxPresenterResume(p);
    const auto before = stats(p);
    int waitsBefore = queueWaits;
    lateCopies = 2;
    const auto t = std::chrono::steady_clock::now();
    for (int i = 0; i < 2; i++)
    {
        run.frame(p, true);
        waitValue(g, run.released, run.n);
    }
    std::printf("  two late copies: released after %.0f ms, %d waits for the queue\n", msSince(t), queueWaits - waitsBefore);
    check(lateCopies == 0 && msSince(t) < 2500 && queueWaits == waitsBefore,
        "late: a frame whose slot's copy still runs is released after 1 s, with no wait for the queue");
    run.frame(p, true);
    waitValue(g, run.released, run.n);
    waitsBefore = queueWaits;
    const auto t2 = std::chrono::steady_clock::now();
    VkSemaphore never = timeline(g);
    run.frame(p, true, never);
    waitValue(g, run.released, run.n);
    check(msSince(t2) < 1500 && queueWaits == waitsBefore,
        "late: a frame never ready is released after 1 s, with no wait for the queue");
    for (int i = 0; i < 10; i++)
        run.frame(p, true);
    waitValue(g, run.released, run.n);
    VK(slngxPresenterPause(p));
    slngxPresenterResume(p);
    const auto after = stats(p);
    check(after.framesSkipped == before.framesSkipped + 3 && after.realPresented == before.realPresented + 11 &&
            after.lastError == VK_SUCCESS,
        "late: the frames after it are shown");
    slngxPresenterDestroy(p);
    vkDestroySemaphore(g.dev, never, nullptr);
}

// The application's own lock around each present (Hook) and around what must
// not run beside one.
struct Hook
{
    std::mutex lock;
    int begun = 0, ended = 0, failed = 0;
    std::chrono::steady_clock::time_point from{};
    double presentMs = 0, longestMs = 0;

    static void begin(void* user)
    {
        auto* h = (Hook*)user;
        h->lock.lock();
        h->begun++;
        h->from = std::chrono::steady_clock::now();
    }
    static void end(void* user, VkResult r)
    {
        auto* h = (Hook*)user;
        const double ms = msSince(h->from);
        h->presentMs += ms, h->longestMs = std::max(h->longestMs, ms);
        h->ended++, h->failed += r < VK_SUCCESS;
        h->lock.unlock();
    }
};

// The hook around each present, and the present modes of a presenter that
// makes no frames.
void choices(const Gpu& g, VkSurfaceKHR surface, Run& run)
{
    SlngxPresenter* p = makePresenter(g, surface, g.presenterBits);
    const auto settle = [&] {
        waitValue(g, run.released, run.n);
        VK(slngxPresenterPause(p));
        slngxPresenterResume(p);
    };
    Hook h;
    const SlngxPresentHook hook{SLNGX_PRESENT_HOOK_VERSION, &h, Hook::begin, Hook::end};
    VK(slngxPresenterSetPresentHook(p, &hook));
    int calls = presentCalls;
    {
        std::atomic<bool> stop{false};
        int made = 0;
        double waitedMs = 0;
        std::thread memory([&] {
            VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            ai.allocationSize = 16u << 20;
            while (!stop)
            {
                VkDeviceMemory m;
                const auto t = std::chrono::steady_clock::now();
                {
                    std::lock_guard<std::mutex> l(h.lock);
                    waitedMs = std::max(waitedMs, msSince(t));
                    VK(vkAllocateMemory(g.dev, &ai, nullptr, &m));
                    vkFreeMemory(g.dev, m, nullptr);
                }
                made++;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        });
        for (int i = 0; i < 120; i++)
            run.frame(p, true);
        settle();
        stop = true;
        memory.join();
        std::printf("  hook: %d presents, %.3f ms each, the longest %.1f ms; %d allocations beside them, which waited %.1f ms at most\n",
            h.begun, h.presentMs / std::max(h.begun, 1), h.longestMs, made, waitedMs);
        check(h.begun == presentCalls - calls && h.ended == h.begun && h.begun > 200 && !h.failed,
            "hook: begun and ended around every present");
    }
    VK(slngxPresenterSetPresentHook(p, nullptr));
    const int before = h.begun;
    run.frame(p, true);
    settle();
    check(h.begun == before, "hook: taken away, it is not called");

    uint32_t n = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(g.pd, surface, &n, nullptr);
    std::vector<VkPresentModeKHR> offered(n);
    vkGetPhysicalDeviceSurfacePresentModesKHR(g.pd, surface, &n, offered.data());
    for (VkPresentModeKHR wanted : {VK_PRESENT_MODE_MAILBOX_KHR, VK_PRESENT_MODE_IMMEDIATE_KHR,
             VK_PRESENT_MODE_FIFO_RELAXED_KHR, VK_PRESENT_MODE_FIFO_KHR})
    {
        const bool has = std::find(offered.begin(), offered.end(), wanted) != offered.end();
        VkPresentModeKHR used, now;
        VK(slngxPresenterSetPresentMode(p, wanted, &used));
        run.frame(p, false);
        settle();
        const auto a = stats(p);
        const auto t = std::chrono::steady_clock::now();
        for (int i = 0; i < 300; i++)
            run.frame(p, false);
        settle();
        const double ms = msSince(t);
        const auto b = stats(p);
        VK(slngxPresenterGetPresentMode(p, &now));
        std::printf("  present mode %d (offered: %d): %d, 300 frames in %.0f ms (%.0f a second), %llu presented, %llu skipped, %llu reported shown\n",
            wanted, has, used, ms, 300e3 / ms, (unsigned long long)(b.realPresented - a.realPresented),
            (unsigned long long)(b.framesSkipped - a.framesSkipped), (unsigned long long)(b.realShown - a.realShown));
        check(used == (has ? wanted : VK_PRESENT_MODE_FIFO_KHR) && now == used && b.lastError == VK_SUCCESS,
            "modes: the one asked for where the window has it, FIFO where not");
        run.frame(p, true);
        settle();
        VK(slngxPresenterGetPresentMode(p, &now));
        check(now == VK_PRESENT_MODE_FIFO_KHR && stats(p).lastError == VK_SUCCESS, "modes: FIFO once a frame is generated");
    }
    slngxPresenterDestroy(p);
}

#ifdef _WIN32
// What Windows does to a window without the application's word: minimised
// (a surface of 0x0, which no swapchain may have), back again, dragged to
// another size, maximised.
void desktopWindow(const Gpu& g, VkSurfaceKHR surface, Run& run, HWND win)
{
    SlngxPresenter* p = makePresenter(g, surface, g.presenterBits);
    const auto go = [&](int n, const char* what) {
        const auto a = stats(p);
        const auto t0 = std::chrono::steady_clock::now();
        double longest = 0;
        for (int i = 0; i < n; i++)
        {
            const auto t = std::chrono::steady_clock::now();
            run.frame(p, true);
            longest = std::max(longest, msSince(t));
        }
        const double ms = msSince(t0);
        waitValue(g, run.released, run.n);
        const auto b = stats(p);
        std::printf("  %s: %d frames in %.0f ms, the longest %.1f; presented %llu, skipped %llu, swapchains %u, %ux%u, error %d\n",
            what, n, ms, longest, (unsigned long long)(b.realPresented - a.realPresented),
            (unsigned long long)(b.framesSkipped - a.framesSkipped), b.swapchainsMade - a.swapchainsMade, b.width, b.height,
            b.lastError);
        return b.realPresented - a.realPresented;
    };
    const auto client = [&] {
        RECT r;
        GetClientRect(win, &r);
        const auto s = stats(p);
        return s.width == (uint32_t)r.right && s.height == (uint32_t)r.bottom;
    };
    check(go(60, "shown") >= 58, "window: every frame presented");
    ShowWindow(win, SW_MINIMIZE);
    check(go(60, "minimised") == 0 && stats(p).lastError == VK_SUCCESS, "window: minimised, nothing presented and no error");
    ShowWindow(win, SW_RESTORE);
    check(go(60, "restored") >= 50 && client(), "window: presents again once it is back, at its size");
    ShowWindow(win, SW_MINIMIZE);
    go(5, "minimised again");
    VK(slngxPresenterPause(p));
    slngxPresenterResume(p);
    ShowWindow(win, SW_RESTORE);
    check(go(60, "restored after a pause") >= 50 && client(), "window: the same with a pause while minimised");
    for (int i = 0; i < 40; i++)
    {
        SDL_SetWindowSize(win, W + 8 * i, H + 4 * i); // no slngxPresenterResize: the driver's word alone
        run.frame(p, true);
    }
    check(go(30, "dragged") >= 25 && client(), "window: dragged to another size, the swapchain follows");
    ShowWindow(win, SW_MAXIMIZE);
    check(go(30, "maximised") >= 25 && client(), "window: maximised");
    ShowWindow(win, SW_RESTORE);
    go(30, "normal again");
    check(stats(p).lastError == VK_SUCCESS || stats(p).lastError == VK_ERROR_OUT_OF_DATE_KHR, "window: no error is left");
    slngxPresenterDestroy(p);
    ShowWindow(win, SW_MINIMIZE);
    SDL_PumpEvents();
    p = nullptr;
    const VkResult made = createPresenter(g, surface, g.presenterBits, &p);
    check(made == VK_NOT_READY && !p, "window: none is made while minimised, VK_NOT_READY");
    ShowWindow(win, SW_RESTORE);
    SDL_PumpEvents();
    p = makePresenter(g, surface, g.presenterBits);
    check(go(60, "made once it is back") >= 50 && client(), "window: one made once it is back presents");
    // two presents a frame, each for one refresh of the screen: not the first
    // presenter on this window and queue
    DEVMODEA screen{};
    screen.dmSize = sizeof(screen);
    if (EnumDisplaySettingsA(nullptr, ENUM_CURRENT_SETTINGS, &screen) && screen.dmDisplayFrequency > 1)
    {
        const auto t0 = std::chrono::steady_clock::now();
        go(60, "and then");
        const double ms = msSince(t0) / 60, held = 2000.0 / screen.dmDisplayFrequency;
        std::printf("  %.2f ms a frame, two refreshes are %.2f\n", ms, held);
        check(ms > held * 0.8, "window: a later presenter is held to the screen's rate");
    }
    slngxPresenterDestroy(p);
}

// Dragged to another size again and again, a swapchain for each: a driver that
// is given the old one may show a frame or two a second from then on, until
// the application presents nothing for seconds.
void drags(const Gpu& g, VkSurfaceKHR surface, Run& run, HWND win, int rounds, uint32_t bits)
{
    SlngxPresenter* p = makePresenter(g, surface, bits);
    double slowest = 0;
    int done = 0;
    const auto start = std::chrono::steady_clock::now();
    while (done < rounds && slowest < 100)
    {
        for (int i = 0; i < 40; i++)
        {
            SDL_SetWindowSize(win, W + 8 * i, H + 4 * i);
            run.frame(p, true);
        }
        const auto t = std::chrono::steady_clock::now();
        for (int i = 0; i < 6; i++)
            run.frame(p, true);
        slowest = std::max(slowest, msSince(t) / 6);
        done++;
    }
    std::printf("  %d drags in %.0f s, %u swapchains, %.1f ms a frame after the slowest\n", done, msSince(start) / 1000,
        stats(p).swapchainsMade, slowest);
    check(slowest < 100, "drags: the frame rate is back after each");
    slngxPresenterDestroy(p);
}
#endif

} // namespace

// The library's calls come here first (the executable's symbols do), and go
// on to the loader's.
extern "C" __attribute__((visibility("default"))) VkResult vkAcquireNextImageKHR(
    VkDevice dev, VkSwapchainKHR swapchain, uint64_t timeout, VkSemaphore semaphore, VkFence fence, uint32_t* index)
{
    static const auto next = (PFN_vkAcquireNextImageKHR)dlsym(RTLD_NEXT, "vkAcquireNextImageKHR");
    if (images == 0)
        return VK_NOT_READY;
    const VkResult r = next(dev, swapchain, timeout, semaphore, fence, index);
    if ((r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR) && images > 0)
        images--;
    return r;
}

extern "C" __attribute__((visibility("default"))) VkResult vkQueuePresentKHR(VkQueue queue, const VkPresentInfoKHR* info)
{
    static const auto next = (PFN_vkQueuePresentKHR)dlsym(RTLD_NEXT, "vkQueuePresentKHR");
    presentCalls++;
    const VkResult r = next(queue, info);
    if (r != VK_SUCCESS || rejects <= 0)
        return r;
    rejects--;
    return VK_ERROR_OUT_OF_DATE_KHR;
}

extern "C" __attribute__((visibility("default"))) VkResult vkWaitSemaphores(
    VkDevice dev, const VkSemaphoreWaitInfo* info, uint64_t timeout)
{
    static const auto next = (PFN_vkWaitSemaphores)dlsym(RTLD_NEXT, "vkWaitSemaphores");
    if (!sleeping || std::chrono::steady_clock::now() >= sleepsUntil)
        return next(dev, info, timeout);
    std::this_thread::sleep_for(std::chrono::nanoseconds(timeout));
    return VK_TIMEOUT;
}

extern "C" __attribute__((visibility("default"))) VkResult vkWaitForFences(
    VkDevice dev, uint32_t count, const VkFence* fences, VkBool32 all, uint64_t timeout)
{
    static const auto next = (PFN_vkWaitForFences)dlsym(RTLD_NEXT, "vkWaitForFences");
    if (count != 1 || timeout != 1000000000ull || lateCopies <= 0)
        return next(dev, count, fences, all, timeout);
    lateCopies--;
    std::this_thread::sleep_for(std::chrono::nanoseconds(timeout));
    return VK_TIMEOUT;
}

extern "C" __attribute__((visibility("default"))) VkResult vkQueueWaitIdle(VkQueue queue)
{
    static const auto next = (PFN_vkQueueWaitIdle)dlsym(RTLD_NEXT, "vkQueueWaitIdle");
    queueWaits++;
    return next(queue);
}

int main(int argc, char** argv)
{
    const bool swapMode = argc > 1 && !std::strcmp(argv[1], "swap");
    const bool blockedMode = argc > 1 && !std::strcmp(argv[1], "blocked");
    const bool hiddenMode = argc > 1 && !std::strcmp(argv[1], "hidden");
    const bool lateMode = argc > 1 && !std::strcmp(argv[1], "late");
    const bool choicesMode = argc > 1 && !std::strcmp(argv[1], "choices");
    const bool windowMode = argc > 1 && !std::strcmp(argv[1], "window"); // Windows only
    const bool dragMode = argc > 1 && !std::strcmp(argv[1], "drag");       // the same; "drag 200": so many rounds
    const bool part = blockedMode || hiddenMode || lateMode || choicesMode || windowMode || dragMode;
    const int frames = argc > 1 && !swapMode && !part ? std::atoi(argv[1]) : 240;
#ifdef _WIN32
    if (takeImport("vkAcquireNextImageKHR", (void*)vkAcquireNextImageKHR) +
            takeImport("vkQueuePresentKHR", (void*)vkQueuePresentKHR) +
            takeImport("vkWaitSemaphores", (void*)vkWaitSemaphores) +
            takeImport("vkWaitForFences", (void*)vkWaitForFences) +
            takeImport("vkQueueWaitIdle", (void*)vkQueueWaitIdle) != 5)
        return 1;
#else
    if (windowMode || dragMode)
    {
        std::fprintf(stderr, "%s: on Windows only\n", argv[1]);
        return 2;
    }
#endif
    if (!SDL_Init(SDL_INIT_VIDEO))
    {
        std::fprintf(stderr, "SDL_Init: %s\n", SDL_GetError());
        return 2;
    }
    SDL_Window* win = SDL_CreateWindow("sl-ngx presenter test [AUTOMATION - DO NOT TOUCH]", W, H,
        SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE);
    if (!win)
    {
        std::fprintf(stderr, "window: %s\n", SDL_GetError());
        return 2;
    }

    sl::Preferences pref{};
    pref.logLevel = sl::LogLevel::eDefault;
    pref.logMessageCallback = logMessage;
    pref.pathToLogsAndData = L"/tmp";
    pref.flags = sl::PreferenceFlags::eUseManualHooking;
    pref.engine = sl::EngineType::eCustom;
    pref.engineVersion = "1.0";
    pref.projectId = "a0f57b54-1daf-4934-90ae-c4035c19df04";
    pref.renderAPI = sl::RenderAPI::eVulkan;
    SL(slInit(pref, sl::kSDKVersion));

    // the instance: SDL's, the presenter's (from the requirements, probed
    // on a first instance) and validation
    Gpu g{};
    std::vector<std::string> iext;
    Uint32 sdlN = 0;
    const char* const* sdlE = SDL_Vulkan_GetInstanceExtensions(&sdlN);
    for (Uint32 i = 0; i < sdlN; i++)
        iext.emplace_back(sdlE[i]);
    const bool validation = hasLayer("VK_LAYER_KHRONOS_validation");
    // the layer's settings (sync and thread-safety validation) need its VK_EXT_layer_settings
    bool layerSettings = false;
    if (validation)
    {
        iext.emplace_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        uint32_t n = 0;
        vkEnumerateInstanceExtensionProperties("VK_LAYER_KHRONOS_validation", &n, nullptr);
        std::vector<VkExtensionProperties> e(n);
        vkEnumerateInstanceExtensionProperties("VK_LAYER_KHRONOS_validation", &n, e.data());
        for (auto& x : e)
            layerSettings |= !std::strcmp(x.extensionName, VK_EXT_LAYER_SETTINGS_EXTENSION_NAME);
    }
    VkDebugUtilsMessengerCreateInfoEXT mi{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
    mi.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT;
    mi.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT;
    mi.pfnUserCallback = onValidation;
    auto makeInstance = [&](bool withLayer) {
        std::vector<const char*> names;
        for (auto& e : iext)
            names.push_back(e.c_str());
        if (withLayer && layerSettings)
            names.push_back(VK_EXT_LAYER_SETTINGS_EXTENSION_NAME);
        const char* layer = "VK_LAYER_KHRONOS_validation";
        VkBool32 on = VK_TRUE;
        VkLayerSettingEXT settings[] = {
            {layer, "validate_sync", VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &on},
            {layer, "thread_safety", VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &on},
        };
        VkLayerSettingsCreateInfoEXT ls{VK_STRUCTURE_TYPE_LAYER_SETTINGS_CREATE_INFO_EXT};
        ls.settingCount = 2;
        ls.pSettings = settings;
        // the messenger from the start, so that instance creation's own errors count
        mi.pNext = withLayer && layerSettings ? &ls : nullptr;
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ci.pNext = withLayer ? (const void*)&mi : nullptr;
        ci.pApplicationInfo = &app;
        ci.enabledLayerCount = withLayer ? 1 : 0;
        ci.ppEnabledLayerNames = &layer;
        ci.enabledExtensionCount = (uint32_t)names.size();
        ci.ppEnabledExtensionNames = names.data();
        VkInstance inst;
        VK(vkCreateInstance(&ci, nullptr, &inst));
        return inst;
    };
    auto nvidia = [](VkInstance inst) {
        uint32_t n = 8;
        VkPhysicalDevice pds[8];
        vkEnumeratePhysicalDevices(inst, &n, pds);
        for (uint32_t i = 0; i < n; i++)
        {
            VkPhysicalDeviceProperties p;
            vkGetPhysicalDeviceProperties(pds[i], &p);
            if (p.vendorID == 0x10de)
                return pds[i];
        }
        return (VkPhysicalDevice)VK_NULL_HANDLE;
    };
    VkInstance probe = makeInstance(false);
    VkPhysicalDevice probePd = nvidia(probe);
    if (!probePd)
    {
        std::fprintf(stderr, "no NVIDIA device\n");
        return 2;
    }
    sl::VulkanInfo vk{};
    vk.instance = probe;
    vk.physicalDevice = probePd;
    SL(slSetVulkanInfo(vk));
    sl::FeatureRequirements req{};
    SL(slGetFeatureRequirements(sl::kFeatureDLSS_G, req));
    std::vector<std::string> dext{VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    for (uint32_t i = 0; i < req.vkNumInstanceExtensions; i++)
        iext.emplace_back(req.vkInstanceExtensions[i]);
    for (uint32_t i = 0; i < req.vkNumDeviceExtensions; i++)
        dext.emplace_back(req.vkDeviceExtensions[i]);
    // bufferDeviceAddress is core in 1.2 (as the KHR extension): the EXT one may not sit beside it
    for (auto it = dext.begin(); it != dext.end(); ++it)
        if (*it == VK_EXT_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME)
        {
            dext.erase(it);
            break;
        }
    check(req.vkNumGraphicsQueuesRequired == 1, "frame generation asks for one more graphics queue");
    vkDestroyInstance(probe, nullptr);

    g.instance = makeInstance(validation);
    VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
    if (validation)
    {
        auto create = (PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr(g.instance,
            "vkCreateDebugUtilsMessengerEXT");
        mi.pNext = nullptr;
        VK(create(g.instance, &mi, nullptr, &messenger));
    }
    std::printf("validation layer: %s\n",
        !validation ? "not installed" : layerSettings ? "on (sync, thread safety)" : "on (no VK_EXT_layer_settings: default checks)");
    g.pd = nvidia(g.instance);
    VkSurfaceKHR surface;
    if (!SDL_Vulkan_CreateSurface(win, g.instance, nullptr, &surface))
    {
        std::fprintf(stderr, "surface: %s\n", SDL_GetError());
        return 2;
    }
    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(g.pd, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qf(nq);
    vkGetPhysicalDeviceQueueFamilyProperties(g.pd, &nq, qf.data());
    if (qf[0].queueCount < 2)
    {
        std::fprintf(stderr, "family 0 has one queue\n");
        return 2;
    }

    if (swapMode)
    {
        // NGX starts on any device it is given (even one with the swapchain
        // alone, or another vendor's): a project id it refuses keeps it from
        // starting, the case of a device NGX did not start on
        slShutdown();
        pref.projectId = "not-a-project-id";
        SL(slInit(pref, sl::kSDKVersion));
        auto bareDevice = [&] {
            VkPhysicalDeviceVulkan12Features f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
            f.timelineSemaphore = VK_TRUE;
            const char* ext = VK_KHR_SWAPCHAIN_EXTENSION_NAME;
            float prio[2] = {1.0f, 1.0f};
            VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
            q.queueFamilyIndex = 0;
            q.queueCount = 2;
            q.pQueuePriorities = prio;
            VkDeviceCreateInfo ci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
            ci.pNext = &f;
            ci.queueCreateInfoCount = 1;
            ci.pQueueCreateInfos = &q;
            ci.enabledExtensionCount = 1;
            ci.ppEnabledExtensionNames = &ext;
            VkDevice d;
            VK(vkCreateDevice(g.pd, &ci, nullptr, &d));
            return d;
        };
        vk.instance = g.instance;
        vk.physicalDevice = g.pd;
        vk.device = bareDevice();
        const sl::Result started = slSetVulkanInfo(vk);
        std::printf("  slSetVulkanInfo with a project id NGX refuses: %d\n", (int)started);
        if (started == sl::Result::eOk)
        {
            std::fprintf(stderr, "NGX started anyway: the case cannot be made here\n");
            return 2;
        }
        SlngxPresenter* a = makePresenter(g, surface, 0);
        vk.device = bareDevice();
        slSetVulkanInfo(vk);
        SlngxPresenterStats st{SLNGX_PRESENTER_VERSION};
        check(slngxPresenterGetStats(a, &st) == VK_ERROR_DEVICE_LOST,
            "a new device ends the presenter where NGX did not start on the old one");
        slngxPresenterDestroy(a);
        check(validationErrors == 0, "the validation layer reported no error");
        std::printf("%s: %d check(s) failed\n", failures ? "FAILED" : "PASSED", failures);
        return failures ? 1 : 0;
    }

    // the device: what the requirements named, each with its feature
    auto has = [&](const char* name) {
        for (auto& e : dext)
            if (e == name)
                return true;
        return false;
    };
    VkPhysicalDeviceSwapchainMaintenance1FeaturesKHR fm1{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SWAPCHAIN_MAINTENANCE_1_FEATURES_KHR};
    VkPhysicalDevicePresentTimingFeaturesEXT ft{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_TIMING_FEATURES_EXT};
    VkPhysicalDevicePresentWait2FeaturesKHR fw2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_2_FEATURES_KHR};
    VkPhysicalDevicePresentId2FeaturesKHR fi2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_2_FEATURES_KHR};
    VkPhysicalDevicePresentIdFeaturesKHR fi{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.timelineSemaphore = f12.bufferDeviceAddress = f12.descriptorIndexing = VK_TRUE;
    void* chain = nullptr;
    auto link = [&](auto& s, const char* ext) {
        if (!has(ext))
            return false;
        s.pNext = chain;
        chain = &s;
        return true;
    };
    if (link(fm1, "VK_KHR_swapchain_maintenance1"))
        fm1.swapchainMaintenance1 = VK_TRUE, g.presenterBits |= SLNGX_DEVICE_SWAPCHAIN_MAINTENANCE1;
    if (link(ft, "VK_EXT_present_timing"))
        ft.presentTiming = VK_TRUE, g.presenterBits |= SLNGX_DEVICE_PRESENT_TIMING;
    if (link(fw2, "VK_KHR_present_wait2"))
        fw2.presentWait2 = VK_TRUE, g.presenterBits |= SLNGX_DEVICE_PRESENT_WAIT2;
    if (link(fi2, "VK_KHR_present_id2"))
        fi2.presentId2 = VK_TRUE, g.presenterBits |= SLNGX_DEVICE_PRESENT_ID2;
    if (link(fi, VK_KHR_PRESENT_ID_EXTENSION_NAME))
        fi.presentId = VK_TRUE;
    if (has(VK_NV_LOW_LATENCY_2_EXTENSION_NAME) && has(VK_KHR_PRESENT_ID_EXTENSION_NAME))
        g.presenterBits |= SLNGX_DEVICE_LOW_LATENCY2;
    f12.pNext = chain;
    std::vector<const char*> dnames;
    for (auto& e : dext)
        dnames.push_back(e.c_str());
    float prio[2] = {1.0f, 1.0f};
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = 0;
    qci.queueCount = 2;
    qci.pQueuePriorities = prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f12;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = (uint32_t)dnames.size();
    dci.ppEnabledExtensionNames = dnames.data();
    VK(vkCreateDevice(g.pd, &dci, nullptr, &g.dev));
    vkGetDeviceQueue(g.dev, 0, 0, &g.queue);
    std::printf("device extensions:");
    for (auto& e : dext)
        std::printf(" %s", e.c_str());
    std::printf("\npresenter bits %#x\n", g.presenterBits);

    vk.instance = g.instance;
    vk.physicalDevice = g.pd;
    vk.device = g.dev;
    SL(slSetVulkanInfo(vk));
    sl::AdapterInfo adapter{};
    if (slIsFeatureSupported(sl::kFeatureReflex, adapter) != sl::Result::eOk)
    {
        std::fprintf(stderr, "Reflex not supported here\n");
        return 2;
    }
    Api api{};
    SL(slGetFeatureFunction(sl::kFeatureReflex, "slReflexSetOptions", (void*&)api.setOptions));
    SL(slGetFeatureFunction(sl::kFeatureReflex, "slReflexSleep", (void*&)api.sleep));
    SL(slGetFeatureFunction(sl::kFeatureReflex, "slReflexGetState", (void*&)api.getState));
    SL(slGetFeatureFunction(sl::kFeaturePCL, "slPCLSetMarker", (void*&)api.marker));

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VK(vkCreateCommandPool(g.dev, &pci, nullptr, &g.pool));
    FrameSet sets[kSets];
    for (auto& s : sets)
        makeSet(g, s);
    Run run{g, api, sets, timeline(g), timeline(g)};

    // Reflex off: the sleep must not wait
    {
        sl::ReflexOptions o{};
        SL(api.setOptions(o));
        SlngxPresenter* p = makePresenter(g, surface, g.presenterBits);
        sl::FrameToken* token;
        SL(slGetNewFrameToken(token, nullptr));
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 10; i++)
            SL(api.sleep(*token));
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("  10 sleeps with Reflex off: %.2f ms\n", ms);
        check(ms < 5, "Reflex off: slReflexSleep returns at once");
        slngxPresenterDestroy(p);
    }

    sl::ReflexOptions o{};
    o.mode = sl::ReflexMode::eLowLatency;
    SL(api.setOptions(o));

    if (!part || blockedMode)
        blockedWindow(g, surface, run);
    if (!part || hiddenMode)
        hiddenWindow(g, surface, run);
    if (!part || lateMode)
    {
        lateSleep(g, surface, run);
        lateCopy(g, surface, run);
    }
    if (!part || choicesMode)
        choices(g, surface, run);
#ifdef _WIN32
    if (!part || windowMode)
    {
        desktopWindow(g, surface, run, win);
        SDL_SetWindowSize(win, W, H);
        SDL_PumpEvents();
    }
    if (!part || dragMode)
    {
        const bool plain = dragMode && !std::strcmp(argv[argc - 1], "plain");
        const int rounds = dragMode && argc > 2 ? std::atoi(argv[2]) : 0;
        drags(g, surface, run, win, rounds > 0 ? rounds : 25,
            plain ? g.presenterBits & SLNGX_DEVICE_LOW_LATENCY2 : g.presenterBits);
        SDL_SetWindowSize(win, W, H);
        SDL_PumpEvents();
    }
#endif
    if (part)
    {
        std::printf("%d failure(s), %d validation error(s)\n", failures, (int)validationErrors);
        SL(slShutdown());
        return failures || validationErrors ? 1 : 0;
    }

    // the viewer's configuration: VK_NV_low_latency2 alone, the images held
    // in TRANSFER_SRC_OPTIMAL, a fresh presenter whose first frames come
    // without a generated image, then a frame number that repeats (a frame
    // token the application could not get)
    if (g.presenterBits & SLNGX_DEVICE_LOW_LATENCY2)
    {
        const int errorsBefore = validationErrors;
        SlngxPresenter* v = makePresenter(g, surface, SLNGX_DEVICE_LOW_LATENCY2);
        run.held = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        for (int i = 0; i < 6; i++)
            run.frame(v, false);
        for (int i = 0; i < 30; i++)
            run.frame(v, true);
        run.fixedFrame = 0;
        for (int i = 0; i < 10; i++)
            run.frame(v, true);
        run.fixedFrame = -1;
        for (int i = 0; i < 10; i++)
            run.frame(v, true);
        VK(slngxPresenterPause(v));
        auto sv = stats(v);
        print("viewer configuration", sv);
        // the pause may release the last frame unshown
        check(sv.realPresented + sv.framesSkipped == 56 && sv.realPresented >= 55 &&
                sv.generatedPresented <= 50 && sv.generatedPresented + 6 >= sv.realPresented,
            "viewer configuration: every frame presented, the generated ones too");
        check(validationErrors == errorsBefore, "viewer configuration: no validation error (repeated frame numbers too)");
        slngxPresenterResume(v);
        slngxPresenterDestroy(v);
        run.held = kHeld;
    }

    // a Reflex frame limit is per rendered frame: two presents each
    {
        sl::ReflexOptions lim = o;
        // 10 rendered frames a second: slower than a FIFO pair even where the
        // compositor halves the rate (a workspace not on screen)
        lim.frameLimitUs = 100000;
        SL(api.setOptions(lim));
        SlngxPresenter* q = makePresenter(g, surface, g.presenterBits);
        for (int i = 0; i < 30; i++)
            run.frame(q, true);
        VK(slngxPresenterPause(q));
        auto sq = stats(q);
        print("frame limit 100 ms", sq);
        check(sq.intervalMs > 85 && sq.intervalMs < 130, "a 100 ms frame limit gives 100 ms rendered frames");
        check(sq.generatedPresented + 1 >= sq.realPresented, "a frame limit drops no generated frame");
        slngxPresenterResume(q);
        slngxPresenterDestroy(q);
        SL(api.setOptions(o));
    }

    // the contract's error codes
    {
        SlngxPresenterDesc d{SLNGX_PRESENTER_VERSION + 1};
        d.surface = surface;
        d.queueIndex = 1;
        d.width = W, d.height = H;
        d.format = VK_FORMAT_B8G8R8A8_UNORM;
        d.colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
        SlngxPresenter* x = nullptr;
        check(slngxPresenterCreate(&d, &x) == VK_ERROR_INCOMPATIBLE_DRIVER && !x,
            "create: another version answers VK_ERROR_INCOMPATIBLE_DRIVER");
        d.version = SLNGX_PRESENTER_VERSION;
        d.format = VK_FORMAT_R8_UNORM;
        check(slngxPresenterCreate(&d, &x) == VK_ERROR_FORMAT_NOT_SUPPORTED && !x,
            "create: a format the surface lacks answers VK_ERROR_FORMAT_NOT_SUPPORTED");
        d.format = VK_FORMAT_B8G8R8A8_UNORM;
        d.queueIndex = 99;
        check(slngxPresenterCreate(&d, &x) == VK_ERROR_INITIALIZATION_FAILED && !x,
            "create: no such queue answers VK_ERROR_INITIALIZATION_FAILED");
    }

    SlngxPresenter* p = makePresenter(g, surface, g.presenterBits);
    const uint64_t nAtP = run.n, timeoutsAtP = run.timeouts;
    {
        SlngxPresenterDesc d{SLNGX_PRESENTER_VERSION};
        d.surface = surface;
        d.queueIndex = 1;
        d.width = W, d.height = H;
        d.format = VK_FORMAT_B8G8R8A8_UNORM;
        d.colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
        SlngxPresenter* x = nullptr;
        check(slngxPresenterCreate(&d, &x) == VK_ERROR_INITIALIZATION_FAILED && !x,
            "create: a second presenter answers VK_ERROR_INITIALIZATION_FAILED");
        // refused before any Vulkan call: the image handle is never used
        SlngxPresentFrame f{SLNGX_PRESENTER_VERSION};
        f.real.image = reinterpret_cast<VkImage>(uintptr_t(1));
        f.real.layout = kHeld;
        f.real.width = 0, f.real.height = H;
        f.ready = run.ready;
        check(slngxPresent(p, &f, 0) == VK_ERROR_INITIALIZATION_FAILED, "a frame of size zero is refused");
        f.real.width = W;
        f.real.layout = VK_IMAGE_LAYOUT_UNDEFINED;
        check(slngxPresent(p, &f, 0) == VK_ERROR_INITIALIZATION_FAILED, "a frame in an undefined layout is refused");
        f.real.layout = kHeld;
        const std::vector<SlngxPresentImage> many(SLNGX_MULTI_MAX + 1, f.real);
        SlngxPresentFrames fs{SLNGX_MULTI_VERSION};
        fs.generatedCount = (uint32_t)many.size();
        fs.generated = many.data();
        fs.real = f.real;
        fs.ready = f.ready;
        check(slngxPresentMulti(p, &fs, 0) == VK_ERROR_INITIALIZATION_FAILED, "more generated frames than SLNGX_MULTI_MAX are refused");
    }

    // 1. generated and real
    for (int i = 0; i < frames; i++)
        run.frame(p, true);
    VK(slngxPresenterPause(p)); // every frame handed over presented (or skipped)
    auto s1 = stats(p);
    slngxPresenterResume(p);
    print("generated + real", s1);
    check(s1.generatedPresented == s1.realPresented && s1.realPresented + s1.framesSkipped == (uint64_t)frames,
        "generated + real: both presented for every frame");
    // 2. real alone
    for (int i = 0; i < 30; i++)
        run.frame(p, false);
    VK(slngxPresenterPause(p));
    auto s2 = stats(p);
    slngxPresenterResume(p);
    print("real alone", s2);
    check(s2.generatedPresented == s1.generatedPresented, "a frame without a generated image presents once");
    // 2a. two to five generated frames for a rendered one, then one again
    for (uint32_t count = 2; count <= SLNGX_MULTI_MAX + 1; count++)
    {
        const uint32_t each = count > SLNGX_MULTI_MAX ? 1 : count;
        run.several = each;
        for (int i = 0; i < 30; i++)
            run.frame(p, true);
        run.several = 0;
        VK(slngxPresenterPause(p));
        const auto s = stats(p);
        slngxPresenterResume(p);
        print(("generated: " + std::to_string(each)).c_str(), s);
        const uint64_t real = s.realPresented - s2.realPresented;
        check(s.generatedPresented - s2.generatedPresented == each * real && real + s.framesSkipped - s2.framesSkipped == 30,
            "several generated: all of them presented with every frame");
        s2 = s;
    }
    // 2b. the pace: frames faster than the presenter wait in slngxPresent
    // and its queue; paced, they start once the frame before is taken and
    // are taken without waiting, at the same rate; a slow application is
    // not paced
    {
        auto timed = [&](int count, bool paced, uint32_t workMs) {
            run.pace = paced;
            run.workMs = workMs;
            run.handedMs = run.pacedMs = 0;
            for (int i = 0; i < count; i++)
                run.frame(p, true);
            run.pace = false;
            run.workMs = 0;
            return std::make_pair(run.handedMs / count, run.pacedMs / count);
        };
        timed(40, false, 0); // the averages settle
        auto [freeHand, freePace] = timed(60, false, 0);
        auto free = pace(p);
        const float freeInterval = stats(p).intervalMs;
        std::printf("unpaced: hand-over %.2f ms, queued %.2f ms, idle %.2f ms, ready wait %.2f ms, pacing %u, "
                    "interval %.2f ms\n",
            freeHand, free.queuedMs, free.idleMs, free.readyWaitMs, free.pacing, freeInterval);
        check(free.pacing == 1 && free.queuedMs > 2, "frames faster than the presenter: it sets the pace");
        check(freeHand > 2, "unpaced: the hand-over waits for the presenter");
        const uint64_t timeoutsBefore = free.paceTimeouts;
        auto [pacedHand, pacedPace] = timed(60, true, 0);
        auto paced = pace(p);
        const float pacedInterval = stats(p).intervalMs;
        std::printf("paced: hand-over %.2f ms, pace %.2f ms, queued %.2f ms, idle %.2f ms, ready wait %.2f ms, "
                    "pacing %u, interval %.2f ms, timeouts %llu\n",
            pacedHand, pacedPace, paced.queuedMs, paced.idleMs, paced.readyWaitMs, paced.pacing, pacedInterval,
            (unsigned long long)(paced.paceTimeouts - timeoutsBefore));
        check(paced.pacing == 1, "paced: the presenter still sets the pace");
        check(pacedHand < 1, "paced: the hand-over does not wait");
        check(pacedPace > 2, "paced: the wait is before the frame");
        check(paced.paceTimeouts == timeoutsBefore, "paced: no pace timed out");
        check(pacedInterval > freeInterval * 0.9f && pacedInterval < freeInterval * 1.1f,
            "paced: the presenter's frame rate stays");
        // paced, then no frame handed over (and no pause): one pace waits
        // its bound, the next ones not at all
        {
            sl::FrameToken* token;
            SL(slGetNewFrameToken(token, nullptr));
            const uint32_t never = (uint32_t)*token + 1; // waits for *token, never handed over
            auto waited = [&] {
                const auto t = std::chrono::steady_clock::now();
                const VkResult r = slngxPresenterPace(p, never, 100000000ull);
                return std::make_pair(r, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
            };
            auto [r1, first] = waited();
            auto [r2, second] = waited();
            auto [r3, third] = waited();
            auto stalled = pace(p);
            std::printf("stalled: pace %.2f, %.2f, %.2f ms, pacing %u\n", first, second, third, stalled.pacing);
            check(r1 == VK_TIMEOUT && first > pacedInterval, "stalled: the first pace waits its bound");
            check(r2 == VK_SUCCESS && r3 == VK_SUCCESS && second < 1 && third < 1 && stalled.pacing == 0,
                "stalled: then no pace until frames queue again");
        }
        // an application slower than the presenter (a frame's work longer
        // than two of its intervals)
        const uint32_t slow = (uint32_t)(freeInterval * 2) + 5;
        timed(20, true, slow);
        auto [slowHand, slowPace] = timed(10, true, slow);
        auto behind = pace(p);
        std::printf("slow: pace %.2f ms, idle %.2f ms, pacing %u\n", slowPace, behind.idleMs, behind.pacing);
        check(behind.pacing == 0 && slowPace < 1, "a slower application: no pace");
        // after a pause, frames faster than the presenter: no pace before
        // ten of them would have turned it on (the averages, the frame
        // interval's too, settle first)
        VK(slngxPresenterPause(p));
        slngxPresenterResume(p);
        int queuedAt = -1, pacedAt = -1;
        for (int i = 0; i < 40 && pacedAt < 0; i++)
        {
            timed(1, false, 0);
            const auto s = pace(p);
            if (queuedAt < 0 && s.queuedMs > 2 && s.idleMs < 0.5 && s.readyWaitMs < 0.5)
                queuedAt = i;
            if (s.pacing)
                pacedAt = i;
        }
        std::printf("resumed: frames queue from frame %d, the pace from frame %d\n", queuedAt, pacedAt);
        check(queuedAt >= 0 && pacedAt - queuedAt >= 9, "resumed: no pace before ten frames would have turned it on");
        (void)freePace;
        (void)slowHand;
    }
    // 3. pause, a device-wide wait, resume
    VK(slngxPresenterPause(p));
    check(value(g, run.released) == run.n, "pause: every frame handed over is released");
    {
        // paused: a valid frame is not taken (refused before any Vulkan
        // call, so the release stays ours, unsignalled); a PREINITIALIZED
        // image is not valid (a barrier cannot bring it back to that layout)
        FrameSet& s = sets[(run.n + 1) % kSets];
        SlngxPresentFrame f{SLNGX_PRESENTER_VERSION};
        f.frame = 1000000;
        f.real = {s.image[1], kHeld, W, H};
        f.ready = run.ready;
        f.readyValue = run.n;
        f.released = run.released;
        f.releasedValue = run.n + 1;
        check(slngxPresent(p, &f, 0) == VK_NOT_READY, "paused: a frame answers VK_NOT_READY");
        f.real.layout = VK_IMAGE_LAYOUT_PREINITIALIZED;
        check(slngxPresent(p, &f, 0) == VK_ERROR_INITIALIZATION_FAILED, "a frame in the preinitialized layout is refused");
        check(value(g, run.released) == run.n, "paused: a refused frame is not released");
    }
    VK(vkDeviceWaitIdle(g.dev));
    slngxPresenterResume(p);
    // 3b. pause straight after a frame: the presenter's thread is done with
    // a frame once it has submitted its copy, which may still run
    {
        int missed = 0;
        for (int i = 0; i < 100; i++)
        {
            run.frame(p, true);
            VK(slngxPresenterPause(p));
            missed += value(g, run.released) != run.n;
            slngxPresenterResume(p);
        }
        std::printf("  pause straight after a frame: %d of 100 not released at its return\n", missed);
        check(missed == 0, "pause straight after a frame: the frame is released when it returns");
    }
    for (int i = 0; i < 30; i++)
        run.frame(p, true);
    // 4. resize
    SDL_SetWindowSize(win, W * 3 / 2, H * 3 / 2);
    SDL_PumpEvents();
    slngxPresenterResize(p, W * 3 / 2, H * 3 / 2);
    for (int i = 0; i < 60; i++)
    {
        SDL_PumpEvents();
        run.frame(p, true);
    }
    auto s4 = stats(p);
    print("after resize", s4);
    check(s4.swapchainsMade >= 2, "resize: the swapchain is remade");
    // 5. a frame whose ready never comes, while the frame before is on the GPU
    VkSemaphore never = timeline(g);
    const uint64_t skippedBefore = stats(p).framesSkipped;
    run.frame(p, true);
    run.frame(p, true, never);
    for (int i = 0; i < 10; i++)
        run.frame(p, true);
    waitValue(g, run.released, run.n);
    auto s5 = stats(p);
    print("after a frame never ready", s5);
    check(s5.framesSkipped == skippedBefore + 1, "a frame never ready is skipped, and released");
    // an unbounded wait to hand over (UINT64_MAX) waits, with a frame queued behind one never ready
    {
        const uint64_t timeoutsBefore = run.timeouts;
        run.frame(p, true, never);
        run.frame(p, true);
        VkResult r = run.frame(p, true, VK_NULL_HANDLE, UINT64_MAX);
        check(r == VK_SUCCESS && run.timeouts == timeoutsBefore, "a UINT64_MAX hand-over waits until taken");
        waitValue(g, run.released, run.n);
    }
    // the totals
    VK(slngxPresenterPause(p));
    auto all = stats(p);
    print("totals", all);
    check(all.framesAccepted + (run.timeouts - timeoutsAtP) == run.n - nAtP,
        "every frame was taken or released by the caller");
    check(run.timeouts == 0, "no hand-over timed out");
    check(all.framesAccepted == all.realPresented + all.framesSkipped, "every frame taken was presented or skipped");
    check(all.lastError == VK_SUCCESS, "no present failed");
    check(all.lowLatency == 1, "VK_NV_low_latency2 is on the swapchain");
    check(all.latencyReports > 0, "Reflex returns latency reports");
    check(all.copyGpuMs > 0, "the copies' GPU time is measured");
    {
        sl::ReflexState rs{};
        SL(api.getState(rs));
        uint32_t filled = 0;
        for (auto& r : rs.frameReport)
            filled += r.gpuRenderEndTime != 0;
        std::printf("  slReflexGetState: available %d, %u reports with GPU times\n", rs.lowLatencyAvailable, filled);
        check(rs.lowLatencyAvailable && filled > 0, "slReflexGetState fills frame reports");
    }
    slngxPresenterResume(p);
    // a hand-over that may not wait, while a frame waits for one never ready
    {
        run.frame(p, true, never);
        run.frame(p, true);
        const uint64_t timeoutsBefore = run.timeouts;
        VkResult r = run.frame(p, true, VK_NULL_HANDLE, 0);
        check(r == VK_TIMEOUT && run.timeouts == timeoutsBefore + 1,
            "a hand-over with timeout 0 while a frame waits answers VK_TIMEOUT");
        waitValue(g, run.released, run.n);
        check(run.frame(p, true) == VK_SUCCESS && stats(p).lastError == VK_SUCCESS,
            "after a VK_TIMEOUT the next frame is taken");
    }
    // 6. destroy with frames queued
    run.frame(p, true);
    run.frame(p, true);
    slngxPresenterDestroy(p);
    check(value(g, run.released) == run.n, "destroy: every frame handed over is released");

    // the shown counts come in with no frame after them (GetStats collects
    // them); the display shows the frames only where the window is on screen
    if (!all.presentTiming)
        std::printf("  shown counts: skipped, no present timing on the swapchain\n");
    else if (all.generatedShown + all.realShown == 0)
        std::printf("  shown counts: skipped, none in the long run (the window is not on screen)\n");
    else
    {
        p = makePresenter(g, surface, g.presenterBits);
        run.frame(p, true);
        // a pause drops a frame the presenter has not taken up yet
        waitValue(g, run.released, run.n);
        VK(slngxPresenterPause(p));
        // (the driver's report can take over a second on Windows)
        const auto from = std::chrono::steady_clock::now();
        auto sc = stats(p);
        while (sc.generatedShown + sc.realShown == 0 && msSince(from) < 2000)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            sc = stats(p);
        }
        std::printf("  the first shown count after %.0f ms\n", msSince(from));
        print("one frame, then stats", sc);
        check(sc.generatedShown + sc.realShown > 0, "present timing: the shown counts come in without a next frame");
        slngxPresenterResume(p);
        slngxPresenterDestroy(p);
    }

    // 7. without VK_NV_low_latency2: no latency reports
    p = makePresenter(g, surface, g.presenterBits & ~SLNGX_DEVICE_LOW_LATENCY2);
    for (int i = 0; i < 30; i++)
        run.frame(p, true);
    VK(slngxPresenterPause(p));
    auto s7 = stats(p);
    print("without low latency", s7);
    check(s7.lowLatency == 0 && s7.latencyReports == 0, "without VK_NV_low_latency2: no reports");
    // the last one may be skipped: Pause releases a frame still queued
    check(s7.realPresented + s7.framesSkipped == 30 && s7.realPresented >= 29,
        "without VK_NV_low_latency2: every frame presented");
    slngxPresenterResume(p);

    // 8. slShutdown with a presenter alive: the handle is ended under us
    run.frame(p, true);
    SL(slShutdown());
    check(value(g, run.released) == run.n, "slShutdown: every frame handed over is released");
    SlngxPresenterStats dead{SLNGX_PRESENTER_VERSION};
    check(slngxPresenterGetStats(p, &dead) == VK_ERROR_DEVICE_LOST, "an ended handle answers VK_ERROR_DEVICE_LOST");
    slngxPresenterDestroy(p); // a no-op now

    VK(vkDeviceWaitIdle(g.dev));
    for (auto& s : sets)
        vkDestroyFence(g.dev, s.fence, nullptr);
    for (auto& s : sets)
        for (int i = 0; i < 2; i++)
        {
            vkDestroyImage(g.dev, s.image[i], nullptr);
            vkFreeMemory(g.dev, s.memory[i], nullptr);
        }
    vkDestroySemaphore(g.dev, never, nullptr);
    vkDestroySemaphore(g.dev, run.ready, nullptr);
    vkDestroySemaphore(g.dev, run.released, nullptr);
    vkDestroyCommandPool(g.dev, g.pool, nullptr);
    vkDestroyDevice(g.dev, nullptr);
    vkDestroySurfaceKHR(g.instance, surface, nullptr);
    if (messenger)
        ((PFN_vkDestroyDebugUtilsMessengerEXT)vkGetInstanceProcAddr(g.instance, "vkDestroyDebugUtilsMessengerEXT"))(
            g.instance, messenger, nullptr);
    vkDestroyInstance(g.instance, nullptr);
    SDL_DestroyWindow(win);
    SDL_Quit();
    check(validationErrors == 0, "the validation layer reported no error");
    std::printf("%s: %d check(s) failed\n", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
