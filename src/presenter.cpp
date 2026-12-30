// SPDX-License-Identifier: MIT
//
// sl-ngx's presenter (include/sl_ngx/present.h) and Reflex on its swapchain.
//
// The presenter owns a swapchain on a surface the application gave it and a
// thread that presents on a queue of its own. Per rendered frame it waits on
// the CPU for the application's `ready` timeline (never on the GPU: a wait
// on another queue's work would hold the presenter's queue, and with it any
// vkDeviceWaitIdle, behind the application), copies the first generated frame
// into a swapchain image and presents it, then the other generated ones and
// the rendered one, each a step after the one before, and signals `released`.
// The step is the measured frame interval over the frames shown for each
// rendered one. Each is copied as soon as the one before is presented, and
// waits for its time copied.
//
// Present ids: a frame number has kIdStride of them, however many frames are
// generated. The rendered frame's is the last, and Reflex's markers use it, as
// Streamline's DLSS-G does with the frame the application presents. A
// swapchain's present ids must increase: a frame whose number does not is
// presented without ids (0) and without the presenter's markers.
//
// Built against Vulkan headers without VK_NV_low_latency2, VK_KHR_present_id2
// or VK_EXT_present_timing, the parts that need them are left out and their
// device bits are ignored (SLNGX_HAVE_* below).
//
// Built with -DSLNGX_PACING_LOG, a presenter writes when each present was made
// and when the display started to show it to the file the environment names
// in SLNGX_PACING_LOG (tests/pacing.py reads it), and when its copy was
// submitted, begun and done on the GPU. Built with -DSLNGX_SLOTS=4, it holds
// one rendered frame more in flight than the three it has otherwise.

#include "internal.h"
#include "sl/sl_pcl.h"
#include "sl_ngx/present.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <iterator>
#include <mutex>
#include <set>
#include <thread>
#include <vector>
#ifdef SLNGX_PACING_LOG
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#endif

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif
#define SL_NGX_EXPORT // exports.def names them: MSVC takes no dllexport the headers' declarations lack
#else
#define SL_NGX_EXPORT __attribute__((visibility("default")))
#endif

#if defined(VK_NV_low_latency2)
#define SLNGX_HAVE_LL2 1
#endif
#if defined(VK_KHR_present_id2)
#define SLNGX_HAVE_ID2 1
#endif
// present timing's reports name their present by its VkPresentId2KHR id
#if defined(VK_EXT_present_timing) && defined(VK_KHR_present_id2)
#define SLNGX_HAVE_TIMING 1
#endif
// present fences (the EXT names, which both header generations have)
#if defined(VK_EXT_swapchain_maintenance1)
#define SLNGX_HAVE_M1 1
#endif

using sl::Result;

namespace
{

#ifndef SLNGX_SLOTS
#define SLNGX_SLOTS 3
#endif
constexpr uint32_t kSlots = SLNGX_SLOTS;
// The presents of one rendered frame: the generated ones by their index, the
// rendered one's place last, whatever the count.
constexpr uint32_t kReal = SLNGX_MULTI_MAX, kPresents = kReal + 1;
constexpr uint64_t kReadyTimeoutNs = 1000000000ull;
constexpr uint64_t kSleepTimeoutNs = 200000000ull;
// The longest slReflexSleep waits for the driver, on top of the frame limit:
// far past any sleep between frames that go on.
constexpr auto kSleepLimit = std::chrono::seconds(5);
// A wait for the window this long means it takes no frames (`blocked`): past
// a compositor's hitches with a window it shows (KWin on a busy GPU: again
// and again up to 0.2 s, once 0.37), where the frame held is better shown
// than dropped.
constexpr auto kBlockedAfter = std::chrono::milliseconds(250);
// It takes them again once this many in a row were presented with no wait of
// kPrompt, shorter so that a window that takes a few a second stays blocked.
// Fewer would be fooled by a window off screen, which takes some now and
// then, and by a new swapchain, which takes the first few.
constexpr auto kPrompt = std::chrono::milliseconds(100);
constexpr uint32_t kUnblockedFrames = 8;
constexpr uint32_t kWaits = 6; // SlngxWindowWait's values
// How long the gate is asked to wait at a time (slngxPresenterSetGate):
// between two of them the wait can be given up.
constexpr auto kGateStep = std::chrono::milliseconds(1);
constexpr uint32_t kTimingQueue = 64;
// The most one time between two rendered frames counts for in their average,
// of the average before it, where a frame has several generated ones.
constexpr double kLateFrame = 1.5;
// After this many in a row that were longer it is the frame rate, and they
// count in full: a stall was three.
constexpr uint32_t kLateFrames = 4;
using Clock = std::chrono::steady_clock;

// Present ids. Reflex's markers name a rendered frame before it is handed
// over, so its id may not depend on how many are generated for it: every
// frame has kIdStride ids, the last the rendered frame's, the generated ones
// those right before it. 0 is no id.
constexpr uint64_t kIdStride = 8;
static_assert(kPresents <= kIdStride);

constexpr uint64_t realPresentId(uint32_t frame)
{
    return kIdStride * frame + kIdStride;
}

constexpr uint64_t generatedPresentId(uint64_t realId, uint32_t index, uint32_t count)
{
    return realId ? realId - count + index : 0;
}

constexpr bool isRealId(uint64_t id)
{
    return id % kIdStride == 0;
}

constexpr uint64_t frameOfRealId(uint64_t id)
{
    return id >= kIdStride ? id / kIdStride - 1 : 0;
}

#define PLOG_INFO(...) slngx::log(sl::LogType::eInfo, __VA_ARGS__)
#define PLOG_WARN(...) slngx::log(sl::LogType::eWarn, __VA_ARGS__)
#define PLOG_ERROR(...) slngx::log(sl::LogType::eError, __VA_ARGS__)

struct Slot
{
    VkCommandBuffer cb[kPresents]{};
    VkSemaphore acquired[kPresents]{};
    VkFence fence = VK_NULL_HANDLE;
    bool timed[kPresents]{};
    // with present fences (maint1): what each place's last present signals
    // once the presentation engine is done with its semaphore, and whether
    // that present is outstanding
    VkFence presented[kPresents]{};
    bool presentPending[kPresents]{};
    VkSwapchainKHR presentedTo[kPresents]{}; // the swapchain it was made on
#ifdef SLNGX_PACING_LOG
    uint64_t ids[kPresents]{}; // the present each timed copy was for
#endif
};

// A frame handed over, by slngxPresent or slngxPresentMulti.
struct Frame
{
    uint32_t frame = 0;
    uint32_t count = 0; // of `generated`
    SlngxPresentImage generated[SLNGX_MULTI_MAX]{};
    SlngxPresentImage real{};
    VkSemaphore ready = VK_NULL_HANDLE;
    uint64_t readyValue = 0;
    VkSemaphore released = VK_NULL_HANDLE;
    uint64_t releasedValue = 0;
    uint32_t refusedBefore = 0; // the frames refused since the one taken before it
    Clock::time_point queuedAt{}; // when it was handed over
};

// A swapchain taken out of use while its presents or a Reflex sleep on it were
// not known to be over (retire): destroyed once they are (destroyLeft).
struct LeftSwapchain
{
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    std::vector<VkSemaphore> semaphores; // its presents'
    uint64_t sleepValue = 0;
    bool pending[kSlots][kPresents]{};   // the places whose last present was one of its
    bool handedOver = false;             // on Windows: it was the oldSwapchain of another
};

// Reflex's options, kept for every swapchain the presenter makes.
std::mutex gReflexLock;
sl::ReflexOptions gReflex{};

struct Door;

} // namespace

struct SlngxPresenter
{
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    SlngxPresenterDesc desc{};
    // what the device has, from the device bits
    bool lowLatency = false, id2 = false, timing = false, maint1 = false;

    PFN_vkGetPhysicalDeviceSurfaceCapabilities2KHR surfaceCaps2 = nullptr;
#ifdef SLNGX_PACING_LOG
    PFN_vkGetCalibratedTimestampsEXT calibrated = nullptr; // where the device has it enabled
#endif
#if SLNGX_HAVE_LL2
    PFN_vkSetLatencySleepModeNV setSleepMode = nullptr;
    PFN_vkLatencySleepNV latencySleep = nullptr;
    PFN_vkSetLatencyMarkerNV setMarker = nullptr;
    PFN_vkGetLatencyTimingsNV getTimings = nullptr;
    PFN_vkQueueNotifyOutOfBandNV notifyOob = nullptr;
#endif
#if SLNGX_HAVE_TIMING
    PFN_vkSetSwapchainPresentTimingQueueSizeEXT setTimingQueue = nullptr;
    PFN_vkGetPastPresentationTimingEXT pastTiming = nullptr;
    PFN_vkGetSwapchainTimeDomainPropertiesEXT timeDomains = nullptr;
#endif

    // The swapchain: made and destroyed on the presenter's thread (or by
    // Destroy once it has stopped); the application's thread (Reflex,
    // slngxPresenterGetStats) reads it under swapLock. Lock order:
    // swapLock, then gReflexLock or m. gp is held for no other lock and for
    // no wait but gpCv's: a call that waits for swapLock has counted itself
    // at the presenter's door instead (Use), so it holds up no call but the end.
    std::mutex swapLock;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    std::vector<VkImage> images;
    std::vector<VkSemaphore> copied;
    uint32_t width = 0, height = 0;
    // what the surface allows on this swapchain (presenter's thread;
    // swapTiming written under swapLock, which countShown reads it under)
    bool swapId2 = false, swapTiming = false;
    uint64_t timeDomainId = 0;
    uint32_t timingStage = 0; // VkPresentStageFlagsEXT queried
    // presents whose timing is not reported complete yet: changed under
    // swapLock; the presenter's thread reads it without (only countShown,
    // under swapLock, lowers it)
    std::atomic<uint32_t> timingPending{0};
    std::vector<LeftSwapchain> leftSwapchains; // (presenter's thread)
    uint64_t lastRealId = 0;    // the last rendered frame's present id
    bool idWarned = false, suboptimalRemade = false;

    VkCommandPool pool = VK_NULL_HANDLE;
    VkQueryPool queries = VK_NULL_HANDLE;
    float tsPeriodNs = 0;
    Slot slots[kSlots];
    uint32_t nextSlot = 0;
    bool slotLate = false; // the next slot's last copy ran past kReadyTimeoutNs: said once

    VkSemaphore sleepSem = VK_NULL_HANDLE;
    VkSemaphore copySem = VK_NULL_HANDLE; // on Windows: counts the copies done (acquire)
    uint64_t copies = 0;                  // those submitted
    bool copyLate = false;                // this frame waited for one in vain
    uint64_t sleepValue = 0; // the last value a Reflex sleep was given (under swapLock)

    Door* door = nullptr; // where the application's calls count themselves (Use), once it runs
    // left on a replaced device (abandonPresenter): no call goes there any more
    std::atomic<bool> left{false};

    // handed-over frames and the thread's state
    std::mutex m;
    std::condition_variable cv;
    std::deque<Frame> queued;
    bool busy = false, paused = false, stop = false, lost = false, remake = false;
    VkResult failed = VK_SUCCESS;  // an error the presenter cannot go on after
    uint32_t wantW = 0, wantH = 0;
    // the present mode asked for, one the surface offers, and this
    // swapchain's (written by the presenter's thread)
    VkPresentModeKHR wantMode = VK_PRESENT_MODE_FIFO_KHR, mode = VK_PRESENT_MODE_FIFO_KHR;
    // those the surface offered as the last swapchain was made: it is asked
    // on the thread that makes them alone, which needs the surface to itself
    std::vector<VkPresentModeKHR> modes;
    // the frame at hand has generated ones: its swapchain is FIFO, whatever
    // is asked for meanwhile (presenter's thread)
    bool generating = false;
    SlngxPresenterStats stats{};
    double intervalAvgNs = 0, copyAvgMs = 0;
    Clock::time_point lastReady{};
    bool haveLastReady = false;
    uint32_t lateFrames = 0; // the frames in a row past kLateFrame
    // the frames not taken since the last one that was, each counted once
    // however often it is handed over, and the last of them by its `ready`
    // (its number may be the same for all)
    uint32_t refusedFrames = 0;
    VkSemaphore refusedReady = VK_NULL_HANDLE;
    uint64_t refusedValue = 0;

    // the pace (slngxPresenterPace): when the thread last finished a frame,
    // and the last it took
    Clock::time_point busyEnd{};
    bool haveBusyEnd = false, haveTaken = false;
    uint32_t lastTaken = 0;
    // the frame taken last: how long it waited in the queue, and how long
    // the thread waited for it (none known after a pause)
    double takenQueuedMs = 0, takenIdleMs = 0;
    bool takenIdleKnown = false;
    // averaged: the time in the queue, the thread's wait for a frame and
    // for its `ready`; whether the presenter sets the pace (paceGate)
    double queuedAvgMs = 0, idleAvgMs = 0, readyWaitAvgMs = 0;
    bool pacing = false;
    uint32_t paceStreak = 0; // frames in a row that would turn the pace on
    uint64_t pacedFrames = 0, paceTimeouts = 0;
    // the window (slngxPresenterGetWindow): what the thread waits for now
    // and since when, whether the window takes no frames and since when,
    // the frames presented in a row without a long wait (notPrompt: not the
    // one under way), and, for the log, the longest wait of each kind
    // meanwhile
    uint32_t waitingFor = SLNGX_WINDOW_WAIT_NONE;
    Clock::time_point waitFrom{}, blockedFrom{};
    bool blocked = false, notPrompt = false;
    uint32_t promptFrames = 0;
    uint64_t blocks = 0, windowDropped = 0, windowTimeouts[kWaits]{};
    uint64_t droppedBefore = 0, timeoutsBefore = 0; // as it blocked
    double longestMs[kWaits]{};

    // the application's word on what the window shows (slngxPresenterSetGate),
    // and whether the last present is one it was told of: set by the
    // application, called by the presenter's thread, both under gateLock,
    // under which no other lock is taken
    std::mutex gateLock;
    SlngxPresentGate gate{};
    bool gateArmed = false;
    // what the application does around a present (slngxPresenterSetPresentHook):
    // held from `begin` to the return of `end`, taken before swapLock
    std::mutex hookLock;
    SlngxPresentHook hook{};
    // being destroyed: a pace under way returns
    bool ending = false;

    std::thread thread;
};

namespace
{

#ifdef SLNGX_PACING_LOG
// One line: what, the present's id, a time in ns.
void pacingLog(const char* what, uint64_t id, uint64_t ns)
{
    static std::FILE* f = [] {
        const char* path = std::getenv("SLNGX_PACING_LOG");
        return path && *path ? std::fopen(path, "w") : nullptr;
    }();
    if (f)
        std::fprintf(f, "%s %" PRIu64 " %" PRIu64 "\n", what, id, ns);
}
#endif

#ifdef _WIN32
// Windows wakes a sleeping thread on the ticks of its timer, 15.6 ms apart
// where nothing asked for finer ones: longer than the step between two
// presents of a set. A high-resolution timer does not wait for them, and
// leaves the ticks of the application as they are. Windows 10 has it since
// version 1803; null before.
struct SleepTimer
{
    HANDLE handle = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    ~SleepTimer()
    {
        if (handle)
            CloseHandle(handle);
    }
};
#endif

// The sleeps of the presenter's thread.
void sleepUntil(Clock::time_point at)
{
#ifdef _WIN32
    static thread_local SleepTimer timer;
    while (timer.handle)
    {
        const auto left = std::chrono::duration_cast<std::chrono::nanoseconds>(at - Clock::now()).count();
        if (left <= 0)
            return;
        LARGE_INTEGER due;
        due.QuadPart = -(LONGLONG)((left + 99) / 100); // from now on, in 100 ns
        if (!SetWaitableTimer(timer.handle, &due, 0, nullptr, nullptr, FALSE) ||
            WaitForSingleObject(timer.handle, INFINITE) != WAIT_OBJECT_0)
            break;
    }
#endif
    std::this_thread::sleep_until(at);
}

void sleepFor(std::chrono::microseconds time)
{
#ifdef _WIN32
    sleepUntil(Clock::now() + time);
#else
    std::this_thread::sleep_for(time);
#endif
}

std::mutex gp;                       // guards gCreating, gEnded, gOutOfBand, gFreeDoors, and what is written to a Door's `in`
std::condition_variable gpCv;
bool gCreating = false;
// Presenters ended under the application (slShutdown, a new device): kept
// until slngxPresenterDestroy, so that their address is not reused while
// the application still holds the handle.
std::set<SlngxPresenter*> gEnded;
// The device's queues the driver was told present out of band. Told again of
// one, NVIDIA's Windows driver (621.47) no longer holds the FIFO presents of a
// new swapchain on it to the display (tests/present, `window`).
std::set<VkQueue> gOutOfBand;

// The way into the running presenter for the application's calls, without a
// lock: a call counts itself in `calls`, then looks who is `in`; the end takes
// the presenter out, then waits for `calls` (waitUses). So either the end sees
// the call, or the call sees nobody in. The presenter itself may be gone once
// nobody is in; its door never is: it is given to a later presenter, so that a
// call that comes late still counts itself on a door. A call that sees nobody
// in from the start does not count itself: the end waits for none of those.
struct Door
{
    // apart, so that a call that counts itself does not take `in` from the others
    alignas(64) std::atomic<SlngxPresenter*> in{nullptr};
    alignas(64) std::atomic<int> calls{0};
    Door* next = nullptr; // of the free ones
};
Door gFirstDoor;
Door* gFreeDoors = &gFirstDoor;
std::atomic<Door*> gDoor{&gFirstDoor}; // the last presenter's

SlngxPresenter* running()
{
    return gDoor.load()->in.load();
}

// Under gp: makes it the running presenter.
void letIn(SlngxPresenter* p)
{
    Door* d = gFreeDoors;
    if (d)
        gFreeDoors = d->next;
    else
        d = new Door;
    p->door = d;
    d->in = p;
    gDoor = d;
}

// A call on the running presenter: it stays until the call is over (teardown
// and Destroy wait for it: waitUses), without gp held meanwhile.
class Use
{
public:
    Use()
    {
        Door* d = gDoor.load();
        if (!d->in.load())
            return;
        door = d;
        door->calls++;
        p = door->in;
    }
    // the handle's, if it is the running one
    explicit Use(SlngxPresenter* handle) : Use()
    {
        if (p != handle)
            p = nullptr;
    }
    ~Use()
    {
        if (!door)
            return;
        door->calls--;
        if (door->in.load())
            return;
        // nobody is in: the end may wait for this call
        {
            std::lock_guard<std::mutex> l(gp);
        }
        gpCv.notify_all();
    }
    Use(const Use&) = delete;
    Use& operator=(const Use&) = delete;
    explicit operator bool() const { return p; }
    SlngxPresenter* operator->() const { return p; }
    SlngxPresenter* get() const { return p; }

private:
    Door* door = nullptr;
    SlngxPresenter* p = nullptr;
};

// Waits for the calls under way on a presenter that is no longer the running
// one, so that none follows. One that never ran has no door, and no calls.
void waitUses(SlngxPresenter* p)
{
    if (!p->door)
        return;
    std::unique_lock<std::mutex> l(gp);
    gpCv.wait(l, [&] { return p->door->calls == 0; });
}

// Deletes a presenter that has ended, once no call is under way on it (waitUses).
void discard(SlngxPresenter* p)
{
    {
        std::lock_guard<std::mutex> l(gp);
        p->door->next = gFreeDoors;
        gFreeDoors = p->door;
    }
    delete p;
}

// Whether the handle is the running presenter.
bool live(SlngxPresenter* p)
{
    return p && p == running();
}

template <class T> T devFn(VkDevice dev, const char* name)
{
    return reinterpret_cast<T>(vkGetDeviceProcAddr(dev, name));
}

// Under swapLock. The driver applies minimumIntervalUs between Reflex
// sleeps, once per rendered frame, not per present (tests/present measures
// it): frameLimitUs passes through unchanged.
void applySleepMode(SlngxPresenter* p)
{
#if SLNGX_HAVE_LL2
    if (!p->lowLatency || !p->swapchain || !p->setSleepMode)
        return;
    sl::ReflexOptions o;
    {
        std::lock_guard<std::mutex> l(gReflexLock);
        o = gReflex;
    }
    VkLatencySleepModeInfoNV mode{VK_STRUCTURE_TYPE_LATENCY_SLEEP_MODE_INFO_NV};
    mode.lowLatencyMode = o.mode != sl::ReflexMode::eOff;
    mode.lowLatencyBoost = o.mode == sl::ReflexMode::eLowLatencyWithBoost;
    mode.minimumIntervalUs = o.frameLimitUs;
    VkResult r = p->setSleepMode(p->dev, p->swapchain, &mode);
    if (r != VK_SUCCESS)
        PLOG_WARN("sl-ngx presenter: vkSetLatencySleepModeNV -> %d", r);
#else
    (void)p;
#endif
}

void hostRelease(SlngxPresenter* p, const Frame& f)
{
    if (!f.released)
        return;
    VkSemaphoreSignalInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO};
    si.semaphore = f.released;
    si.value = f.releasedValue;
    VkResult r = vkSignalSemaphore(p->dev, &si);
    if (r != VK_SUCCESS)
        PLOG_WARN("sl-ngx presenter: releasing frame %u from the host -> %d", f.frame, r);
}

void destroySwapchainParts(SlngxPresenter* p, VkSwapchainKHR sc, std::vector<VkSemaphore>& sems)
{
    for (auto s : sems)
        if (s)
            vkDestroySemaphore(p->dev, s, nullptr);
    sems.clear();
    if (sc)
        vkDestroySwapchainKHR(p->dev, sc, nullptr);
}

// The presentation engine is done with a place's last present, as its fence
// says, with that of an old swapchain too.
void presentOver(SlngxPresenter* p, uint32_t slot, uint32_t h)
{
    p->slots[slot].presentPending[h] = false;
    for (auto& old : p->leftSwapchains)
        old.pending[slot][h] = false;
}

// With present fences (maint1): waits until the presentation engine is
// done with every present made so far, at most kReadyTimeoutNs. Without
// them VK_KHR_swapchain gives no such signal, and the vkQueueWaitIdle
// before a swapchain is destroyed is all there is (the usual practice).
VkResult waitPresented(SlngxPresenter* p)
{
    VkFence fences[kSlots * kPresents];
    uint32_t n = 0;
    for (auto& s : p->slots)
        for (uint32_t h = 0; h < kPresents; h++)
            if (s.presentPending[h])
                fences[n++] = s.presented[h];
    if (!n)
        return VK_SUCCESS;
    VkResult r = vkWaitForFences(p->dev, n, fences, VK_TRUE, kReadyTimeoutNs);
    if (r == VK_SUCCESS)
        for (uint32_t s = 0; s < kSlots; s++)
            for (uint32_t h = 0; h < kPresents; h++)
                presentOver(p, s, h);
    return r;
}

// Whether the Reflex sleeps up to `value` are over. Never waits.
bool sleepsOver(SlngxPresenter* p, uint64_t value)
{
    uint64_t reached = 0;
    return !p->sleepSem || !value ||
        (vkGetSemaphoreCounterValue(p->dev, p->sleepSem, &reached) == VK_SUCCESS && reached >= value);
}

// Destroys the swapchains retire left whose use is over by now. Never waits.
void destroyLeft(SlngxPresenter* p)
{
    if (p->leftSwapchains.empty())
        return;
    for (uint32_t s = 0; s < kSlots; s++)
        for (uint32_t h = 0; h < kPresents; h++)
            if (p->slots[s].presentPending[h] && vkGetFenceStatus(p->dev, p->slots[s].presented[h]) == VK_SUCCESS)
                presentOver(p, s, h);
    auto over = [&](LeftSwapchain& old) {
        for (auto& places : old.pending)
            if (std::find(std::begin(places), std::end(places), true) != std::end(places))
                return false;
        if (!sleepsOver(p, old.sleepValue))
            return false;
        destroySwapchainParts(p, old.swapchain, old.semaphores);
        PLOG_INFO("sl-ngx presenter: an old swapchain destroyed, its last present over");
        return true;
    };
    auto& all = p->leftSwapchains;
    all.erase(std::remove_if(all.begin(), all.end(), over), all.end());
}

// Destroys a swapchain taken out of p->swapchain, once the presentation engine
// is done with its presents and a Reflex sleep the application issued on it
// is over. Where either is not known to be over, it is kept until it is
// (destroyLeft) or the presenter ends.
void retire(SlngxPresenter* p, VkSwapchainKHR sc, std::vector<VkSemaphore>& sems, uint64_t sleepValue)
{
    VkResult r = sc ? waitPresented(p) : VK_SUCCESS;
    if (sc && r == VK_SUCCESS && p->sleepSem && sleepValue)
    {
        VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
        wi.semaphoreCount = 1;
        wi.pSemaphores = &p->sleepSem;
        wi.pValues = &sleepValue;
        r = vkWaitSemaphores(p->dev, &wi, kSleepTimeoutNs);
    }
    // a lost device's objects may be destroyed whatever is pending
    if (r != VK_SUCCESS && r != VK_ERROR_DEVICE_LOST)
    {
        PLOG_WARN("sl-ngx presenter: an old swapchain is still in use (%d): kept until it is not", r);
        LeftSwapchain old;
        old.swapchain = sc;
        old.semaphores.swap(sems);
        old.sleepValue = sleepValue;
        for (uint32_t s = 0; s < kSlots; s++)
            for (uint32_t h = 0; h < kPresents; h++)
                old.pending[s][h] = p->slots[s].presentPending[h] && p->slots[s].presentedTo[h] == sc;
        p->leftSwapchains.push_back(std::move(old));
        return;
    }
    destroySwapchainParts(p, sc, sems);
}

// Leaves no swapchain: after a failed remake, whose oldSwapchain Vulkan
// retired all the same, and on Windows before one is made.
void dropSwapchain(SlngxPresenter* p)
{
    VkSwapchainKHR old;
    std::vector<VkSemaphore> sems;
    uint64_t sleepValue;
    {
        std::lock_guard<std::mutex> l(p->swapLock);
        old = p->swapchain;
        sems.swap(p->copied);
        p->swapchain = VK_NULL_HANDLE;
        p->images.clear();
        sleepValue = p->sleepValue;
        p->swapTiming = false;
        p->timingPending = 0;
    }
    p->swapId2 = false;
    retire(p, old, sems, sleepValue);
}

VkCompositeAlphaFlagBitsKHR compositeAlpha(VkCompositeAlphaFlagsKHR supported)
{
    for (auto a : {VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR, VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR,
             VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR, VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR})
        if (supported & a)
            return a;
    return VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
}

// The modes the surface offers now. On the thread that makes the swapchain.
std::vector<VkPresentModeKHR> surfaceModes(const SlngxPresenter* p)
{
    uint32_t n = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(p->pd, p->desc.surface, &n, nullptr);
    std::vector<VkPresentModeKHR> modes(n);
    if (vkGetPhysicalDeviceSurfacePresentModesKHR(p->pd, p->desc.surface, &n, modes.data()) < VK_SUCCESS)
        n = 0;
    modes.resize(n);
    return modes;
}

// The mode, or FIFO, which every surface has, where the surface does not
// offer it (SlngxPresenter::modes: under m).
VkPresentModeKHR offered(const SlngxPresenter* p, VkPresentModeKHR wanted)
{
    return std::find(p->modes.begin(), p->modes.end(), wanted) == p->modes.end() ? VK_PRESENT_MODE_FIFO_KHR : wanted;
}

// Whether a present waits for the one before it to be shown, so that the
// window paces the presenter. On the presenter's thread.
bool windowPaces(const SlngxPresenter* p)
{
    return p->mode == VK_PRESENT_MODE_FIFO_KHR || p->mode == VK_PRESENT_MODE_FIFO_RELAXED_KHR;
}

const char* modeName(VkPresentModeKHR mode)
{
    switch (mode)
    {
    case VK_PRESENT_MODE_IMMEDIATE_KHR: return "immediate";
    case VK_PRESENT_MODE_MAILBOX_KHR: return "mailbox";
    case VK_PRESENT_MODE_FIFO_RELAXED_KHR: return "FIFO relaxed";
    default: return "FIFO";
    }
}

// Makes (or remakes) the swapchain. The presenter's queue is idle.
VkResult makeSwapchain(SlngxPresenter* p)
{
    uint32_t wantW, wantH;
    VkPresentModeKHR mode;
    {
        std::lock_guard<std::mutex> l(p->m);
        wantW = p->wantW, wantH = p->wantH;
        mode = p->generating ? VK_PRESENT_MODE_FIFO_KHR : p->wantMode;
        p->remake = false;
    }
    VkSurfaceCapabilitiesKHR caps{};
    VkExtent2D extent{};
    auto measure = [&] {
        VkResult r = vkGetPhysicalDeviceSurfaceCapabilitiesKHR(p->pd, p->desc.surface, &caps);
        if (r != VK_SUCCESS)
            return r;
        extent = caps.currentExtent;
        if (extent.width == 0xffffffffu)
        {
            extent.width = std::clamp(wantW, caps.minImageExtent.width, caps.maxImageExtent.width);
            extent.height = std::clamp(wantH, caps.minImageExtent.height, caps.maxImageExtent.height);
        }
        // minimised: no swapchain until it has a size
        return extent.width == 0 || extent.height == 0 ? VK_NOT_READY : VK_SUCCESS;
    };
    VkResult r = measure();
#if SLNGX_WINDOWS_PRESENTS
    // the old swapchain is ended first (its presents waited for, where the
    // device has present fences), not handed over. The window may have
    // another size by then
    if (r == VK_SUCCESS && p->swapchain)
    {
        dropSwapchain(p);
        r = measure();
    }
#endif
    if (r != VK_SUCCESS)
        return r;
    uint32_t count = std::max(p->desc.minImageCount ? p->desc.minImageCount : 3u, caps.minImageCount);
    if (caps.maxImageCount)
        count = std::min(count, caps.maxImageCount);

    // what the surface allows of the device's present features (the device
    // extensions need VK_KHR_get_surface_capabilities2 on the instance)
    bool id2 = false, timing = false;
    uint32_t stage = 0;
#if SLNGX_HAVE_ID2
    if (p->id2 && p->surfaceCaps2)
    {
        VkPhysicalDeviceSurfaceInfo2KHR si{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SURFACE_INFO_2_KHR};
        si.surface = p->desc.surface;
        VkSurfaceCapabilitiesPresentId2KHR cid{VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_PRESENT_ID_2_KHR};
        VkSurfaceCapabilities2KHR c2{VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR};
        c2.pNext = &cid;
#if SLNGX_HAVE_TIMING
        VkPresentTimingSurfaceCapabilitiesEXT ct{VK_STRUCTURE_TYPE_PRESENT_TIMING_SURFACE_CAPABILITIES_EXT};
        if (p->timing)
            cid.pNext = &ct;
#endif
        if (p->surfaceCaps2(p->pd, &si, &c2) == VK_SUCCESS)
        {
            id2 = cid.presentId2Supported;
#if SLNGX_HAVE_TIMING
            // the stage at which the display starts to show the frame
            if (id2 && p->timing && ct.presentTimingSupported)
            {
                if (ct.presentStageQueries & VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT)
                    stage = VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT;
                else if (ct.presentStageQueries & VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_VISIBLE_BIT_EXT)
                    stage = VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_VISIBLE_BIT_EXT;
            }
            timing = stage != 0;
#endif
        }
    }
#endif

    (void)timing; // without the present timing headers
    VkSwapchainCreateInfoKHR ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
#if SLNGX_HAVE_LL2
    VkSwapchainLatencyCreateInfoNV latency{VK_STRUCTURE_TYPE_SWAPCHAIN_LATENCY_CREATE_INFO_NV};
    latency.latencyModeEnable = VK_TRUE;
    ci.pNext = p->lowLatency ? &latency : nullptr;
#endif
#if SLNGX_HAVE_ID2
    if (id2)
        ci.flags |= VK_SWAPCHAIN_CREATE_PRESENT_ID_2_BIT_KHR;
#endif
#if SLNGX_HAVE_TIMING
    if (timing)
        ci.flags |= VK_SWAPCHAIN_CREATE_PRESENT_TIMING_BIT_EXT;
#endif
    ci.surface = p->desc.surface;
    ci.minImageCount = count;
    ci.imageFormat = p->desc.format;
    ci.imageColorSpace = p->desc.colorSpace;
    ci.imageExtent = extent;
    ci.imageArrayLayers = 1;
    ci.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT; // checked against the surface at create
    ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.preTransform = (caps.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR)
        ? VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR : caps.currentTransform;
    ci.compositeAlpha = compositeAlpha(caps.supportedCompositeAlpha);
    // FIFO, unless the application chose otherwise and generates no frames
    // (process): the only mode where every present reaches the display in
    // order without tearing; the thread's waits space a frame's presents
    const VkPresentModeKHR wanted = mode;
    std::vector<VkPresentModeKHR> modes = surfaceModes(p);
    {
        std::lock_guard<std::mutex> l(p->m);
        p->modes.swap(modes);
        ci.presentMode = mode = offered(p, mode);
    }
    ci.clipped = VK_TRUE;
    VkSwapchainKHR sc = VK_NULL_HANDLE;
#if SLNGX_WINDOWS_PRESENTS
    // one that was still in use then (retire) is handed over after all: a
    // window has one swapchain that is not retired
    for (auto& old : p->leftSwapchains)
        if (!old.handedOver)
        {
            ci.oldSwapchain = old.swapchain;
            old.handedOver = true;
        }
    r = vkCreateSwapchainKHR(p->dev, &ci, nullptr, &sc);
#else
    {
        // the old swapchain is taken for itself (oldSwapchain is externally synchronised)
        std::lock_guard<std::mutex> l(p->swapLock);
        ci.oldSwapchain = p->swapchain;
        r = vkCreateSwapchainKHR(p->dev, &ci, nullptr, &sc);
    }
#endif
    if (r != VK_SUCCESS)
    {
        dropSwapchain(p);
        return r;
    }
    uint32_t n = 0;
    std::vector<VkImage> images;
    std::vector<VkSemaphore> copied;
    r = vkGetSwapchainImagesKHR(p->dev, sc, &n, nullptr);
    if (r == VK_SUCCESS)
    {
        images.resize(n);
        r = vkGetSwapchainImagesKHR(p->dev, sc, &n, images.data());
    }
    for (uint32_t i = 0; i < n && r == VK_SUCCESS; i++)
    {
        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VkSemaphore s = VK_NULL_HANDLE;
        r = vkCreateSemaphore(p->dev, &si, nullptr, &s);
        if (r == VK_SUCCESS)
            copied.push_back(s);
    }
    if (r != VK_SUCCESS)
    {
        destroySwapchainParts(p, sc, copied);
        dropSwapchain(p);
        return r;
    }
    VkSwapchainKHR old;
    std::vector<VkSemaphore> oldSems;
    uint64_t sleepValue;
    bool swapTiming = false;
    {
        std::lock_guard<std::mutex> l(p->swapLock);
        old = p->swapchain;
        oldSems.swap(p->copied);
        p->swapchain = sc;
        p->images = std::move(images);
        p->copied = std::move(copied);
        p->width = extent.width, p->height = extent.height;
#if SLNGX_HAVE_TIMING
        if (timing && p->setTimingQueue)
            swapTiming = p->setTimingQueue(p->dev, sc, kTimingQueue) == VK_SUCCESS;
        if (swapTiming)
        {
            // a present's timing request names one of the swapchain's time domains
            VkTimeDomainKHR domains[8];
            uint64_t ids[8];
            VkSwapchainTimeDomainPropertiesEXT dp{VK_STRUCTURE_TYPE_SWAPCHAIN_TIME_DOMAIN_PROPERTIES_EXT};
            dp.timeDomainCount = 8;
            dp.pTimeDomains = domains;
            dp.pTimeDomainIds = ids;
            uint64_t counter = 0;
            VkResult d = p->timeDomains(p->dev, sc, &dp, &counter);
            swapTiming = (d == VK_SUCCESS || d == VK_INCOMPLETE) && dp.timeDomainCount > 0;
            if (swapTiming)
                p->timeDomainId = ids[0];
        }
#endif
        sleepValue = p->sleepValue;
        applySleepMode(p);
        p->swapTiming = swapTiming;
        p->timingPending = 0;
    }
    p->swapId2 = id2;
    p->timingStage = stage;
    // lastRealId stays: a swapchain made between a frame's two presents
    // gets that frame's ids, so ids increase across swapchains too
    retire(p, old, oldSems, sleepValue);
    std::lock_guard<std::mutex> l(p->m);
    p->stats.swapchainsMade++;
    p->stats.width = extent.width, p->stats.height = extent.height;
    p->stats.presentTiming = swapTiming;
    p->mode = mode;
    if (mode != wanted && p->wantMode == wanted)
        p->wantMode = mode; // no longer offered: not asked for at every frame
    PLOG_INFO("sl-ngx presenter: swapchain %ux%u, %u images, %s, Reflex %s, present id2 %s, present timing %s",
        extent.width, extent.height, n, modeName(mode), p->lowLatency ? "on" : "off", id2 ? "on" : "off", swapTiming ? "on" : "off");
    return VK_SUCCESS;
}

void readTimestamps(SlngxPresenter* p, uint32_t slot)
{
    Slot& s = p->slots[slot];
    if (!p->queries || std::none_of(std::begin(s.timed), std::end(s.timed), [](bool t) { return t; }))
        return;
    double ms = 0;
#ifdef SLNGX_PACING_LOG
    // the GPU's clock and the log's (CLOCK_MONOTONIC) at one moment
    uint64_t clocks[2]{};
    if (p->calibrated)
    {
        VkCalibratedTimestampInfoEXT ci[2]{{VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_EXT},
            {VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_EXT}};
        ci[0].timeDomain = VK_TIME_DOMAIN_DEVICE_EXT;
        ci[1].timeDomain = VK_TIME_DOMAIN_CLOCK_MONOTONIC_EXT;
        uint64_t deviation = 0;
        if (p->calibrated(p->dev, 2, ci, clocks, &deviation) != VK_SUCCESS)
            clocks[0] = 0;
    }
#endif
    // each present separately: a frame with fewer generated images leaves some unwritten
    for (uint32_t h = 0; h < kPresents; h++)
    {
        if (!s.timed[h])
            continue;
        uint64_t v[2][2]{};
        VkResult r = vkGetQueryPoolResults(p->dev, p->queries, (slot * kPresents + h) * 2, 2, sizeof(v), v, sizeof(v[0]),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
        if ((r == VK_SUCCESS || r == VK_NOT_READY) && v[0][1] && v[1][1] && v[1][0] >= v[0][0])
        {
            ms += (double)(v[1][0] - v[0][0]) * p->tsPeriodNs / 1e6;
#ifdef SLNGX_PACING_LOG
            if (clocks[0])
                for (int e = 0; e < 2; e++)
                    pacingLog(e ? "copied" : "copying", s.ids[h],
                        clocks[1] - (uint64_t)((double)(int64_t)(clocks[0] - v[e][0]) * p->tsPeriodNs));
#endif
        }
    }
    std::fill(std::begin(s.timed), std::end(s.timed), false);
    std::lock_guard<std::mutex> l(p->m);
    p->copyAvgMs = p->copyAvgMs ? p->copyAvgMs * 0.9 + ms * 0.1 : ms;
    p->stats.copyGpuMs = (float)p->copyAvgMs;
}

// Counts the frames present timing reports shown, and frees their slots in
// the swapchain's timing queue (only complete reports free one). From the
// presenter's thread before each frame, and from slngxPresenterGetStats,
// so that the counts also come in while no frame follows.
void countShown(SlngxPresenter* p)
{
#if SLNGX_HAVE_TIMING
    if (!p->pastTiming)
        return;
    VkPastPresentationTimingEXT pt[kTimingQueue];
    VkPresentStageTimeEXT st[kTimingQueue];
    uint64_t generated = 0, real = 0;
    {
        // the swapchain is externally synchronised here too, and its
        // timing state is the presenter thread's and this caller's both
        std::lock_guard<std::mutex> l(p->swapLock);
        if (!p->swapchain || p->left || !p->swapTiming || !p->timingPending)
            return;
        uint32_t complete = 0;
        for (int round = 0; round < 4; round++)
        {
            for (uint32_t i = 0; i < kTimingQueue; i++)
            {
                pt[i] = VkPastPresentationTimingEXT{VK_STRUCTURE_TYPE_PAST_PRESENTATION_TIMING_EXT};
                pt[i].presentStageCount = 1;
                pt[i].pPresentStages = &st[i];
            }
            VkPastPresentationTimingInfoEXT info{VK_STRUCTURE_TYPE_PAST_PRESENTATION_TIMING_INFO_EXT};
            info.flags = VK_PAST_PRESENTATION_TIMING_ALLOW_OUT_OF_ORDER_RESULTS_BIT_EXT;
            info.swapchain = p->swapchain;
            VkPastPresentationTimingPropertiesEXT props{VK_STRUCTURE_TYPE_PAST_PRESENTATION_TIMING_PROPERTIES_EXT};
            props.presentationTimingCount = kTimingQueue;
            props.pPresentationTimings = pt;
            VkResult r = p->pastTiming(p->dev, &info, &props);
            if (r != VK_SUCCESS && r != VK_INCOMPLETE)
                break;
            for (uint32_t i = 0; i < props.presentationTimingCount; i++)
            {
                if (!pt[i].reportComplete)
                    continue;
                complete++;
#ifdef SLNGX_PACING_LOG
                pacingLog("shown", pt[i].presentId, pt[i].presentStageCount ? st[i].time : 0);
#endif
                if (pt[i].presentStageCount && st[i].time)
                    (isRealId(pt[i].presentId) ? real : generated)++;
            }
            if (r == VK_SUCCESS)
                break;
        }
        p->timingPending -= std::min(complete, p->timingPending.load());
    }
    if (!generated && !real)
        return;
    std::lock_guard<std::mutex> l(p->m);
    p->stats.generatedShown += generated;
    p->stats.realShown += real;
#else
    (void)p;
#endif
}

// Under swapLock.
void marker(SlngxPresenter* p, int m, uint64_t id)
{
#if SLNGX_HAVE_LL2
    if (!p->lowLatency || !p->setMarker || !id)
        return;
    VkSetLatencyMarkerInfoNV info{VK_STRUCTURE_TYPE_SET_LATENCY_MARKER_INFO_NV};
    info.presentID = id;
    info.marker = (VkLatencyMarkerNV)m;
    p->setMarker(p->dev, p->swapchain, &info);
#else
    (void)p, (void)m, (void)id;
#endif
}

void barrier(VkCommandBuffer cb, VkImage image, VkImageLayout from, VkImageLayout to, VkAccessFlags srcAccess,
    VkAccessFlags dstAccess, VkPipelineStageFlags srcStage, VkPipelineStageFlags dstStage)
{
    // no ownership transfer: the images belong to the presenter's queue
    // family or are shared (present.h)
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = srcAccess;
    b.dstAccessMask = dstAccess;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cb, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &b);
}

const char* waitName(uint32_t wait)
{
    switch (wait)
    {
    case SLNGX_WINDOW_WAIT_PRESENTED: return "an earlier present to be done";
    case SLNGX_WINDOW_WAIT_IMAGE: return "a window image";
    case SLNGX_WINDOW_WAIT_PRESENT: return "a present to return";
    case SLNGX_WINDOW_WAIT_QUEUE: return "its queue, to release a frame";
    case SLNGX_WINDOW_WAIT_SHOWN: return "its last frame to be shown";
    default: return "nothing";
    }
}

// The presenter's thread starts to wait for the window.
void waitStart(SlngxPresenter* p, uint32_t wait)
{
    std::lock_guard<std::mutex> l(p->m);
    p->waitingFor = wait;
    p->waitFrom = Clock::now();
}

// Under m: the frames given up after kReadyTimeoutNs.
uint64_t windowTimeouts(const SlngxPresenter* p)
{
    return p->windowTimeouts[SLNGX_WINDOW_WAIT_IMAGE] + p->windowTimeouts[SLNGX_WINDOW_WAIT_PRESENTED] +
        p->windowTimeouts[SLNGX_WINDOW_WAIT_SHOWN];
}

// Under m: the wait under way has lasted kBlockedAfter or more. Whether the
// window was not blocked before: to be said (sayBlocked) without m, which
// the application's log callback may need.
bool block(SlngxPresenter* p)
{
    if (p->blocked)
        return false;
    p->blocked = true;
    p->promptFrames = 0;
    p->blockedFrom = p->waitFrom;
    p->blocks++;
    p->droppedBefore = p->windowDropped;
    p->timeoutsBefore = windowTimeouts(p);
    std::fill(std::begin(p->longestMs), std::end(p->longestMs), 0.0);
    // the window sets the pace now, not the presenter: a pace would only
    // wait for frames that are not handed over
    p->pacing = false;
    p->paceStreak = 0;
    p->cv.notify_all();
    return true;
}

// Under m: whether the window takes no frames, as slngxPresenterGetWindow says.
// A present or a queue that blocks cannot say so itself until it is done.
bool takesNoFrames(const SlngxPresenter* p)
{
    return p->blocked || (p->waitingFor && Clock::now() - p->waitFrom >= kBlockedAfter);
}

void sayBlocked(uint32_t wait)
{
    PLOG_INFO("sl-ngx presenter: the window takes no frames (waiting for %s)", waitName(wait));
}

void waitEnd(SlngxPresenter* p)
{
    std::unique_lock<std::mutex> l(p->m);
    const auto waited = Clock::now() - p->waitFrom;
    const uint32_t wait = p->waitingFor;
    const bool say = waited >= kBlockedAfter && block(p);
    if (waited >= kPrompt)
        p->notPrompt = true;
    double& longest = p->longestMs[p->waitingFor];
    longest = std::max(longest, std::chrono::duration<double, std::milli>(waited).count());
    p->waitingFor = SLNGX_WINDOW_WAIT_NONE;
    l.unlock();
    if (say)
        sayBlocked(wait);
}

// Whether a wait that can be given up goes on. It is given up at once on a
// lost device; for a newer frame past kBlockedAfter, past kPrompt of a window
// already blocked; for a pause or the end past kPrompt, at once of a window
// already blocked; and at kReadyTimeoutNs, so that a frame handed over is
// released in bounded time with none after it. `drops`: the frame is given up
// with the wait.
bool waitOn(SlngxPresenter* p, bool drops = true)
{
    std::unique_lock<std::mutex> l(p->m);
    if (p->lost)
        return false;
    const auto waited = Clock::now() - p->waitFrom;
    const bool leave = p->paused || p->stop || p->ending;
    const uint32_t wait = p->waitingFor;
    const bool known = p->blocked; // (before this wait says so)
    const bool say = waited >= kBlockedAfter && block(p), late = waited >= std::chrono::nanoseconds(kReadyTimeoutNs);
    if (late && drops)
        p->windowTimeouts[wait]++;
    const bool on = !late && !(leave && (known || waited >= kPrompt)) &&
        (p->queued.empty() || waited < (known ? kPrompt : kBlockedAfter));
    l.unlock();
    if (say)
        sayBlocked(wait);
    return on;
}

// A frame was presented: the window takes frames again after enough of
// them in a row without a long wait.
void framePresented(SlngxPresenter* p)
{
    std::unique_lock<std::mutex> l(p->m);
    if (!p->blocked)
        return;
    p->promptFrames = p->notPrompt ? 0 : p->promptFrames + 1;
    if (p->promptFrames < kUnblockedFrames)
        return;
    p->blocked = false;
    // the pace's averages hold the wait for the window: they start over
    p->paceStreak = 0;
    p->queuedAvgMs = p->idleAvgMs = p->readyWaitAvgMs = 0;
    const double seconds = std::chrono::duration<double>(Clock::now() - p->blockedFrom).count();
    const uint64_t dropped = p->windowDropped - p->droppedBefore, late = windowTimeouts(p) - p->timeoutsBefore;
    double longest[kWaits];
    std::copy(std::begin(p->longestMs), std::end(p->longestMs), longest);
    l.unlock();
    PLOG_INFO("sl-ngx presenter: the window takes frames again after %.1f s, %llu dropped, %llu of them after 1 s; longest waits: image %.0f ms, "
              "earlier present %.0f ms, present call %.0f ms, queue %.0f ms, last frame shown %.0f ms",
        seconds, (unsigned long long)dropped, (unsigned long long)late, longest[SLNGX_WINDOW_WAIT_IMAGE], longest[SLNGX_WINDOW_WAIT_PRESENTED],
        longest[SLNGX_WINDOW_WAIT_PRESENT], longest[SLNGX_WINDOW_WAIT_QUEUE], longest[SLNGX_WINDOW_WAIT_SHOWN]);
}

// vkAcquireNextImageKHR and vkQueuePresentKHR take the swapchain for
// themselves (externally synchronised), and Reflex's calls on it come from
// the application's thread: both run under swapLock, the acquire polled so
// that the lock is never held while it waits for an image. VK_TIMEOUT: the
// wait was given up (waitOn).
VkResult acquire(SlngxPresenter* p, VkSemaphore semaphore, uint32_t& index)
{
    waitStart(p, SLNGX_WINDOW_WAIT_IMAGE);
    VkResult r;
#if SLNGX_WINDOWS_PRESENTS
    // An image is given before it is free here, and its copy waits for that on
    // the GPU. So the copy before is waited for, or the copies pile up behind
    // the window: the application then waits for its images and not in the
    // hand-over, and what it shows is older. Where that wait is given up, the
    // frame goes on all the same, and waits for no other copy.
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &p->copySem;
    wi.pValues = &p->copies;
    r = VK_SUCCESS;
    while (!p->copyLate && (r = vkWaitSemaphores(p->dev, &wi, 1000000ull)) == VK_TIMEOUT)
        p->copyLate = !waitOn(p, false);
    if (r != VK_SUCCESS && r != VK_TIMEOUT)
    {
        waitEnd(p);
        return r;
    }
#endif
    for (;;)
    {
        {
            std::lock_guard<std::mutex> l(p->swapLock);
            r = vkAcquireNextImageKHR(p->dev, p->swapchain, 0, semaphore, VK_NULL_HANDLE, &index);
        }
        if (r != VK_NOT_READY && r != VK_TIMEOUT)
            break;
        r = VK_TIMEOUT;
        if (!waitOn(p))
            break;
        sleepFor(std::chrono::microseconds(200));
    }
    waitEnd(p);
    return r;
}

// Waits for a place's present fence, which a present of kSlots frames ago
// signals. VK_TIMEOUT: the wait was given up (waitOn).
VkResult waitPresentFence(SlngxPresenter* p, VkFence fence)
{
    waitStart(p, SLNGX_WINDOW_WAIT_PRESENTED);
    VkResult r;
    do
        r = vkWaitForFences(p->dev, 1, &fence, VK_TRUE, 1000000ull);
    while (r == VK_TIMEOUT && waitOn(p));
    waitEnd(p);
    return r;
}

// Whether the gate says the last present was shown, asked for kGateStep at
// most. True with no gate, or no present it was told of.
bool gateShown(SlngxPresenter* p)
{
    const auto from = Clock::now();
    {
        std::lock_guard<std::mutex> l(p->gateLock);
        if (!p->gateArmed)
            return true;
        if (p->gate.shown(p->gate.user, (uint64_t)std::chrono::nanoseconds(kGateStep).count()))
        {
            p->gateArmed = false;
            return true;
        }
    }
    // (a gate that answers without waiting must not make the thread spin)
    sleepUntil(from + kGateStep);
    return false;
}

// Waits for the window to show the last present, where the application says
// when (slngxPresenterSetGate), so that the next vkQueuePresentKHR does not
// block on it with swapLock held. VK_TIMEOUT: the wait was given up (waitOn).
VkResult waitShown(SlngxPresenter* p)
{
    if (!windowPaces(p))
        return VK_SUCCESS; // a present does not block on the one before
    {
        std::lock_guard<std::mutex> l(p->gateLock);
        if (!p->gateArmed)
            return VK_SUCCESS;
    }
    waitStart(p, SLNGX_WINDOW_WAIT_SHOWN);
    bool shown;
    while (!(shown = gateShown(p)) && waitOn(p))
        ;
    waitEnd(p);
    return shown ? VK_SUCCESS : VK_TIMEOUT;
}

// The gate is told of a present: right before it, and of its failure
// (nothing will be shown for it, so the next one does not wait for that).
void gatePresent(SlngxPresenter* p)
{
    std::lock_guard<std::mutex> l(p->gateLock);
    p->gateArmed = p->gate.present && windowPaces(p);
    if (p->gateArmed)
        p->gate.present(p->gate.user);
}

void gateFailed(SlngxPresenter* p)
{
    std::lock_guard<std::mutex> l(p->gateLock);
    p->gateArmed = false;
}

// A suboptimal swapchain is remade where the surface changed size, or once
// otherwise: a platform that reports every swapchain suboptimal (a rotated
// output) must not get one made per frame.
void onSuboptimal(SlngxPresenter* p)
{
    VkSurfaceCapabilitiesKHR caps{};
    const bool resized = vkGetPhysicalDeviceSurfaceCapabilitiesKHR(p->pd, p->desc.surface, &caps) == VK_SUCCESS &&
        caps.currentExtent.width != 0xffffffffu &&
        (caps.currentExtent.width != p->width || caps.currentExtent.height != p->height);
    if (!resized && p->suboptimalRemade)
        return;
    p->suboptimalRemade = !resized;
    std::lock_guard<std::mutex> l(p->m);
    p->remake = true;
}

void fail(SlngxPresenter* p, VkResult r)
{
    std::lock_guard<std::mutex> l(p->m);
    if (r == VK_ERROR_DEVICE_LOST)
    {
        p->lost = true;
        p->stats.deviceLost = 1;
    }
    else if (p->failed == VK_SUCCESS)
        p->failed = r;
    p->stats.lastError = r;
}

// The results a frame may stop on with the presenter going on: a window
// that takes no frames (VK_TIMEOUT), a minimised one (VK_NOT_READY), a
// swapchain to remake (VK_ERROR_OUT_OF_DATE_KHR, VK_SUBOPTIMAL_KHR). Any
// other error stops the presenter.
bool transient(VkResult r)
{
    return r >= 0 || r == VK_ERROR_OUT_OF_DATE_KHR;
}

// Copies one image into a swapchain image (`index`), at the slot's place `h` (a
// generated frame's index, or kReal), for showOne to present. `last`: the
// frame's final submit, which signals `released` and the slot's fence;
// `releaseSubmitted` tells whether that submit went in.
VkResult copyOne(SlngxPresenter* p, uint32_t slot, uint32_t h, const SlngxPresentImage& src, const Frame* last,
    bool& releaseSubmitted, uint32_t& index)
{
    Slot& s = p->slots[slot];
    // the frame before shown, before anything of this one is touched
    if (VkResult w = waitShown(p); w != VK_SUCCESS)
        return w;
    if (s.presentPending[h])
    {
        // this place's present fence, before anything is acquired: a late
        // one leaves nothing pending behind it
        VkResult w = waitPresentFence(p, s.presented[h]);
        if (w != VK_SUCCESS)
            return w;
        presentOver(p, slot, h);
    }
    if (s.presented[h])
    {
        VkResult w = vkResetFences(p->dev, 1, &s.presented[h]);
        if (w != VK_SUCCESS)
        {
            fail(p, w);
            return w;
        }
    }
    VkResult r = VK_ERROR_OUT_OF_DATE_KHR;
    for (int attempt = 0; attempt < 2 && r == VK_ERROR_OUT_OF_DATE_KHR; attempt++)
    {
        if (attempt || !p->swapchain)
        {
            if (attempt)
                p->suboptimalRemade = false;
            VkResult w = vkQueueWaitIdle(p->queue);
            if (w != VK_SUCCESS)
                return w;
            VkResult m = makeSwapchain(p);
            if (m != VK_SUCCESS)
                return m;
        }
        r = acquire(p, s.acquired[h], index);
    }
    if (r == VK_SUBOPTIMAL_KHR)
        onSuboptimal(p);
    else if (r != VK_SUCCESS)
        return r;

    // from here on a failure leaves the acquired image and its semaphore
    // pending: the presenter cannot go on with this swapchain's sync objects
    VkCommandBuffer cb = s.cb[h];
    const uint32_t query = (slot * kPresents + h) * 2;
    r = vkResetCommandBuffer(cb, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (r == VK_SUCCESS)
        r = vkBeginCommandBuffer(cb, &bi);
    if (r != VK_SUCCESS)
    {
        fail(p, r);
        return r;
    }
    if (p->queries)
    {
        vkCmdResetQueryPool(cb, p->queries, query, 2);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, p->queries, query);
    }
    const bool asIs = src.layout == VK_IMAGE_LAYOUT_GENERAL || src.layout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    const VkImageLayout srcLayout = asIs ? src.layout : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    barrier(cb, src.image, src.layout, srcLayout, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkImage dst = p->images[index];
    barrier(cb, dst, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkImageBlit blit{};
    blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.srcOffsets[1] = {(int32_t)src.width, (int32_t)src.height, 1};
    blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.dstOffsets[1] = {(int32_t)p->width, (int32_t)p->height, 1};
    // scaled: linear, which the source format must filter (present.h)
    const bool same = src.width == p->width && src.height == p->height;
    vkCmdBlitImage(cb, src.image, srcLayout, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit,
        same ? VK_FILTER_NEAREST : VK_FILTER_LINEAR);
    barrier(cb, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
        VK_ACCESS_TRANSFER_WRITE_BIT, 0, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    if (!asIs)
        barrier(cb, src.image, srcLayout, src.layout, VK_ACCESS_TRANSFER_READ_BIT, 0, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    if (p->queries)
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, p->queries, query + 1);
    r = vkEndCommandBuffer(cb);
    if (r != VK_SUCCESS)
    {
        fail(p, r);
        return r;
    }

    VkSemaphore signals[3] = {p->copied[index]};
    uint64_t signalValues[3] = {0};
    uint32_t nSignals = 1;
    if (last && last->released)
        signals[nSignals] = last->released, signalValues[nSignals++] = last->releasedValue;
#if SLNGX_WINDOWS_PRESENTS
    signals[nSignals] = p->copySem, signalValues[nSignals++] = p->copies + 1;
#endif
    VkTimelineSemaphoreSubmitInfo ts{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    ts.signalSemaphoreValueCount = nSignals;
    ts.pSignalSemaphoreValues = signalValues;
    VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.pNext = &ts;
    si.waitSemaphoreCount = 1;
    si.pWaitSemaphores = &s.acquired[h];
    si.pWaitDstStageMask = &waitStage;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    si.signalSemaphoreCount = nSignals;
    si.pSignalSemaphores = signals;
    if (last)
        r = vkResetFences(p->dev, 1, &s.fence);
    if (r == VK_SUCCESS)
        r = vkQueueSubmit(p->queue, 1, &si, last ? s.fence : VK_NULL_HANDLE);
    if (r != VK_SUCCESS)
    {
        fail(p, r);
        return r;
    }
    p->copies++;
    if (last)
        releaseSubmitted = true;
    s.timed[h] = p->queries != VK_NULL_HANDLE;
    return VK_SUCCESS;
}

// Presents what copyOne left in the swapchain image `index`, for the same place.
VkResult showOne(SlngxPresenter* p, uint32_t slot, uint32_t h, uint32_t index, uint64_t id, uint64_t markerId)
{
    Slot& s = p->slots[slot];
    VkResult r = VK_SUCCESS;
    const void* chain = nullptr;
    bool timed = false;
#if SLNGX_HAVE_TIMING
    VkPresentTimingInfoEXT pti{VK_STRUCTURE_TYPE_PRESENT_TIMING_INFO_EXT};
    pti.timeDomainId = p->timeDomainId;
    pti.presentStageQueries = p->timingStage;
    VkPresentTimingsInfoEXT ptis{VK_STRUCTURE_TYPE_PRESENT_TIMINGS_INFO_EXT};
    ptis.swapchainCount = 1;
    ptis.pTimingInfos = &pti;
    // a request takes a slot in the swapchain's timing queue until its
    // report completes; a full queue would fail the present
    if (p->swapTiming && id && p->timingPending < kTimingQueue)
        chain = &ptis, timed = true;
#endif
    bool idChained = false;
#if SLNGX_HAVE_ID2
    VkPresentId2KHR pid2{VK_STRUCTURE_TYPE_PRESENT_ID_2_KHR};
    pid2.swapchainCount = 1;
    pid2.pPresentIds = &id;
    if (p->swapId2)
        pid2.pNext = chain, chain = &pid2, idChained = true;
#endif
#if SLNGX_HAVE_LL2
    // VK_NV_low_latency2's markers match presents by VK_KHR_present_id's id
    VkPresentIdKHR pid1{VK_STRUCTURE_TYPE_PRESENT_ID_KHR};
    pid1.swapchainCount = 1;
    pid1.pPresentIds = &id;
    if (!idChained && p->lowLatency)
        pid1.pNext = chain, chain = &pid1;
#endif
    (void)idChained;
#if SLNGX_HAVE_M1
    VkSwapchainPresentFenceInfoEXT pf{VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_EXT};
    pf.swapchainCount = 1;
    pf.pFences = &s.presented[h];
    if (s.presented[h])
        pf.pNext = chain, chain = &pf;
#endif
    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.pNext = chain;
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &p->copied[index];
    pi.swapchainCount = 1;
    pi.pSwapchains = &p->swapchain;
    pi.pImageIndices = &index;
    // the application's hook first, without swapLock: what `begin` waits for
    // holds up no Reflex call
    std::unique_lock<std::mutex> hook(p->hookLock);
    if (p->hook.begin)
        p->hook.begin(p->hook.user);
    gatePresent(p);
    waitStart(p, SLNGX_WINDOW_WAIT_PRESENT);
    {
        // A FIFO present can block until a display slot frees, and holds
        // swapLock meanwhile: Reflex calls on the application's thread wait
        // that long. The swapchain is externally synchronised; a second
        // lock order between the two threads would cost more. Without a
        // gate (waitShown) that can be as long as the window is hidden.
        std::lock_guard<std::mutex> l(p->swapLock);
#if SLNGX_HAVE_LL2
        marker(p, VK_LATENCY_MARKER_OUT_OF_BAND_PRESENT_START_NV, markerId);
#endif
#ifdef SLNGX_PACING_LOG
        pacingLog("present", id, (uint64_t)std::chrono::nanoseconds(Clock::now().time_since_epoch()).count());
#endif
        r = vkQueuePresentKHR(p->queue, &pi);
#if SLNGX_HAVE_LL2
        marker(p, VK_LATENCY_MARKER_OUT_OF_BAND_PRESENT_END_NV, markerId);
#endif
        if ((r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR) && timed)
            p->timingPending++;
    }
    waitEnd(p);
    if (p->hook.end)
        p->hook.end(p->hook.user, r);
    hook.unlock();
    (void)markerId;
    // a present the presentation engine rejected with these is enqueued all
    // the same (VK_KHR_swapchain_maintenance1), and signals its fence
    s.presentedTo[h] = p->swapchain;
    s.presentPending[h] = s.presented[h] &&
        (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR || r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_ERROR_SURFACE_LOST_KHR ||
            r == VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT);
    bool shown = r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR;
    if (!shown)
        gateFailed(p);
    if (r == VK_SUBOPTIMAL_KHR)
    {
        onSuboptimal(p);
        r = VK_SUCCESS;
    }
    else if (r == VK_ERROR_OUT_OF_DATE_KHR)
    {
        p->suboptimalRemade = false;
        std::lock_guard<std::mutex> l(p->m);
        p->remake = true;
        r = VK_SUCCESS; // dropped by the platform: done with all the same
    }
#if SLNGX_HAVE_TIMING
    else if (r == VK_ERROR_PRESENT_TIMING_QUEUE_FULL_EXT)
    {
        // not expected (requests stop short of the queue's size): a new
        // swapchain starts with an empty queue
        PLOG_WARN("sl-ngx presenter: present timing queue full, swapchain remade");
        std::lock_guard<std::mutex> l(p->m);
        p->remake = true;
        r = VK_SUCCESS;
    }
#endif
    {
        std::lock_guard<std::mutex> l(p->m);
        if (shown)
            (h == kReal ? p->stats.realPresented : p->stats.generatedPresented)++;
        else
            p->notPrompt = true;
    }
    return r;
}

void stopOnError(SlngxPresenter* p, VkResult r, const Frame& f)
{
    PLOG_ERROR("sl-ngx presenter: frame %u -> %d", f.frame, r);
    if (!transient(r))
    {
        fail(p, r); // a lost surface, no memory, a lost device: slngxPresent answers it
        return;
    }
    std::lock_guard<std::mutex> l(p->m);
    p->stats.lastError = r;
}

// One of the frame's images was not presented: what is said of it. A window that
// takes no frames (VK_TIMEOUT) is no error: it is said once, as it starts
// and ends (block), and counted.
void presentStopped(SlngxPresenter* p, VkResult r, const Frame& f)
{
    if (r == VK_TIMEOUT)
    {
        std::lock_guard<std::mutex> l(p->m);
        p->windowDropped++;
    }
    else if (r != VK_NOT_READY)
        stopOnError(p, r, f);
}

// The frame is not presented: release it (unless its final submit already
// does, or the device is lost) and count it skipped.
void skipFrame(SlngxPresenter* p, const Frame& f, bool releaseSubmitted)
{
    bool lost;
    {
        std::lock_guard<std::mutex> l(p->m);
        lost = p->lost;
    }
    if (!lost && !releaseSubmitted)
    {
        // the frame before signals `released` on the GPU: a host signal
        // ahead of it would move the timeline backwards
        waitStart(p, SLNGX_WINDOW_WAIT_QUEUE);
        const VkResult idle = vkQueueWaitIdle(p->queue);
        waitEnd(p);
        if (idle == VK_ERROR_DEVICE_LOST)
            fail(p, VK_ERROR_DEVICE_LOST);
        else
            hostRelease(p, f);
    }
    std::lock_guard<std::mutex> l(p->m);
    p->stats.framesSkipped++;
    p->promptFrames = 0;
}

// The same for a frame given up on a wait, without one for the queue, which
// may be stuck: the release is a submit of its own there, so the GPU signals
// it after the frames before, and not before it is done with them. Where that
// submit fails the presenter stops, the frame unreleased (drain's rule).
// `begun`: the frame's slot, where some of its copies were submitted: its
// fence goes with the release, so that the slot is not used again before
// they are done.
void dropFrame(SlngxPresenter* p, const Frame& f, const Slot* begun = nullptr)
{
    bool lost;
    {
        std::lock_guard<std::mutex> l(p->m);
        lost = p->lost; // nothing can be released on a lost device
    }
    VkResult r = begun && !lost ? vkResetFences(p->dev, 1, &begun->fence) : VK_SUCCESS;
    if (r == VK_SUCCESS && !lost && (f.released || begun))
    {
        VkTimelineSemaphoreSubmitInfo ts{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
        ts.signalSemaphoreValueCount = 1;
        ts.pSignalSemaphoreValues = &f.releasedValue;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        if (f.released)
        {
            si.pNext = &ts;
            si.signalSemaphoreCount = 1;
            si.pSignalSemaphores = &f.released;
        }
        r = vkQueueSubmit(p->queue, 1, &si, begun ? begun->fence : VK_NULL_HANDLE);
    }
    if (r != VK_SUCCESS)
        stopOnError(p, r, f);
    std::lock_guard<std::mutex> l(p->m);
    p->stats.framesSkipped++;
    p->promptFrames = 0;
}

// Under m, once a frame taken is ready: whether the presenter sets the pace,
// so that slngxPresenterPace makes the next frame wait for it. It does when
// the frames wait in its queue while their `ready` has come before it takes
// them: the application could go faster than the presenter, and a frame
// that reads its input early only waits in the queue. It no longer does
// once the presenter waits for frames or for their `ready`: then the
// application or its GPU sets the pace, and a wait before the input would
// only slow it down. With the pace on, frames still wait in the queue (a
// frame starts as the one before is taken) and the presenter for none, so
// it stays on until the application falls behind. The averages cover about
// ten frames; the margins keep a frame rate near the line from switching,
// and the pace turns on only after ten frames in a row would have turned it
// on: not before the averages (the frame interval's too, the pace's bound)
// have settled after a start, and not at once again after it turned off
// or a pace timed out.
constexpr uint32_t kPaceStreak = 10;

void paceGate(SlngxPresenter* p, double readyWaitMs)
{
    if (p->blocked)
        return; // the window sets the pace (block)
    auto avg = [](double& a, double v) { a = a * 0.9 + v * 0.1; };
    avg(p->queuedAvgMs, p->takenQueuedMs);
    avg(p->readyWaitAvgMs, readyWaitMs);
    if (p->takenIdleKnown)
        avg(p->idleAvgMs, p->takenIdleMs);
    if (p->pacing)
    {
        p->pacing = p->idleAvgMs <= 1.0 && p->readyWaitAvgMs <= 1.0;
        p->paceStreak = 0;
    }
    else
    {
        const bool on = p->queuedAvgMs > 2.0 && p->idleAvgMs < 0.5 && p->readyWaitAvgMs < 0.5;
        p->paceStreak = on ? p->paceStreak + 1 : 0;
        p->pacing = p->paceStreak >= kPaceStreak;
    }
}

// Whether the set in hand holds up those behind it: two wait (handOver took the
// second although the first was not taken yet), and the card is done with the first.
bool holdsUp(SlngxPresenter* p)
{
    VkSemaphore ready;
    uint64_t value, done = 0;
    {
        std::lock_guard<std::mutex> l(p->m);
        if (p->queued.size() < 2)
            return false;
        ready = p->queued.front().ready, value = p->queued.front().readyValue;
    }
    return vkGetSemaphoreCounterValue(p->dev, ready, &done) == VK_SUCCESS && done >= value;
}

void process(SlngxPresenter* p, const Frame& f)
{
    {
        std::unique_lock<std::mutex> l(p->m);
        if (p->lost)
        {
            p->stats.framesSkipped++; // nothing can be released on a lost device
            return;
        }
        if (p->failed != VK_SUCCESS)
        {
            l.unlock();
            skipFrame(p, f, false);
            return;
        }
    }
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &f.ready;
    wi.pValues = &f.readyValue;
    const auto taken = Clock::now();
    // asked first: the call can take over 1 ms on Windows with nothing to wait
    // for, which is no wait for the application (paceGate)
    uint64_t reached = 0;
    VkResult r = vkGetSemaphoreCounterValue(p->dev, f.ready, &reached);
    const bool wasReady = r == VK_SUCCESS && reached >= f.readyValue;
    if (r == VK_SUCCESS && !wasReady)
        r = vkWaitSemaphores(p->dev, &wi, kReadyTimeoutNs);
    if (r != VK_SUCCESS)
    {
        if (r == VK_TIMEOUT)
        {
            PLOG_WARN("sl-ngx presenter: frame %u not ready after 1 s, released unshown", f.frame);
            dropFrame(p, f);
            return;
        }
        stopOnError(p, r, f);
        skipFrame(p, f, false);
        return;
    }
    const auto ready = Clock::now();
    double stepNs; // between two of the frame's presents
    bool remake;
    {
        std::lock_guard<std::mutex> l(p->m);
        if (p->haveLastReady)
        {
            double iv = std::chrono::duration<double, std::nano>(ready - p->lastReady).count();
            // the card did the work of the frames refused in between too
            if (f.count > 1)
                iv /= 1 + f.refusedBefore;
            // a pause or a hitch is not the frame rate. Nor are a few late
            // frames before a set of several, whose presents the average
            // spreads: each counts as half as long again at most
            if (iv < 250e6)
            {
                const double most = p->intervalAvgNs * kLateFrame;
                if (f.count < 2 || !p->intervalAvgNs || iv <= most)
                    p->lateFrames = 0;
                else if (p->lateFrames < kLateFrames)
                    p->lateFrames++, iv = most;
                p->intervalAvgNs = p->intervalAvgNs ? p->intervalAvgNs * 0.9 + iv * 0.1 : iv;
            }
            else
                p->lateFrames = 0;
        }
        p->lastReady = ready;
        p->haveLastReady = true;
        p->stats.intervalMs = (float)(p->intervalAvgNs / 1e6);
        // (a slow frame rate does not hold a frame for longer than 100 ms;
        // a rendered frame alone counts as one with a generated one)
        stepNs = std::min(p->intervalAvgNs, 100e6) / (std::max(f.count, 1u) + 1);
        p->stats.presentHalfMs = (float)(stepNs / 1e6);
        // every generated frame has to be shown, in its turn: FIFO, whatever
        // was asked for since it was handed over (handOver). What was asked
        // for goes for the frames without
        p->generating = f.count > 0;
        remake = p->remake || p->mode != (p->generating ? VK_PRESENT_MODE_FIFO_KHR : p->wantMode);
        paceGate(p, wasReady ? 0 : std::chrono::duration<double, std::milli>(ready - taken).count());
    }
    // reports of earlier presents first: they free timing queue slots
    countShown(p);
    destroyLeft(p);
    if (remake || !p->swapchain)
    {
        r = vkQueueWaitIdle(p->queue);
        if (r == VK_SUCCESS)
            r = makeSwapchain(p);
        if (r != VK_SUCCESS)
        {
            if (r != VK_NOT_READY)
                stopOnError(p, r, f);
            skipFrame(p, f, false);
            std::lock_guard<std::mutex> l(p->m);
            p->remake = true;
            return;
        }
    }
    const uint32_t slot = p->nextSlot;
    // the slot's last frame must be done before its command buffers and
    // acquire semaphores are used again: until it is, frames are dropped,
    // each after this wait, and the slot stays the next
    r = vkWaitForFences(p->dev, 1, &p->slots[slot].fence, VK_TRUE, kReadyTimeoutNs);
    if (r == VK_TIMEOUT)
    {
        if (!p->slotLate)
            PLOG_WARN("sl-ngx presenter: an earlier copy still running after 1 s, frame %u and those after it "
                "released unshown until it ends", f.frame);
        p->slotLate = true;
        dropFrame(p, f);
        return;
    }
    p->slotLate = false;
    p->nextSlot = (p->nextSlot + 1) % kSlots;
    if (r != VK_SUCCESS)
    {
        stopOnError(p, r, f);
        skipFrame(p, f, false);
        return;
    }
    readTimestamps(p, slot);

    uint64_t realId = realPresentId(f.frame);
    if (realId <= p->lastRealId)
    {
        if (!p->idWarned)
            PLOG_WARN("sl-ngx presenter: frame number %u does not increase: presented without present ids", f.frame);
        p->idWarned = true;
        realId = 0;
    }
    else
        p->lastRealId = realId;
    {
        std::lock_guard<std::mutex> l(p->m);
        p->notPrompt = false;
    }
    p->copyLate = false;

    bool released = false, begun = false;
    // the first at once, each other a step after the one before, counted from
    // `ready`: a late present does not move the ones after it. Each is copied as
    // soon as the one before is presented, not when it is due: a copy can wait
    // behind a long pass of the application's on the GPU (one of 7 ms held it
    // that long), and has the step for it.
    for (uint32_t i = 0; i <= f.count; i++)
    {
        // its generated frames not begun yet are given up where they hold
        // up a finished set: the rendered frame comes next, at once
        const bool late = f.count > 1 && i < f.count && holdsUp(p);
        if (late)
        {
#ifdef SLNGX_PACING_LOG
            pacingLog("gaveup", realId, f.count - i);
#endif
            i = f.count;
        }
        const bool last = i == f.count;
        const uint32_t h = last ? kReal : i;
        uint32_t index = 0;
        const uint64_t id = last ? realId : generatedPresentId(realId, i, f.count);
#ifdef SLNGX_PACING_LOG
        p->slots[slot].ids[h] = id;
#endif
        r = copyOne(p, slot, h, last ? f.real : f.generated[i], last ? &f : nullptr, released, index);
        if (r == VK_SUCCESS)
        {
#ifdef SLNGX_PACING_LOG
            pacingLog("submitted", id, (uint64_t)std::chrono::nanoseconds(Clock::now().time_since_epoch()).count());
#endif
            begun = true;
            if (i && !late)
                sleepUntil(ready + std::chrono::nanoseconds((int64_t)(stepNs * i)));
            r = showOne(p, slot, h, index, id, realId);
        }
        if (r != VK_SUCCESS)
        {
            presentStopped(p, r, f);
            // the window took no image: its queue may be stuck behind the
            // same window, and is not waited for
            if (r == VK_TIMEOUT && !released)
                dropFrame(p, f, begun ? &p->slots[slot] : nullptr);
            else
                skipFrame(p, f, released);
            return;
        }
    }
    framePresented(p);
}

void run(SlngxPresenter* p)
{
    for (;;)
    {
        Frame f;
        {
            std::unique_lock<std::mutex> l(p->m);
            p->cv.wait(l, [&] { return p->stop || (!p->paused && !p->queued.empty()); });
            if (p->stop)
                return;
            f = p->queued.front();
            p->queued.pop_front();
            p->busy = true;
            // for the pace: the frame's time in the queue, the thread's wait
            // for it (a frame queued before the last one was done: none)
            const auto now = Clock::now();
            p->takenQueuedMs = std::chrono::duration<double, std::milli>(now - f.queuedAt).count();
            p->takenIdleKnown = p->haveBusyEnd;
            p->takenIdleMs =
                p->haveBusyEnd ? std::max(0.0, std::chrono::duration<double, std::milli>(f.queuedAt - p->busyEnd).count()) : 0;
            p->lastTaken = f.frame;
            p->haveTaken = true;
        }
        // a caller waiting to hand over the next frame can now, and a pace
        // waiting for this frame to be taken
        p->cv.notify_all();
        process(p, f);
        {
            std::lock_guard<std::mutex> l(p->m);
            p->busy = false;
            p->busyEnd = Clock::now();
            p->haveBusyEnd = true;
        }
        p->cv.notify_all();
    }
}

// Waits for the presenter's queue (the copies of the frames it took, and
// their release, may still run there) and releases what is still queued;
// the presenter's thread is idle or gone. A failed wait stops the
// presenter, and the frames still queued stay unreleased.
VkResult drain(SlngxPresenter* p, std::unique_lock<std::mutex>& l)
{
    std::deque<Frame> left;
    left.swap(p->queued);
    const bool lost = p->lost;
    l.unlock();
    VkResult r = VK_SUCCESS;
    if (!lost && p->queue)
    {
        r = vkQueueWaitIdle(p->queue);
        if (r != VK_SUCCESS)
            fail(p, r);
        else
            for (auto& f : left)
                hostRelease(p, f);
    }
    l.lock();
    p->stats.framesSkipped += left.size();
    return r;
}

// Stops the thread, releases what is queued and destroys the presenter's
// Vulkan objects; the struct stays. It is no longer the running one.
void teardown(SlngxPresenter* p)
{
    {
        // a pace under way returns at once
        std::lock_guard<std::mutex> l(p->m);
        p->ending = true;
    }
    p->cv.notify_all();
    // a Reflex sleep still waiting on this presenter's semaphore, a pace
    // leaving, and any other call on its swapchain
    waitUses(p);
    {
        std::lock_guard<std::mutex> l(p->m);
        p->stop = true;
    }
    p->cv.notify_all();
    if (p->thread.joinable())
        p->thread.join();
    {
        std::unique_lock<std::mutex> l(p->m);
        drain(p, l);
    }
    if (p->queue)
        vkQueueWaitIdle(p->queue);
    // the presentation engine's use of the present semaphores: known over
    // with present fences only (waitPresented). Where they do not signal,
    // the semaphores and fences are left, and the swapchain is destroyed
    // all the same, so that the surface is the application's again.
    const VkResult presented = waitPresented(p);
    const bool presentsOver = presented == VK_SUCCESS || presented == VK_ERROR_DEVICE_LOST;
    if (!presentsOver)
    {
        PLOG_WARN("sl-ngx presenter: presents still outstanding at the end (%d): their semaphores left", presented);
        p->copied.clear();
        for (auto& old : p->leftSwapchains)
            old.semaphores.clear();
    }
    // every Reflex sleep is over (waitUses), but one may have stopped
    // waiting before the driver signalled (given up as too long, or the
    // presenter was ended meanwhile): that signal is waited for before the
    // swapchain it was asked of goes. Where it does not come, the semaphore
    // is left, and the swapchain destroyed all the same, as above.
    bool sleepOver = true;
    if (p->sleepSem)
    {
        uint64_t reached = 0;
        VkResult r = vkGetSemaphoreCounterValue(p->dev, p->sleepSem, &reached);
        if (r == VK_SUCCESS && reached < p->sleepValue)
        {
            VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
            wi.semaphoreCount = 1;
            wi.pSemaphores = &p->sleepSem;
            wi.pValues = &p->sleepValue;
            r = vkWaitSemaphores(p->dev, &wi, kReadyTimeoutNs);
        }
        sleepOver = r == VK_SUCCESS || r == VK_ERROR_DEVICE_LOST;
        if (!sleepOver)
            PLOG_WARN("sl-ngx presenter: a Reflex sleep still pending at the end (%d): its semaphore left", r);
    }
    destroySwapchainParts(p, p->swapchain, p->copied);
    p->swapchain = VK_NULL_HANDLE;
    for (auto& old : p->leftSwapchains)
        destroySwapchainParts(p, old.swapchain, old.semaphores);
    p->leftSwapchains.clear();
    for (auto& s : p->slots)
    {
        for (auto sem : s.acquired)
            if (sem)
                vkDestroySemaphore(p->dev, sem, nullptr);
        if (s.fence)
            vkDestroyFence(p->dev, s.fence, nullptr);
        for (uint32_t h = 0; h < kPresents; h++)
            if (s.presented[h] && (presentsOver || !s.presentPending[h]))
                vkDestroyFence(p->dev, s.presented[h], nullptr);
        s = Slot{};
    }
    if (p->queries)
        vkDestroyQueryPool(p->dev, p->queries, nullptr);
    if (p->pool)
        vkDestroyCommandPool(p->dev, p->pool, nullptr);
    if (p->sleepSem && sleepOver)
        vkDestroySemaphore(p->dev, p->sleepSem, nullptr);
    if (p->copySem)
        vkDestroySemaphore(p->dev, p->copySem, nullptr);
    p->copySem = VK_NULL_HANDLE;
    p->queries = VK_NULL_HANDLE;
    p->pool = VK_NULL_HANDLE;
    p->sleepSem = VK_NULL_HANDLE;
}

} // namespace

namespace slngx
{

sl::Result reflexSetOptions(const sl::ReflexOptions& options)
{
    {
        std::lock_guard<std::mutex> l(gReflexLock);
        gReflex.mode = options.mode;
        gReflex.frameLimitUs = options.frameLimitUs;
        gReflex.useMarkersToOptimize = options.useMarkersToOptimize;
    }
    if (Use p; p)
    {
        std::lock_guard<std::mutex> s(p->swapLock);
        if (!p->left)
            applySleepMode(p.get());
    }
    return Result::eOk;
}

sl::Result reflexSleep(const sl::FrameToken&)
{
#if SLNGX_HAVE_LL2
    VkDevice dev;
    VkSemaphore sem;
    uint64_t value;
    auto limit = std::chrono::duration_cast<std::chrono::microseconds>(kSleepLimit);
    Use p; // for the whole sleep: its semaphore stays
    if (!p || !p->lowLatency || !p->latencySleep)
        return Result::eOk;
    {
        std::lock_guard<std::mutex> r(gReflexLock);
        if (gReflex.mode == sl::ReflexMode::eOff && !gReflex.frameLimitUs)
            return Result::eOk;
        limit += std::chrono::microseconds(gReflex.frameLimitUs);
    }
    {
        std::lock_guard<std::mutex> s(p->swapLock);
        if (!p->swapchain || p->left)
            return Result::eOk;
        value = p->sleepValue + 1;
        VkLatencySleepInfoNV info{VK_STRUCTURE_TYPE_LATENCY_SLEEP_INFO_NV};
        info.signalSemaphore = p->sleepSem;
        info.value = value;
        if (p->latencySleep(p->dev, p->swapchain, &info) != VK_SUCCESS)
            return Result::eErrorReflexAPI;
        p->sleepValue = value; // only a value that will be signalled
        dev = p->dev;
        sem = p->sleepSem;
    }
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &sem;
    wi.pValues = &value;
    std::chrono::nanoseconds waited{0};
    bool late = false;
    for (;;)
    {
        // a wakeup further off than one wait (a long frame limit) is waited
        // for, up to `limit`: the semaphore and the swapchain stay while a
        // signal is due, given up here or not (retire checks; so does
        // teardown, which waits a last second for it).
        // A presenter ended meanwhile (slShutdown, a new device) is not
        // waited on: teardown checks the semaphore before destroying it,
        // and a replaced device's objects are left as they are. Nor is a
        // stopped one (a lost surface may never signal): the application
        // learns of it at its next frame and destroys it.
        VkResult r = vkWaitSemaphores(dev, &wi, kSleepTimeoutNs);
        if (r != VK_TIMEOUT)
            break;
        std::lock_guard<std::mutex> m(p->m);
        if (p->ending || p->lost || p->failed != VK_SUCCESS)
            break;
        waited += std::chrono::nanoseconds(kSleepTimeoutNs);
        late = waited >= limit;
        if (late)
            break;
    }
    if (late)
    {
        PLOG_ERROR("sl-ngx presenter: the driver did not end a Reflex sleep in %.1f s: given up",
            std::chrono::duration<double>(limit).count());
        return Result::eErrorReflexAPI;
    }
#endif
    return Result::eOk;
}

sl::Result pclSetMarker(sl::PCLMarker m, const sl::FrameToken& frame)
{
#if SLNGX_HAVE_LL2
    VkLatencyMarkerNV vk;
    switch (m)
    {
    case sl::PCLMarker::eSimulationStart: vk = VK_LATENCY_MARKER_SIMULATION_START_NV; break;
    case sl::PCLMarker::eSimulationEnd: vk = VK_LATENCY_MARKER_SIMULATION_END_NV; break;
    case sl::PCLMarker::eRenderSubmitStart: vk = VK_LATENCY_MARKER_RENDERSUBMIT_START_NV; break;
    case sl::PCLMarker::eRenderSubmitEnd: vk = VK_LATENCY_MARKER_RENDERSUBMIT_END_NV; break;
    case sl::PCLMarker::ePresentStart: vk = VK_LATENCY_MARKER_PRESENT_START_NV; break;
    case sl::PCLMarker::ePresentEnd: vk = VK_LATENCY_MARKER_PRESENT_END_NV; break;
    case sl::PCLMarker::eTriggerFlash: vk = VK_LATENCY_MARKER_TRIGGER_FLASH_NV; break;
    case sl::PCLMarker::eControllerInputSample: vk = VK_LATENCY_MARKER_INPUT_SAMPLE_NV; break;
    case sl::PCLMarker::eOutOfBandRenderSubmitStart: vk = VK_LATENCY_MARKER_OUT_OF_BAND_RENDERSUBMIT_START_NV; break;
    case sl::PCLMarker::eOutOfBandRenderSubmitEnd: vk = VK_LATENCY_MARKER_OUT_OF_BAND_RENDERSUBMIT_END_NV; break;
    case sl::PCLMarker::eOutOfBandPresentStart: vk = VK_LATENCY_MARKER_OUT_OF_BAND_PRESENT_START_NV; break;
    case sl::PCLMarker::eOutOfBandPresentEnd: vk = VK_LATENCY_MARKER_OUT_OF_BAND_PRESENT_END_NV; break;
    default: return Result::eOk; // no Vulkan counterpart (the PC Latency ping, ...)
    }
    Use p;
    if (!p)
        return Result::eOk;
    std::lock_guard<std::mutex> s(p->swapLock);
    if (p->swapchain && !p->left)
        marker(p.get(), vk, realPresentId((uint32_t)frame));
#else
    (void)m, (void)frame;
#endif
    return Result::eOk;
}

sl::Result reflexGetState(sl::ReflexState& state)
{
    VkInstance inst;
    VkPhysicalDevice pd;
    VkDevice dev;
    const bool device = currentDevice(inst, pd, dev);
#if SLNGX_HAVE_LL2
    state.lowLatencyAvailable = device && deviceHasExtension(pd, "VK_NV_low_latency2");
#else
    (void)device;
    state.lowLatencyAvailable = false;
#endif
    state.latencyReportAvailable = false;
    state.statsWindowMessage = 0;
    state.flashIndicatorDriverControlled = false;
    for (auto& r : state.frameReport)
        r = sl::ReflexReport{};
    if (state.structVersion >= sl::kStructVersion2)
        for (auto& r : state.frameReport2)
            r = sl::ReflexReport2{};
#if SLNGX_HAVE_LL2
    Use p;
    if (!p || !p->lowLatency || !p->getTimings)
        return Result::eOk;
    std::lock_guard<std::mutex> s(p->swapLock);
    if (!p->swapchain || p->left)
        return Result::eOk;
    VkLatencyTimingsFrameReportNV reports[sl::kReflexFrameReportCount];
    for (auto& r : reports)
        r = VkLatencyTimingsFrameReportNV{VK_STRUCTURE_TYPE_LATENCY_TIMINGS_FRAME_REPORT_NV};
    VkGetLatencyMarkerInfoNV info{VK_STRUCTURE_TYPE_GET_LATENCY_MARKER_INFO_NV};
    info.timingCount = sl::kReflexFrameReportCount;
    info.pTimings = reports;
    p->getTimings(p->dev, p->swapchain, &info);
    const uint32_t n = std::min(info.timingCount, (uint32_t)sl::kReflexFrameReportCount);
    state.latencyReportAvailable = n > 0;
    uint64_t prevEnd = 0;
    for (uint32_t i = 0; i < n; i++)
    {
        const auto& v = reports[i];
        auto& o = state.frameReport[i];
        o.frameID = frameOfRealId(v.presentID);
        o.inputSampleTime = v.inputSampleTimeUs;
        o.simStartTime = v.simStartTimeUs;
        o.simEndTime = v.simEndTimeUs;
        o.renderSubmitStartTime = v.renderSubmitStartTimeUs;
        o.renderSubmitEndTime = v.renderSubmitEndTimeUs;
        o.presentStartTime = v.presentStartTimeUs;
        o.presentEndTime = v.presentEndTimeUs;
        o.driverStartTime = v.driverStartTimeUs;
        o.driverEndTime = v.driverEndTimeUs;
        o.osRenderQueueStartTime = v.osRenderQueueStartTimeUs;
        o.osRenderQueueEndTime = v.osRenderQueueEndTimeUs;
        o.gpuRenderStartTime = v.gpuRenderStartTimeUs;
        o.gpuRenderEndTime = v.gpuRenderEndTimeUs;
        o.gpuActiveRenderTimeUs = v.gpuRenderEndTimeUs > v.gpuRenderStartTimeUs
            ? (uint32_t)(v.gpuRenderEndTimeUs - v.gpuRenderStartTimeUs) : 0;
        o.gpuFrameTimeUs = prevEnd && v.gpuRenderEndTimeUs > prevEnd ? (uint32_t)(v.gpuRenderEndTimeUs - prevEnd) : 0;
        prevEnd = v.gpuRenderEndTimeUs;
    }
#endif
    return Result::eOk;
}

void endPresenter()
{
    SlngxPresenter* p;
    {
        std::lock_guard<std::mutex> l(gp);
        gOutOfBand.clear();
        p = running();
        if (!p)
            return;
        p->door->in = nullptr;
        gEnded.insert(p);
    }
    PLOG_WARN("sl-ngx presenter: still running at the device's end: ending it");
    teardown(p);
}

void abandonPresenter()
{
    SlngxPresenter* p;
    {
        std::lock_guard<std::mutex> l(gp);
        gOutOfBand.clear();
        p = running();
        if (!p)
            return;
        p->door->in = nullptr;
        gEnded.insert(p);
    }
    // no Vulkan call and no join: the old device may be lost, and its
    // thread stuck in a call on it; slngxPresenterDestroy joins it. Nor a
    // wait for the application's calls under way, which that thread may hold
    // up: they make none on the old device once they are through (`left`)
    p->left = true;
    {
        std::lock_guard<std::mutex> l(p->m);
        p->stop = true;
        p->lost = true;
    }
    p->cv.notify_all();
    PLOG_WARN("sl-ngx presenter: still running on a replaced device: left there");
}

} // namespace slngx

namespace
{

// What SlngxPresentFrame and SlngxPresentFrames both hold.
template <class T> Frame frameOf(const T& f)
{
    Frame o;
    o.frame = f.frame;
    o.real = f.real;
    o.ready = f.ready;
    o.readyValue = f.readyValue;
    o.released = f.released;
    o.releasedValue = f.releasedValue;
    return o;
}

} // namespace

extern "C" {

SL_NGX_EXPORT VkResult slngxPresenterCreate(const SlngxPresenterDesc* desc, SlngxPresenter** out)
{
    if (!desc || !out || !desc->surface)
        return VK_ERROR_INITIALIZATION_FAILED;
    *out = nullptr;
    if (desc->version != SLNGX_PRESENTER_VERSION)
        return VK_ERROR_INCOMPATIBLE_DRIVER;
    {
        std::lock_guard<std::mutex> l(gp);
        if (running() || gCreating)
        {
            PLOG_ERROR("sl-ngx presenter: one is running already");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        gCreating = true;
    }
    struct Creating
    {
        ~Creating()
        {
            std::lock_guard<std::mutex> l(gp);
            gCreating = false;
        }
    } creating;

    auto* p = new SlngxPresenter;
    auto refuse = [&](VkResult r, const char* why) {
        PLOG_ERROR("sl-ngx presenter: %s", why);
        delete p;
        return r;
    };
    if (!slngx::currentDevice(p->instance, p->pd, p->dev))
        return refuse(VK_ERROR_INITIALIZATION_FAILED, "no device yet (slSetVulkanInfo)");
    p->desc = *desc;
    p->wantW = desc->width, p->wantH = desc->height;
    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(p->pd, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qf(nq);
    vkGetPhysicalDeviceQueueFamilyProperties(p->pd, &nq, qf.data());
    if (desc->queueFamily >= nq || !(qf[desc->queueFamily].queueFlags & VK_QUEUE_GRAPHICS_BIT) ||
        desc->queueIndex >= qf[desc->queueFamily].queueCount)
        return refuse(VK_ERROR_INITIALIZATION_FAILED, "no such graphics queue");
    VkBool32 present = VK_FALSE;
    vkGetPhysicalDeviceSurfaceSupportKHR(p->pd, desc->queueFamily, desc->surface, &present);
    if (!present)
        return refuse(VK_ERROR_INITIALIZATION_FAILED, "the queue family cannot present to the surface");
    VkSurfaceCapabilitiesKHR caps{};
    VkResult r = vkGetPhysicalDeviceSurfaceCapabilitiesKHR(p->pd, desc->surface, &caps);
    if (r != VK_SUCCESS)
        return refuse(r, "no surface capabilities");
    if (!(caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT))
        return refuse(VK_ERROR_FEATURE_NOT_PRESENT, "the surface's images cannot be copied to");
    uint32_t nf = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(p->pd, desc->surface, &nf, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(nf);
    vkGetPhysicalDeviceSurfaceFormatsKHR(p->pd, desc->surface, &nf, formats.data());
    if (std::none_of(formats.begin(), formats.end(), [&](const VkSurfaceFormatKHR& f) {
            return f.format == desc->format && f.colorSpace == desc->colorSpace;
        }))
        return refuse(VK_ERROR_FORMAT_NOT_SUPPORTED, "the surface has no such format and colour space");
    VkFormatProperties fp{};
    vkGetPhysicalDeviceFormatProperties(p->pd, desc->format, &fp);
    if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT))
        return refuse(VK_ERROR_FORMAT_NOT_SUPPORTED, "the format takes no blit");
    vkGetDeviceQueue(p->dev, desc->queueFamily, desc->queueIndex, &p->queue);
#if SLNGX_HAVE_LL2
    p->lowLatency = desc->deviceBits & SLNGX_DEVICE_LOW_LATENCY2;
#endif
#if SLNGX_HAVE_ID2
    p->id2 = desc->deviceBits & SLNGX_DEVICE_PRESENT_ID2;
#endif
#if SLNGX_HAVE_TIMING
    p->timing = (desc->deviceBits & SLNGX_DEVICE_PRESENT_TIMING) && p->id2;
#endif
#if SLNGX_HAVE_M1
    p->maint1 = desc->deviceBits & SLNGX_DEVICE_SWAPCHAIN_MAINTENANCE1;
#endif
    if (p->id2)
    {
        // the device extensions need VK_KHR_get_surface_capabilities2 on the instance
        p->surfaceCaps2 = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfaceCapabilities2KHR>(
            vkGetInstanceProcAddr(p->instance, "vkGetPhysicalDeviceSurfaceCapabilities2KHR"));
        if (!p->surfaceCaps2)
            p->id2 = p->timing = false;
    }
#if SLNGX_HAVE_LL2
    if (p->lowLatency)
    {
        p->setSleepMode = devFn<PFN_vkSetLatencySleepModeNV>(p->dev, "vkSetLatencySleepModeNV");
        p->latencySleep = devFn<PFN_vkLatencySleepNV>(p->dev, "vkLatencySleepNV");
        p->setMarker = devFn<PFN_vkSetLatencyMarkerNV>(p->dev, "vkSetLatencyMarkerNV");
        p->getTimings = devFn<PFN_vkGetLatencyTimingsNV>(p->dev, "vkGetLatencyTimingsNV");
        p->notifyOob = devFn<PFN_vkQueueNotifyOutOfBandNV>(p->dev, "vkQueueNotifyOutOfBandNV");
        p->lowLatency = p->setSleepMode && p->latencySleep && p->setMarker && p->getTimings;
    }
#endif
#if SLNGX_HAVE_TIMING
    if (p->timing)
    {
        p->setTimingQueue = devFn<PFN_vkSetSwapchainPresentTimingQueueSizeEXT>(p->dev,
            "vkSetSwapchainPresentTimingQueueSizeEXT");
        p->pastTiming = devFn<PFN_vkGetPastPresentationTimingEXT>(p->dev, "vkGetPastPresentationTimingEXT");
        p->timeDomains = devFn<PFN_vkGetSwapchainTimeDomainPropertiesEXT>(p->dev,
            "vkGetSwapchainTimeDomainPropertiesEXT");
        p->timing = p->setTimingQueue && p->pastTiming && p->timeDomains;
    }
#endif

#ifdef SLNGX_PACING_LOG
    p->calibrated = devFn<PFN_vkGetCalibratedTimestampsEXT>(p->dev, "vkGetCalibratedTimestampsKHR");
    if (!p->calibrated)
        p->calibrated = devFn<PFN_vkGetCalibratedTimestampsEXT>(p->dev, "vkGetCalibratedTimestampsEXT");
    if (p->calibrated)
    {
        auto domains = (PFN_vkGetPhysicalDeviceCalibrateableTimeDomainsEXT)vkGetInstanceProcAddr(p->instance,
            "vkGetPhysicalDeviceCalibrateableTimeDomainsKHR");
        if (!domains)
            domains = (PFN_vkGetPhysicalDeviceCalibrateableTimeDomainsEXT)vkGetInstanceProcAddr(p->instance,
                "vkGetPhysicalDeviceCalibrateableTimeDomainsEXT");
        VkTimeDomainEXT has[16];
        uint32_t n = 16;
        if (!domains || domains(p->pd, &n, has) < VK_SUCCESS)
            n = 0;
        if (std::count(has, has + n, VK_TIME_DOMAIN_DEVICE_EXT) == 0 ||
            std::count(has, has + n, VK_TIME_DOMAIN_CLOCK_MONOTONIC_EXT) == 0)
            p->calibrated = nullptr; // (Windows has another clock)
    }
#endif

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = desc->queueFamily;
    r = vkCreateCommandPool(p->dev, &pci, nullptr, &p->pool);
    for (auto& s : p->slots)
    {
        if (r != VK_SUCCESS)
            break;
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = p->pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = kPresents;
        r = vkAllocateCommandBuffers(p->dev, &ai, s.cb);
        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        for (auto& sem : s.acquired)
            if (r == VK_SUCCESS)
                r = vkCreateSemaphore(p->dev, &si, nullptr, &sem);
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        if (r == VK_SUCCESS)
            r = vkCreateFence(p->dev, &fci, nullptr, &s.fence);
        VkFenceCreateInfo pfci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        for (auto& f : s.presented)
            if (r == VK_SUCCESS && p->maint1)
                r = vkCreateFence(p->dev, &pfci, nullptr, &f);
    }
    VkSemaphoreTypeCreateInfo tci{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    tci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo tsi{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    tsi.pNext = &tci;
    if (r == VK_SUCCESS)
        r = vkCreateSemaphore(p->dev, &tsi, nullptr, &p->sleepSem);
#if SLNGX_WINDOWS_PRESENTS
    if (r == VK_SUCCESS)
        r = vkCreateSemaphore(p->dev, &tsi, nullptr, &p->copySem);
#endif
    // GPU time of the copies, where the queue family keeps timestamps
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(p->pd, &props);
    if (r == VK_SUCCESS && qf[desc->queueFamily].timestampValidBits)
    {
        VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qci.queryCount = kSlots * kPresents * 2;
        if (vkCreateQueryPool(p->dev, &qci, nullptr, &p->queries) != VK_SUCCESS)
            p->queries = VK_NULL_HANDLE;
        p->tsPeriodNs = props.limits.timestampPeriod;
    }
    if (r == VK_SUCCESS)
        r = makeSwapchain(p);
    if (r != VK_SUCCESS)
    {
        PLOG_ERROR("sl-ngx presenter: not made: %d", r);
        teardown(p);
        delete p;
        return r;
    }
#if SLNGX_HAVE_LL2
    bool tell = false;
    if (p->lowLatency && p->notifyOob)
    {
        std::lock_guard<std::mutex> l(gp);
        tell = gOutOfBand.insert(p->queue).second;
    }
    if (tell)
    {
        VkOutOfBandQueueTypeInfoNV oob{VK_STRUCTURE_TYPE_OUT_OF_BAND_QUEUE_TYPE_INFO_NV};
        oob.queueType = VK_OUT_OF_BAND_QUEUE_TYPE_PRESENT_NV;
        p->notifyOob(p->queue, &oob);
    }
#endif
    p->stats.version = SLNGX_PRESENTER_VERSION;
    p->stats.lowLatency = p->lowLatency;
    p->thread = std::thread(run, p);
    {
        std::lock_guard<std::mutex> l(gp);
        letIn(p);
    }
    *out = p;
    return VK_SUCCESS;
}

namespace
{

bool validImage(const SlngxPresentImage& i)
{
    // the presenter leaves the image in its layout: a barrier can go to
    // neither of these
    return i.image && i.width && i.height && i.layout != VK_IMAGE_LAYOUT_UNDEFINED &&
        i.layout != VK_IMAGE_LAYOUT_PREINITIALIZED;
}

// Hands a frame over (slngxPresent, slngxPresentMulti): `p` is not null.
VkResult handOver(SlngxPresenter* p, const Frame& f, uint64_t timeoutNs)
{
    if (!f.ready || !validImage(f.real) || !std::all_of(f.generated, f.generated + f.count, validImage))
        return VK_ERROR_INITIALIZATION_FAILED;
    if (!live(p))
        return VK_ERROR_DEVICE_LOST;
    std::unique_lock<std::mutex> l(p->m);
    // (asked with `m` held: a wait lets it go)
    auto again = [&] { return p->refusedFrames && p->refusedReady == f.ready && p->refusedValue == f.readyValue; };
    auto notTaken = [&] {
        if (!again())
            p->refusedFrames++;
        p->refusedReady = f.ready, p->refusedValue = f.readyValue;
        return VK_TIMEOUT;
    };
    auto refused = [&]() -> VkResult {
        if (p->lost)
            return VK_ERROR_DEVICE_LOST;
        if (p->failed != VK_SUCCESS)
            return p->failed;
        if (p->paused)
            return VK_NOT_READY;
        return VK_SUCCESS;
    };
    if (VkResult r = refused(); r != VK_SUCCESS)
        return r;
    // one frame waits while one is presented: more would only add latency
    // (but for a late set, below)
    auto taken = [&] { return p->queued.empty() || p->paused || p->lost || p->failed != VK_SUCCESS; };
    if (timeoutNs >= (uint64_t)INT64_MAX / 2) // beyond what a signed duration holds: unbounded
        p->cv.wait(l, taken);
    else if (!p->cv.wait_for(l, std::chrono::nanoseconds((int64_t)timeoutNs), taken))
    {
        // The set in hand is late. Refused, this rendered frame is lost and its
        // work on the card done all the same, which makes the next set late
        // too: with several generated frames in a set, one late set lost every
        // second rendered frame for seconds. It waits as a second instead, and
        // the application then waits for its images before it draws another.
        // Not for a window that takes no frames, where all that waits is
        // dropped anyway, nor behind a rendered frame alone, whose present
        // mode this one would change (below).
        if (f.count < 2 || !timeoutNs || p->queued.size() > 1 || !p->queued.front().count || takesNoFrames(p))
            return notTaken();
    }
    if (VkResult r = refused(); r != VK_SUCCESS)
        return r;
    p->queued.push_back(f);
    p->queued.back().refusedBefore = p->refusedFrames - (again() ? 1 : 0);
    p->refusedFrames = 0;
    p->queued.back().queuedAt = Clock::now();
    // FIFO from the first generated frame on, until the application chooses again
    if (f.count)
        p->wantMode = VK_PRESENT_MODE_FIFO_KHR;
    p->stats.framesAccepted++;
    l.unlock();
    p->cv.notify_all();
    return VK_SUCCESS;
}

} // namespace

SL_NGX_EXPORT VkResult slngxPresent(SlngxPresenter* p, const SlngxPresentFrame* f, uint64_t timeoutNs)
{
    if (!p || !f || f->version != SLNGX_PRESENTER_VERSION)
        return VK_ERROR_INITIALIZATION_FAILED;
    Frame o = frameOf(*f);
    o.count = f->generated.image ? 1 : 0;
    o.generated[0] = f->generated;
    return handOver(p, o, timeoutNs);
}

SL_NGX_EXPORT VkResult slngxPresentMulti(SlngxPresenter* p, const SlngxPresentFrames* f, uint64_t timeoutNs)
{
    if (!p || !f || f->version != SLNGX_MULTI_VERSION || f->generatedCount > SLNGX_MULTI_MAX ||
        (f->generatedCount && !f->generated))
        return VK_ERROR_INITIALIZATION_FAILED;
    Frame o = frameOf(*f);
    o.count = f->generatedCount;
    std::copy_n(f->generated, f->generatedCount, o.generated);
    return handOver(p, o, timeoutNs);
}

SL_NGX_EXPORT void slngxPresenterResize(SlngxPresenter* p, uint32_t width, uint32_t height)
{
    if (!live(p))
        return;
    std::lock_guard<std::mutex> l(p->m);
    if (p->wantW != width || p->wantH != height)
    {
        p->wantW = width, p->wantH = height;
        p->remake = true;
    }
}

SL_NGX_EXPORT VkResult slngxPresenterPause(SlngxPresenter* p)
{
    if (!live(p))
        return VK_ERROR_DEVICE_LOST;
    std::unique_lock<std::mutex> l(p->m);
    p->paused = true;
    p->cv.notify_all();
    p->cv.wait(l, [&] { return !p->busy; });
    // always: the thread is done once it has submitted, not once the GPU is
    const VkResult r = drain(p, l);
    return p->lost ? VK_ERROR_DEVICE_LOST : r;
}

SL_NGX_EXPORT void slngxPresenterResume(SlngxPresenter* p)
{
    if (!live(p))
        return;
    {
        std::lock_guard<std::mutex> l(p->m);
        p->paused = false;
        p->haveLastReady = false;
        p->lateFrames = 0;
        // the pace starts over: the frames before the pause say nothing
        p->haveBusyEnd = false;
        p->pacing = false;
        p->paceStreak = 0;
        p->queuedAvgMs = p->idleAvgMs = p->readyWaitAvgMs = 0;
    }
    p->cv.notify_all();
}

SL_NGX_EXPORT VkResult slngxPresenterPace(SlngxPresenter* p, uint32_t frame, uint64_t timeoutNs)
{
    const Use use(p); // Destroy and the presenter's end wait for it
    if (!use)
        return VK_ERROR_DEVICE_LOST;
    VkResult r = VK_SUCCESS;
    {
        std::unique_lock<std::mutex> l(p->m);
        if (p->lost)
            r = VK_ERROR_DEVICE_LOST;
        else if (p->pacing && !p->paused && !p->ending && p->failed == VK_SUCCESS && p->intervalAvgNs > 0)
        {
            // the frame before can be two behind the one the presenter
            // shows (one queued, the other still on its way to it) as the
            // pace turns on: two of its frame intervals, and half of one
            // again
            const uint64_t cap = (uint64_t)(p->intervalAvgNs * 2.5);
            const uint64_t ns = std::min(timeoutNs, cap);
            const uint32_t before = frame - 1;
            auto done = [&] {
                return p->ending || p->paused || p->lost || p->failed != VK_SUCCESS || !p->pacing ||
                    (p->haveTaken && (int32_t)(p->lastTaken - before) >= 0);
            };
            p->pacedFrames++;
            if (!p->cv.wait_for(l, std::chrono::nanoseconds((int64_t)ns), done))
            {
                // the frame before never came (the application stopped
                // handing frames over without a pause) or came late (the
                // presenter fell behind): no pace until ten frames queue
                // again, rather than this wait on every frame
                p->paceTimeouts++;
                p->pacing = false;
                p->paceStreak = 0;
                r = VK_TIMEOUT;
            }
            else if (p->lost)
                r = VK_ERROR_DEVICE_LOST;
        }
    }
    return r;
}

SL_NGX_EXPORT VkResult slngxPresenterGetPace(SlngxPresenter* p, SlngxPresenterPaceStats* out)
{
    if (!p || !out || out->version != SLNGX_PACE_VERSION)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (!live(p))
        return VK_ERROR_DEVICE_LOST;
    std::lock_guard<std::mutex> l(p->m);
    out->pacing = p->pacing ? 1 : 0;
    out->queuedMs = (float)p->queuedAvgMs;
    out->idleMs = (float)p->idleAvgMs;
    out->readyWaitMs = (float)p->readyWaitAvgMs;
    out->pacedFrames = p->pacedFrames;
    out->paceTimeouts = p->paceTimeouts;
    return VK_SUCCESS;
}

SL_NGX_EXPORT VkResult slngxPresenterGetWindow(SlngxPresenter* p, SlngxPresenterWindow* out)
{
    if (!p || !out || out->version != SLNGX_WINDOW_VERSION)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (!live(p))
        return VK_ERROR_DEVICE_LOST;
    // never swapLock: a present that blocks holds it
    std::lock_guard<std::mutex> l(p->m);
    const auto waited = p->waitingFor ? Clock::now() - p->waitFrom : Clock::duration::zero();
    out->blocked = takesNoFrames(p) ? 1 : 0;
    out->waitingFor = p->waitingFor;
    out->waitMs = std::chrono::duration<float, std::milli>(waited).count();
    out->blocks = p->blocks;
    out->framesDropped = p->windowDropped;
    out->imageTimeouts = p->windowTimeouts[SLNGX_WINDOW_WAIT_IMAGE];
    out->presentedTimeouts = p->windowTimeouts[SLNGX_WINDOW_WAIT_PRESENTED];
    return VK_SUCCESS;
}

SL_NGX_EXPORT VkResult slngxPresenterSetGate(SlngxPresenter* p, const SlngxPresentGate* gate)
{
    if (!p || (gate && (gate->version != SLNGX_GATE_VERSION || !gate->shown || !gate->present)))
        return VK_ERROR_INITIALIZATION_FAILED;
    if (!live(p))
        return VK_ERROR_DEVICE_LOST;
    // (the lock is the presenter's thread's for a call of the gate at most:
    // once it is had, the gate before is not called again)
    std::lock_guard<std::mutex> l(p->gateLock);
    p->gate = gate ? *gate : SlngxPresentGate{};
    p->gateArmed = false;
    return VK_SUCCESS;
}

SL_NGX_EXPORT VkResult slngxPresenterSetPresentHook(SlngxPresenter* p, const SlngxPresentHook* hook)
{
    if (!p || (hook && (hook->version != SLNGX_PRESENT_HOOK_VERSION || !hook->begin || !hook->end)))
        return VK_ERROR_INITIALIZATION_FAILED;
    const Use use(p);
    if (!use)
        return VK_ERROR_DEVICE_LOST;
    std::lock_guard<std::mutex> l(p->hookLock); // (a present's, from its `begin` to its `end`)
    p->hook = hook ? *hook : SlngxPresentHook{};
    return VK_SUCCESS;
}

SL_NGX_EXPORT VkResult slngxPresenterSetPresentMode(SlngxPresenter* p, VkPresentModeKHR wanted, VkPresentModeKHR* used)
{
    if (!p || (wanted != VK_PRESENT_MODE_FIFO_KHR && wanted != VK_PRESENT_MODE_FIFO_RELAXED_KHR &&
                  wanted != VK_PRESENT_MODE_MAILBOX_KHR && wanted != VK_PRESENT_MODE_IMMEDIATE_KHR))
        return VK_ERROR_INITIALIZATION_FAILED;
    const Use use(p);
    if (!use)
        return VK_ERROR_DEVICE_LOST;
    std::lock_guard<std::mutex> l(p->m);
    p->wantMode = offered(p, wanted); // (the next frame's: process)
    if (used)
        *used = p->wantMode;
    return VK_SUCCESS;
}

SL_NGX_EXPORT VkResult slngxPresenterGetPresentMode(SlngxPresenter* p, VkPresentModeKHR* mode)
{
    if (!p || !mode)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (!live(p))
        return VK_ERROR_DEVICE_LOST;
    std::lock_guard<std::mutex> l(p->m);
    *mode = p->mode;
    return VK_SUCCESS;
}

SL_NGX_EXPORT void slngxPresenterDestroy(SlngxPresenter* p)
{
    bool wasRunning = false, ended = false;
    {
        std::lock_guard<std::mutex> l(gp);
        if (live(p))
        {
            wasRunning = true;
            p->door->in = nullptr;
        }
        else if (p)
            ended = gEnded.erase(p) > 0;
    }
    if (wasRunning)
    {
        teardown(p);
        discard(p);
        PLOG_INFO("sl-ngx presenter: ended");
    }
    else if (ended)
    {
        // ended under the application: its Vulkan objects are destroyed
        // already, or were left on a replaced device; only its thread may
        // remain, and a Reflex or PCL call may still wait there
        waitUses(p);
        if (p->thread.joinable())
            p->thread.join();
        discard(p);
    }
}

SL_NGX_EXPORT VkResult slngxPresenterGetStats(SlngxPresenter* p, SlngxPresenterStats* out)
{
    if (!p || !out || out->version != SLNGX_PRESENTER_VERSION)
        return VK_ERROR_INITIALIZATION_FAILED;
    const Use use(p);
    if (!use)
        return VK_ERROR_DEVICE_LOST;
    uint32_t reports = 0;
#if SLNGX_HAVE_LL2
    if (p->lowLatency && p->getTimings)
    {
        std::lock_guard<std::mutex> s(p->swapLock);
        if (p->swapchain && !p->left)
        {
            VkGetLatencyMarkerInfoNV info{VK_STRUCTURE_TYPE_GET_LATENCY_MARKER_INFO_NV};
            p->getTimings(p->dev, p->swapchain, &info); // the count alone
            reports = info.timingCount;
        }
    }
#endif
    countShown(p);
    std::lock_guard<std::mutex> l(p->m);
    *out = p->stats;
    out->latencyReports = reports;
    return VK_SUCCESS;
}

} // extern "C"
