// SPDX-License-Identifier: MIT
//
// Tests without a graphics card: the library's own sources, linked with
// stand-ins for every Vulkan and NGX function they call (`make unit` needs
// NVIDIA's headers, not its library, and no Vulkan loader). They cover what a
// card does not do on demand: a queue that is stuck, a present that blocks, a
// window that gives no image. What NGX makes of its inputs and how a real
// driver behaves they cannot show: tests/smoke and tests/present do.
//
// unit [part of a test's name]: runs those tests, all without one.

#include <vulkan/vulkan.h>

#include "sl/sl.h"
#include "sl/sl_dlss.h"
#include "sl/sl_dlss_d.h"
#include "sl/sl_helpers_vk.h"
#include "sl/sl_pcl.h"
#include "sl/sl_reflex.h"
#include "sl_ngx/present.h"
#if __has_include("sl_ngx/number.h")
#include "sl_ngx/number.h"
#endif
#include "../src/internal.h" // SLNGX_WINDOWS_PRESENTS

#include <nvsdk_ngx_vk.h>
#include <nvsdk_ngx_helpers_vk.h>
#include <nvsdk_ngx_helpers_dlssd_vk.h>
#include <nvsdk_ngx_helpers_dlssg_vk.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif
#endif

using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

namespace
{

int gFailed = 0;
const char* gTest = "";

// The sleeps of the tests, which stand for an application's frames. On Windows
// they do not keep to the ticks of its timer, 15.6 ms apart: a frame every
// 20 ms would come after 15 or 31. The ticks themselves stay as they are, so
// that the presenter's own sleeps are tested with them.
void sleepUntil(Clock::time_point at)
{
#ifdef _WIN32
    struct Timer
    {
        HANDLE handle = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
        ~Timer()
        {
            if (handle)
                CloseHandle(handle);
        }
    };
    static thread_local Timer timer;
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

void sleepFor(Clock::duration time)
{
#ifdef _WIN32
    sleepUntil(Clock::now() + time);
#else
    std::this_thread::sleep_for(time);
#endif
}

#define CHECK(what)                                                                                                    \
    do                                                                                                                 \
        if (!(what))                                                                                                   \
        {                                                                                                              \
            std::printf("  %s:%d: not so: %s\n", gTest, __LINE__, #what);                                              \
            gFailed++;                                                                                                 \
        }                                                                                                              \
    while (0)

// ---- the stand-in device ----

struct Submit
{
    std::vector<std::pair<VkSemaphore, uint64_t>> timelines;
    VkFence fence = VK_NULL_HANDLE;
};

struct Device
{
    std::mutex m;
    std::condition_variable cv;
    uint64_t handles = 0x1000;
    std::map<VkSemaphore, uint64_t> timeline;
    std::set<VkSemaphore> semaphores;
    std::map<VkFence, bool> fences;
    std::map<VkSwapchainKHR, VkPresentModeKHR> swapchains; // not destroyed
    std::map<VkDevice, VkSwapchainKHR> current; // the surface's one that is not retired
    uint32_t nextImage = 0;
    VkExtent2D extent{0xffffffffu, 0xffffffffu}; // the surface's
    std::vector<VkPresentModeKHR> modes{VK_PRESENT_MODE_FIFO_KHR, VK_PRESENT_MODE_MAILBOX_KHR,
        VK_PRESENT_MODE_IMMEDIATE_KHR};

    // what goes wrong
    bool queueStuck = false;     // submits stay pending, vkQueueWaitIdle waits
    bool noImages = false;       // vkAcquireNextImageKHR has none
    bool imagesAfterFirst = true; // (false: one image, then none)
    bool presentBlocks = false;  // vkQueuePresentKHR does not return
    bool holdPresentFences = false;
    VkResult presentAnswers = VK_SUCCESS;
    std::atomic<int> askTakesMs{0}, presentTakesMs{0}; // what a semaphore's value and a present take
    bool holdWaiter = false; // a wait for a semaphore by gHeldWaiter's thread does not return

    std::vector<Submit> pending;
    std::vector<VkFence> heldFences;
    // called once, from within the presenter's next such call
    std::function<void()> duringQueueWait, duringCreateSwapchain, afterSize;
    void once(std::function<void()>& f)
    {
        std::function<void()> now;
        {
            std::lock_guard<std::mutex> l(m);
            now.swap(f);
        }
        if (now)
            now();
    }

    // what was done
    uint32_t submits = 0, acquires = 0, presents = 0, queueWaits = 0, markers = 0, toldOutOfBand = 0, swapchainsDestroyed = 0,
             swapchainsHandedOver = 0;
    bool inPresent = false, waiterHeld = false;
    VkSwapchainKHR presentedTo = VK_NULL_HANDLE;
    std::vector<std::string> events; // "begin", "present", "end"
    std::vector<uint64_t> presentIds;

    template <class T> T handle()
    {
        return reinterpret_cast<T>(handles++);
    }
    void done(const Submit& s)
    {
        for (auto& [sem, v] : s.timelines)
            timeline[sem] = v;
        if (s.fence)
            fences[s.fence] = true;
    }
    template <class F> void change(F f)
    {
        {
            std::lock_guard<std::mutex> l(m);
            f(*this);
            if (!queueStuck)
            {
                for (auto& s : pending)
                    done(s);
                pending.clear();
            }
            if (!holdPresentFences)
            {
                for (auto f : heldFences)
                    fences[f] = true;
                heldFences.clear();
            }
        }
        cv.notify_all();
    }
    template <class F> auto read(F f)
    {
        std::lock_guard<std::mutex> l(m);
        return f(*this);
    }
    template <class F> bool waitFor(F f, Clock::duration most = 3s)
    {
        std::unique_lock<std::mutex> l(m);
        return cv.wait_for(l, most, [&] { return f(*this); });
    }
};

std::unique_ptr<Device> dev = std::make_unique<Device>();
thread_local bool gHeldWaiter = false; // (Device::holdWaiter)

Clock::duration ns(uint64_t v)
{
    return std::chrono::nanoseconds(std::min<uint64_t>(v, 3600ull * 1000000000ull));
}

} // namespace

// ---- Vulkan ----

extern "C" {

VkResult vkCreateSemaphore(VkDevice, const VkSemaphoreCreateInfo* ci, const VkAllocationCallbacks*, VkSemaphore* out)
{
    std::lock_guard<std::mutex> l(dev->m);
    *out = dev->handle<VkSemaphore>();
    dev->semaphores.insert(*out);
    auto t = static_cast<const VkSemaphoreTypeCreateInfo*>(ci->pNext);
    if (t && t->semaphoreType == VK_SEMAPHORE_TYPE_TIMELINE)
        dev->timeline[*out] = t->initialValue;
    return VK_SUCCESS;
}
void vkDestroySemaphore(VkDevice, VkSemaphore s, const VkAllocationCallbacks*)
{
    std::lock_guard<std::mutex> l(dev->m);
    dev->semaphores.erase(s);
}
VkResult vkGetSemaphoreCounterValue(VkDevice, VkSemaphore s, uint64_t* v)
{
    if (int ms = dev->askTakesMs)
        sleepFor(std::chrono::milliseconds(ms));
    std::lock_guard<std::mutex> l(dev->m);
    *v = dev->timeline[s];
    return VK_SUCCESS;
}
VkResult vkSignalSemaphore(VkDevice, const VkSemaphoreSignalInfo* i)
{
    {
        std::lock_guard<std::mutex> l(dev->m);
        dev->timeline[i->semaphore] = i->value;
    }
    dev->cv.notify_all();
    return VK_SUCCESS;
}
VkResult vkWaitSemaphores(VkDevice, const VkSemaphoreWaitInfo* i, uint64_t timeout)
{
    std::unique_lock<std::mutex> l(dev->m);
    const bool reached =
        dev->cv.wait_for(l, ns(timeout), [&] { return dev->timeline[i->pSemaphores[0]] >= i->pValues[0]; });
    if (gHeldWaiter && dev->holdWaiter)
    {
        dev->waiterHeld = true;
        dev->cv.notify_all();
        dev->cv.wait(l, [] { return !dev->holdWaiter; });
    }
    return reached ? VK_SUCCESS : VK_TIMEOUT;
}
VkResult vkCreateFence(VkDevice, const VkFenceCreateInfo* ci, const VkAllocationCallbacks*, VkFence* out)
{
    std::lock_guard<std::mutex> l(dev->m);
    *out = dev->handle<VkFence>();
    dev->fences[*out] = ci->flags & VK_FENCE_CREATE_SIGNALED_BIT;
    return VK_SUCCESS;
}
void vkDestroyFence(VkDevice, VkFence, const VkAllocationCallbacks*) {}
VkResult vkGetFenceStatus(VkDevice, VkFence f)
{
    std::lock_guard<std::mutex> l(dev->m);
    return dev->fences[f] ? VK_SUCCESS : VK_NOT_READY;
}
VkResult vkResetFences(VkDevice, uint32_t n, const VkFence* f)
{
    std::lock_guard<std::mutex> l(dev->m);
    for (uint32_t i = 0; i < n; i++)
        dev->fences[f[i]] = false;
    return VK_SUCCESS;
}
VkResult vkWaitForFences(VkDevice, uint32_t n, const VkFence* f, VkBool32, uint64_t timeout)
{
    std::unique_lock<std::mutex> l(dev->m);
    return dev->cv.wait_for(l, ns(timeout), [&] { return std::all_of(f, f + n, [](VkFence x) { return dev->fences[x]; }); })
        ? VK_SUCCESS : VK_TIMEOUT;
}
VkResult vkQueueSubmit(VkQueue, uint32_t n, const VkSubmitInfo* infos, VkFence fence)
{
    {
        std::lock_guard<std::mutex> l(dev->m);
        dev->submits++;
        Submit s;
        s.fence = fence;
        for (uint32_t i = 0; i < n; i++)
        {
            auto t = static_cast<const VkTimelineSemaphoreSubmitInfo*>(infos[i].pNext);
            for (uint32_t k = 0; k < infos[i].signalSemaphoreCount; k++)
                if (dev->timeline.count(infos[i].pSignalSemaphores[k]))
                    s.timelines.emplace_back(infos[i].pSignalSemaphores[k], t->pSignalSemaphoreValues[k]);
        }
        if (dev->queueStuck)
            dev->pending.push_back(s);
        else
            dev->done(s);
    }
    dev->cv.notify_all();
    return VK_SUCCESS;
}
VkResult vkQueueWaitIdle(VkQueue)
{
    dev->once(dev->duringQueueWait);
    std::unique_lock<std::mutex> l(dev->m);
    dev->queueWaits++;
    dev->cv.notify_all();
    dev->cv.wait(l, [] { return !dev->queueStuck; });
    return VK_SUCCESS;
}
VkResult vkCreateSwapchainKHR(VkDevice device, const VkSwapchainCreateInfoKHR* ci, const VkAllocationCallbacks*, VkSwapchainKHR* out)
{
    dev->once(dev->duringCreateSwapchain);
    {
        std::lock_guard<std::mutex> l(dev->m);
        VkSwapchainKHR& current = dev->current[device];
        const bool inUse = current && current != ci->oldSwapchain;
        if (inUse || (ci->oldSwapchain && ci->oldSwapchain != current)) // (the second: retired already)
            return inUse ? VK_ERROR_NATIVE_WINDOW_IN_USE_KHR : VK_ERROR_INITIALIZATION_FAILED;
        dev->swapchainsHandedOver += current != VK_NULL_HANDLE;
        *out = current = dev->handle<VkSwapchainKHR>();
        dev->swapchains[*out] = ci->presentMode;
    }
    dev->cv.notify_all();
    return VK_SUCCESS;
}
void vkDestroySwapchainKHR(VkDevice device, VkSwapchainKHR s, const VkAllocationCallbacks*)
{
    std::lock_guard<std::mutex> l(dev->m);
    if (dev->current[device] == s)
        dev->current[device] = VK_NULL_HANDLE;
    dev->swapchains.erase(s);
    dev->swapchainsDestroyed++;
}
VkResult vkGetSwapchainImagesKHR(VkDevice, VkSwapchainKHR, uint32_t* n, VkImage* out)
{
    if (out)
        for (uint32_t i = 0; i < *n; i++)
            out[i] = reinterpret_cast<VkImage>(0x10ull + i);
    *n = 3;
    return VK_SUCCESS;
}
VkResult vkAcquireNextImageKHR(VkDevice, VkSwapchainKHR, uint64_t, VkSemaphore, VkFence, uint32_t* index)
{
    std::lock_guard<std::mutex> l(dev->m);
    if (dev->noImages)
        return VK_NOT_READY;
    if (!dev->imagesAfterFirst)
        dev->noImages = true;
    dev->acquires++;
    *index = dev->nextImage++ % 3;
    return VK_SUCCESS;
}
VkResult vkQueuePresentKHR(VkQueue, const VkPresentInfoKHR* pi)
{
    if (int ms = dev->presentTakesMs)
        sleepFor(std::chrono::milliseconds(ms));
    std::unique_lock<std::mutex> l(dev->m);
    dev->inPresent = true;
    dev->presentedTo = pi->pSwapchains[0];
    dev->events.push_back("present");
    dev->cv.notify_all();
    dev->cv.wait(l, [] { return !dev->presentBlocks; });
    dev->inPresent = false;
    dev->presents++;
    const VkResult answer = dev->presentAnswers;
    for (auto n = static_cast<const VkBaseInStructure*>(pi->pNext); n; n = n->pNext)
        if (n->sType == VK_STRUCTURE_TYPE_PRESENT_ID_KHR)
            dev->presentIds.push_back(reinterpret_cast<const VkPresentIdKHR*>(n)->pPresentIds[0]);
    for (auto n = static_cast<const VkBaseInStructure*>(pi->pNext); n; n = n->pNext)
        if (n->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_EXT)
        {
            VkFence f = reinterpret_cast<const VkSwapchainPresentFenceInfoEXT*>(n)->pFences[0];
            if (dev->holdPresentFences)
                dev->heldFences.push_back(f);
            else
                dev->fences[f] = true;
        }
    l.unlock();
    dev->cv.notify_all();
    return answer;
}
VkResult vkGetPhysicalDeviceSurfaceCapabilitiesKHR(VkPhysicalDevice, VkSurfaceKHR, VkSurfaceCapabilitiesKHR* c)
{
    *c = {};
    c->minImageCount = 2;
    c->currentExtent = dev->read([](Device& d) { return d.extent; });
    c->minImageExtent = {1, 1};
    c->maxImageExtent = {8192, 8192};
    c->supportedTransforms = c->currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    c->supportedCompositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    c->supportedUsageFlags = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    dev->once(dev->afterSize);
    return VK_SUCCESS;
}
VkResult vkGetPhysicalDeviceSurfacePresentModesKHR(VkPhysicalDevice, VkSurfaceKHR, uint32_t* n, VkPresentModeKHR* out)
{
    std::lock_guard<std::mutex> l(dev->m);
    if (out)
        std::copy_n(dev->modes.begin(), *n, out);
    *n = (uint32_t)dev->modes.size();
    return VK_SUCCESS;
}
VkResult vkGetPhysicalDeviceSurfaceFormatsKHR(VkPhysicalDevice, VkSurfaceKHR, uint32_t* n, VkSurfaceFormatKHR* out)
{
    if (out)
        out[0] = {VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
    *n = 1;
    return VK_SUCCESS;
}
VkResult vkGetPhysicalDeviceSurfaceSupportKHR(VkPhysicalDevice, uint32_t, VkSurfaceKHR, VkBool32* yes)
{
    *yes = VK_TRUE;
    return VK_SUCCESS;
}
void vkGetPhysicalDeviceQueueFamilyProperties(VkPhysicalDevice, uint32_t* n, VkQueueFamilyProperties* out)
{
    if (out)
    {
        out[0] = {};
        out[0].queueFlags = VK_QUEUE_GRAPHICS_BIT;
        out[0].queueCount = 2;
    }
    *n = 1;
}
void vkGetPhysicalDeviceFormatProperties(VkPhysicalDevice, VkFormat, VkFormatProperties* p)
{
    *p = {};
    p->optimalTilingFeatures = VK_FORMAT_FEATURE_BLIT_DST_BIT;
}
void vkGetPhysicalDeviceProperties(VkPhysicalDevice, VkPhysicalDeviceProperties* p)
{
    std::memset(static_cast<void*>(p), 0, sizeof *p);
}
void vkGetDeviceQueue(VkDevice, uint32_t, uint32_t, VkQueue* q)
{
    *q = reinterpret_cast<VkQueue>(0x77ull);
}
VkResult vkCreateCommandPool(VkDevice, const VkCommandPoolCreateInfo*, const VkAllocationCallbacks*, VkCommandPool* p)
{
    std::lock_guard<std::mutex> l(dev->m);
    *p = dev->handle<VkCommandPool>();
    return VK_SUCCESS;
}
void vkDestroyCommandPool(VkDevice, VkCommandPool, const VkAllocationCallbacks*) {}
VkResult vkAllocateCommandBuffers(VkDevice, const VkCommandBufferAllocateInfo* i, VkCommandBuffer* out)
{
    std::lock_guard<std::mutex> l(dev->m);
    for (uint32_t k = 0; k < i->commandBufferCount; k++)
        out[k] = dev->handle<VkCommandBuffer>();
    return VK_SUCCESS;
}
VkResult vkResetCommandBuffer(VkCommandBuffer, VkCommandBufferResetFlags) { return VK_SUCCESS; }
VkResult vkBeginCommandBuffer(VkCommandBuffer, const VkCommandBufferBeginInfo*) { return VK_SUCCESS; }
VkResult vkEndCommandBuffer(VkCommandBuffer) { return VK_SUCCESS; }
void vkCmdPipelineBarrier(VkCommandBuffer, VkPipelineStageFlags, VkPipelineStageFlags, VkDependencyFlags, uint32_t,
    const VkMemoryBarrier*, uint32_t, const VkBufferMemoryBarrier*, uint32_t, const VkImageMemoryBarrier*)
{
}
void vkCmdBlitImage(VkCommandBuffer, VkImage, VkImageLayout, VkImage, VkImageLayout, uint32_t, const VkImageBlit*, VkFilter) {}
void vkCmdResetQueryPool(VkCommandBuffer, VkQueryPool, uint32_t, uint32_t) {}
void vkCmdWriteTimestamp(VkCommandBuffer, VkPipelineStageFlagBits, VkQueryPool, uint32_t) {}
VkResult vkCreateQueryPool(VkDevice, const VkQueryPoolCreateInfo*, const VkAllocationCallbacks*, VkQueryPool*)
{
    return VK_ERROR_OUT_OF_HOST_MEMORY; // (the family above keeps no timestamps either)
}
void vkDestroyQueryPool(VkDevice, VkQueryPool, const VkAllocationCallbacks*) {}
VkResult vkGetQueryPoolResults(VkDevice, VkQueryPool, uint32_t, uint32_t, size_t, void*, VkDeviceSize, VkQueryResultFlags)
{
    return VK_NOT_READY;
}
VkResult vkCreateEvent(VkDevice, const VkEventCreateInfo*, const VkAllocationCallbacks*, VkEvent* e)
{
    std::lock_guard<std::mutex> l(dev->m);
    *e = dev->handle<VkEvent>();
    return VK_SUCCESS;
}
void vkDestroyEvent(VkDevice, VkEvent, const VkAllocationCallbacks*) {}
VkResult vkGetEventStatus(VkDevice, VkEvent) { return VK_EVENT_SET; }
VkResult vkResetEvent(VkDevice, VkEvent) { return VK_SUCCESS; }
void vkCmdSetEvent(VkCommandBuffer, VkEvent, VkPipelineStageFlags) {}
VkResult vkEnumerateDeviceExtensionProperties(VkPhysicalDevice, const char*, uint32_t* n, VkExtensionProperties*)
{
    *n = 0;
    return VK_SUCCESS;
}
VkResult vkEnumerateInstanceExtensionProperties(const char*, uint32_t* n, VkExtensionProperties*)
{
    *n = 0;
    return VK_SUCCESS;
}

static VkResult setSleepMode(VkDevice, VkSwapchainKHR, const VkLatencySleepModeInfoNV*) { return VK_SUCCESS; }
static VkResult latencySleep(VkDevice, VkSwapchainKHR, const VkLatencySleepInfoNV* i)
{
    {
        std::lock_guard<std::mutex> l(dev->m);
        dev->timeline[i->signalSemaphore] = i->value;
    }
    dev->cv.notify_all();
    return VK_SUCCESS;
}
static void setMarker(VkDevice, VkSwapchainKHR, const VkSetLatencyMarkerInfoNV* i)
{
    std::lock_guard<std::mutex> l(dev->m);
    // (the presenter's own are the out of band ones)
    if (i->marker == VK_LATENCY_MARKER_SIMULATION_START_NV)
        dev->markers++;
}
static void getTimings(VkDevice, VkSwapchainKHR, VkGetLatencyMarkerInfoNV* i) { i->timingCount = 0; }
static void notifyOob(VkQueue, const VkOutOfBandQueueTypeInfoNV*)
{
    std::lock_guard<std::mutex> l(dev->m);
    dev->toldOutOfBand++;
}

PFN_vkVoidFunction vkGetDeviceProcAddr(VkDevice, const char* name)
{
    const std::pair<const char*, PFN_vkVoidFunction> known[] = {
        {"vkSetLatencySleepModeNV", (PFN_vkVoidFunction)setSleepMode},
        {"vkLatencySleepNV", (PFN_vkVoidFunction)latencySleep},
        {"vkSetLatencyMarkerNV", (PFN_vkVoidFunction)setMarker},
        {"vkGetLatencyTimingsNV", (PFN_vkVoidFunction)getTimings},
        {"vkQueueNotifyOutOfBandNV", (PFN_vkVoidFunction)notifyOob},
    };
    for (auto& [n, f] : known)
        if (!std::strcmp(n, name))
            return f;
    return nullptr;
}
PFN_vkVoidFunction vkGetInstanceProcAddr(VkInstance, const char*) { return nullptr; }

} // extern "C"

// ---- NGX ----

namespace
{

struct Value
{
    char kind = 0; // u, i, f, l (64 bit), p
    double number = 0;
    void* pointer = nullptr;
};

struct Params final : NVSDK_NGX_Parameter
{
    std::map<std::string, Value> v;
    void Set(const char* n, unsigned long long x) override { v[n] = {'l', (double)x, nullptr}; }
    void Set(const char* n, float x) override { v[n] = {'f', x, nullptr}; }
    void Set(const char* n, double x) override { v[n] = {'f', x, nullptr}; }
    void Set(const char* n, unsigned int x) override { v[n] = {'u', (double)x, nullptr}; }
    void Set(const char* n, int x) override { v[n] = {'i', (double)x, nullptr}; }
    void Set(const char*, ID3D11Resource*) override {}
    void Set(const char*, ID3D12Resource*) override {}
    void Set(const char* n, void* x) override { v[n] = {'p', 0, x}; }
    template <class T> NVSDK_NGX_Result get(const char* n, T* out) const
    {
        auto i = v.find(n);
        if (i == v.end() || i->second.kind == 'p')
            return NVSDK_NGX_Result_FAIL_UnsupportedParameter;
        *out = (T)i->second.number;
        return NVSDK_NGX_Result_Success;
    }
    NVSDK_NGX_Result Get(const char* n, unsigned long long* o) const override { return get(n, o); }
    NVSDK_NGX_Result Get(const char* n, float* o) const override { return get(n, o); }
    NVSDK_NGX_Result Get(const char* n, double* o) const override { return get(n, o); }
    NVSDK_NGX_Result Get(const char* n, unsigned int* o) const override { return get(n, o); }
    NVSDK_NGX_Result Get(const char* n, int* o) const override { return get(n, o); }
    NVSDK_NGX_Result Get(const char*, ID3D11Resource**) const override { return NVSDK_NGX_Result_FAIL_UnsupportedParameter; }
    NVSDK_NGX_Result Get(const char*, ID3D12Resource**) const override { return NVSDK_NGX_Result_FAIL_UnsupportedParameter; }
    NVSDK_NGX_Result Get(const char* n, void** o) const override
    {
        auto i = v.find(n);
        *o = i == v.end() ? nullptr : i->second.pointer;
        return i == v.end() ? NVSDK_NGX_Result_FAIL_UnsupportedParameter : NVSDK_NGX_Result_Success;
    }
    void Reset() override { v.clear(); }
};

// A feature made or evaluated, with the parameters as NGX saw them.
struct Call
{
    NVSDK_NGX_Feature feature{};
    const NVSDK_NGX_Parameter* object = nullptr;
    std::map<std::string, Value> v;
    bool has(const char* n) const { return v.count(n); }
    double number(const char* n) const { return v.count(n) ? v.at(n).number : -1; }
    // the image handed on under that name, or null
    VkImage image(const char* n) const
    {
        auto i = images.find(n);
        return i == images.end() ? VK_NULL_HANDLE : i->second;
    }
    std::map<std::string, VkImage> images;
};

struct Ngx
{
    std::vector<std::unique_ptr<Params>> objects; // alive
    size_t handedOut = 0;
    std::vector<Call> made, evaluated;
    std::map<const NVSDK_NGX_Handle*, NVSDK_NGX_Feature> features;
    size_t released = 0;
    std::function<void(Params&)> duringEvaluate;
    bool noMoreObjects = false;
} ngx;

NVSDK_NGX_Result optimalSettings(NVSDK_NGX_Parameter* p)
{
    unsigned w = 0, h = 0;
    p->Get(NVSDK_NGX_Parameter_Width, &w);
    p->Get(NVSDK_NGX_Parameter_Height, &h);
    p->Set(NVSDK_NGX_Parameter_OutWidth, w / 2);
    p->Set(NVSDK_NGX_Parameter_OutHeight, h / 2);
    return NVSDK_NGX_Result_Success;
}

Call record(NVSDK_NGX_Feature feature, const NVSDK_NGX_Parameter* p)
{
    Call c;
    c.feature = feature;
    c.object = p;
    c.v = static_cast<const Params*>(p)->v;
    return c;
}

} // namespace

NVSDK_NGX_API void NVSDK_CONV NVSDK_NGX_Parameter_SetULL(NVSDK_NGX_Parameter* p, const char* n, unsigned long long v) { p->Set(n, v); }
NVSDK_NGX_API void NVSDK_CONV NVSDK_NGX_Parameter_SetF(NVSDK_NGX_Parameter* p, const char* n, float v) { p->Set(n, v); }
NVSDK_NGX_API void NVSDK_CONV NVSDK_NGX_Parameter_SetUI(NVSDK_NGX_Parameter* p, const char* n, unsigned int v) { p->Set(n, v); }
NVSDK_NGX_API void NVSDK_CONV NVSDK_NGX_Parameter_SetI(NVSDK_NGX_Parameter* p, const char* n, int v) { p->Set(n, v); }
NVSDK_NGX_API void NVSDK_CONV NVSDK_NGX_Parameter_SetVoidPointer(NVSDK_NGX_Parameter* p, const char* n, void* v) { p->Set(n, v); }
NVSDK_NGX_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_Parameter_GetULL(NVSDK_NGX_Parameter* p, const char* n, unsigned long long* v) { return p->Get(n, v); }
NVSDK_NGX_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_Parameter_GetF(NVSDK_NGX_Parameter* p, const char* n, float* v) { return p->Get(n, v); }
NVSDK_NGX_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_Parameter_GetUI(NVSDK_NGX_Parameter* p, const char* n, unsigned int* v) { return p->Get(n, v); }
NVSDK_NGX_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_Parameter_GetI(NVSDK_NGX_Parameter* p, const char* n, int* v) { return p->Get(n, v); }
NVSDK_NGX_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_Parameter_GetVoidPointer(NVSDK_NGX_Parameter* p, const char* n, void** v) { return p->Get(n, v); }

NVSDK_NGX_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_GetCapabilityParameters(NVSDK_NGX_Parameter** out)
{
    if (ngx.noMoreObjects)
        return NVSDK_NGX_Result_FAIL_OutOfDate;
    auto p = std::make_unique<Params>();
    p->Set(NVSDK_NGX_Parameter_SuperSampling_Available, 1);
    p->Set(NVSDK_NGX_Parameter_SuperSamplingDenoising_Available, 1);
    p->Set(NVSDK_NGX_Parameter_FrameGeneration_Available, 1);
    p->Set(NVSDK_NGX_DLSSG_Parameter_MultiFrameCountMax, 5u);
    p->Set(NVSDK_NGX_Parameter_DLSSOptimalSettingsCallback, (void*)optimalSettings);
    p->Set(NVSDK_NGX_Parameter_DLSSDOptimalSettingsCallback, (void*)optimalSettings);
    *out = p.get();
    ngx.objects.push_back(std::move(p));
    ngx.handedOut++;
    return NVSDK_NGX_Result_Success;
}
NVSDK_NGX_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_DestroyParameters(NVSDK_NGX_Parameter* p)
{
    auto& o = ngx.objects;
    o.erase(std::remove_if(o.begin(), o.end(), [&](auto& x) { return x.get() == p; }), o.end());
    return NVSDK_NGX_Result_Success;
}
NVSDK_NGX_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_CreateFeature1(VkDevice, VkCommandBuffer, NVSDK_NGX_Feature f,
    NVSDK_NGX_Parameter* p, NVSDK_NGX_Handle** out)
{
    ngx.made.push_back(record(f, p));
    *out = reinterpret_cast<NVSDK_NGX_Handle*>(0x5000 + ngx.made.size());
    ngx.features[*out] = f;
    return NVSDK_NGX_Result_Success;
}
NVSDK_NGX_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_CreateFeature(VkCommandBuffer c, NVSDK_NGX_Feature f,
    NVSDK_NGX_Parameter* p, NVSDK_NGX_Handle** out)
{
    return NVSDK_NGX_VULKAN_CreateFeature1(nullptr, c, f, p, out);
}
NVSDK_NGX_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_ReleaseFeature(NVSDK_NGX_Handle*)
{
    ngx.released++;
    return NVSDK_NGX_Result_Success;
}
NVSDK_NGX_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_EvaluateFeature_C(VkCommandBuffer, const NVSDK_NGX_Handle* h,
    const NVSDK_NGX_Parameter* p, PFN_NVSDK_NGX_ProgressCallback_C)
{
    Call c = record(ngx.features[h], p);
    // the images while their descriptions are alive (matrices are pointers too)
    for (auto& [name, v] : c.v)
        if (v.kind == 'p' && v.pointer && name.find("atrix") == std::string::npos && name.find("Callback") == std::string::npos &&
            name.find("Clip") == std::string::npos && name.find("ClipTo") == std::string::npos)
            c.images[name] = static_cast<NVSDK_NGX_Resource_VK*>(v.pointer)->Resource.ImageViewInfo.Image;
    ngx.evaluated.push_back(c);
    if (ngx.duringEvaluate)
        ngx.duringEvaluate(const_cast<Params&>(static_cast<const Params&>(*p)));
    return NVSDK_NGX_Result_Success;
}
NVSDK_NGX_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_Init_with_ProjectID(const char*, NVSDK_NGX_EngineType, const char*,
    const wchar_t*, VkInstance, VkPhysicalDevice, VkDevice, PFN_vkGetInstanceProcAddr, PFN_vkGetDeviceProcAddr,
    const NVSDK_NGX_FeatureCommonInfo*, NVSDK_NGX_Version)
{
    return NVSDK_NGX_Result_Success;
}
NVSDK_NGX_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_Shutdown1(VkDevice) { return NVSDK_NGX_Result_Success; }
NVSDK_NGX_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements(
    const NVSDK_NGX_FeatureDiscoveryInfo*, uint32_t*, VkExtensionProperties**)
{
    return NVSDK_NGX_Result_Fail;
}
NVSDK_NGX_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements(
    VkInstance, VkPhysicalDevice, const NVSDK_NGX_FeatureDiscoveryInfo*, uint32_t*, VkExtensionProperties**)
{
    return NVSDK_NGX_Result_Fail;
}

// ---- the application ----

namespace
{

std::mutex gLogLock;
std::string gLog;

void logged(sl::LogType, const char* text)
{
    std::lock_guard<std::mutex> l(gLogLock);
    gLog += text;
    gLog += '\n';
}

bool said(const char* text)
{
    std::lock_guard<std::mutex> l(gLogLock);
    return gLog.find(text) != std::string::npos;
}

VkDevice device(int n) { return reinterpret_cast<VkDevice>(0x100ull + n); }

bool setDevice(int n)
{
    sl::VulkanInfo v;
    v.instance = reinterpret_cast<VkInstance>(1);
    v.physicalDevice = reinterpret_cast<VkPhysicalDevice>(2);
    v.device = device(n);
    return slSetVulkanInfo(v) == sl::Result::eOk;
}

template <class F> F* feature(sl::Feature f, const char* name)
{
    void* p = nullptr;
    slGetFeatureFunction(f, name, p);
    return reinterpret_cast<F*>(p);
}

sl::FrameToken& token(uint32_t n)
{
    sl::FrameToken* t = nullptr;
    slGetNewFrameToken(t, &n);
    return *t;
}

// The library started on a device, for one test.
struct Library
{
    Library()
    {
        dev = std::make_unique<Device>();
        ngx = Ngx{};
        {
            std::lock_guard<std::mutex> l(gLogLock);
            gLog.clear();
        }
        sl::Preferences pref;
        pref.renderAPI = sl::RenderAPI::eVulkan;
        pref.projectId = "a0000000-0000-4000-8000-000000000000";
        pref.logMessageCallback = logged;
        pref.logLevel = sl::LogLevel::eVerbose;
        CHECK(slInit(pref, sl::kSDKVersion) == sl::Result::eOk);
        CHECK(setDevice(0));
    }
    ~Library() { slShutdown(); }
};

struct Presenter
{
    SlngxPresenter* p = nullptr;
    VkSemaphore ready{}, released{};
    uint64_t frame = 0;
    bool oneNumber = false; // every frame has the same number

    explicit Presenter(uint32_t bits = SLNGX_DEVICE_LOW_LATENCY2 | SLNGX_DEVICE_SWAPCHAIN_MAINTENANCE1)
    {
        VkSemaphoreTypeCreateInfo t{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        t.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkSemaphoreCreateInfo ci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        ci.pNext = &t;
        vkCreateSemaphore(nullptr, &ci, nullptr, &ready);
        vkCreateSemaphore(nullptr, &ci, nullptr, &released);
        SlngxPresenterDesc d{};
        d.version = SLNGX_PRESENTER_VERSION;
        d.surface = reinterpret_cast<VkSurfaceKHR>(5);
        d.queueIndex = 1;
        d.deviceBits = bits;
        d.width = 640, d.height = 360;
        d.format = VK_FORMAT_B8G8R8A8_UNORM;
        CHECK(slngxPresenterCreate(&d, &p) == VK_SUCCESS);
    }
    ~Presenter() { end(); }
    void end()
    {
        slngxPresenterDestroy(p);
        p = nullptr;
    }
    VkResult present(uint32_t generated, bool isReady = true, uint64_t timeout = 2000000000ull)
    {
        const uint64_t n = ++frame;
        SlngxPresentImage image{reinterpret_cast<VkImage>(9), VK_IMAGE_LAYOUT_GENERAL, 640, 360};
        std::vector<SlngxPresentImage> images(generated, image);
        SlngxPresentFrames f{};
        f.version = SLNGX_MULTI_VERSION;
        f.frame = oneNumber ? 1 : (uint32_t)n;
        f.generatedCount = generated;
        f.generated = images.data();
        f.real = image;
        f.ready = ready, f.readyValue = n;
        f.released = released, f.releasedValue = n;
        if (isReady)
            dev->change([&](Device& d) { d.timeline[ready] = n; });
        return slngxPresentMulti(p, &f, timeout);
    }
    bool releasedUpTo(uint64_t n, Clock::duration most = 3s)
    {
        return dev->waitFor([&](Device& d) { return d.timeline[released] >= n; }, most);
    }
    SlngxPresenterWindow window()
    {
        SlngxPresenterWindow w{};
        w.version = SLNGX_WINDOW_VERSION;
        CHECK(slngxPresenterGetWindow(p, &w) == VK_SUCCESS);
        return w;
    }
    SlngxPresenterStats stats()
    {
        SlngxPresenterStats s{};
        s.version = SLNGX_PRESENTER_VERSION;
        CHECK(slngxPresenterGetStats(p, &s) == VK_SUCCESS);
        return s;
    }
    bool waitStats(const std::function<bool(const SlngxPresenterStats&)>& f, Clock::duration most = 3s)
    {
        for (const auto until = Clock::now() + most; Clock::now() < until; sleepFor(1ms))
            if (f(stats()))
                return true;
        return false;
    }
};

// Whether a call returns within `most`; one that does not is waited for once
// `after` has made that possible.
bool returnsWithin(Clock::duration most, const std::function<void()>& call, const std::function<void()>& after)
{
    auto f = std::async(std::launch::async, call);
    const bool soon = f.wait_for(most) == std::future_status::ready;
    if (!soon)
        after();
    f.wait();
    return soon;
}

sl::Resource image(uint64_t n, uint32_t w, uint32_t h, VkFormat format)
{
    sl::Resource r{sl::ResourceType::eTex2d, reinterpret_cast<void*>(n), nullptr, reinterpret_cast<void*>(n + 0x100000),
        (uint32_t)VK_IMAGE_LAYOUT_GENERAL};
    r.width = w, r.height = h;
    r.nativeFormat = format;
    return r;
}

// A viewport's inputs for one frame, tagged; `more`: others, by their tag.
struct Inputs
{
    std::map<sl::BufferType, sl::Resource> images;
    Inputs()
    {
        images.emplace(sl::kBufferTypeScalingInputColor, image(1, 640, 360, VK_FORMAT_R16G16B16A16_SFLOAT));
        images.emplace(sl::kBufferTypeScalingOutputColor, image(2, 1280, 720, VK_FORMAT_R16G16B16A16_SFLOAT));
        images.emplace(sl::kBufferTypeDepth, image(3, 640, 360, VK_FORMAT_D32_SFLOAT));
        images.emplace(sl::kBufferTypeMotionVectors, image(4, 640, 360, VK_FORMAT_R16G16_SFLOAT));
        images.emplace(sl::kBufferTypeAlbedo, image(5, 640, 360, VK_FORMAT_R8G8B8A8_UNORM));
        images.emplace(sl::kBufferTypeSpecularAlbedo, image(6, 640, 360, VK_FORMAT_R8G8B8A8_UNORM));
        images.emplace(sl::kBufferTypeNormalRoughness, image(7, 640, 360, VK_FORMAT_R16G16B16A16_SFLOAT));
        images.emplace(sl::kBufferTypeHUDLessColor, image(8, 1280, 720, VK_FORMAT_B8G8R8A8_UNORM));
    }
};

sl::Result constants(sl::FrameToken& t, uint32_t viewport, bool depthInverted = false)
{
    sl::Constants c;
    c.mvecScale = {1, 1};
    c.depthInverted = depthInverted ? sl::Boolean::eTrue : sl::Boolean::eFalse;
    c.motionVectorsJittered = c.reset = sl::Boolean::eFalse;
    return slSetConstants(c, t, sl::ViewportHandle(viewport));
}

// Corners of their own, for some of the images tagged: x, and y one more.
std::map<sl::BufferType, uint32_t> gCorners;

sl::Result tag(sl::FrameToken& t, uint32_t viewport, std::map<sl::BufferType, sl::Resource>& images)
{
    std::vector<sl::ResourceTag> tags;
    for (auto& [type, r] : images)
    {
        sl::Extent e{};
        e.left = 3, e.top = 2, e.width = r.width - 3, e.height = r.height - 2;
        if (auto own = gCorners.find(type); own != gCorners.end())
            e = {own->second + 1, own->second, r.width - 100, r.height - 100};
        // (the four of every upscaler whole, so that the sizes are plain)
        if (type <= sl::kBufferTypeScalingOutputColor)
            e = {};
        tags.emplace_back(&r, type, sl::ResourceLifecycle::eValidUntilPresent, &e);
    }
    return slSetTagForFrame(t, sl::ViewportHandle(viewport), tags.data(), (uint32_t)tags.size(), nullptr);
}

sl::Result evaluate(sl::Feature f, sl::FrameToken& t, uint32_t viewport)
{
    sl::ViewportHandle vp(viewport);
    sl::Resource out = image(99, 1280, 720, VK_FORMAT_B8G8R8A8_UNORM);
    sl::ResourceTag outTag(&out, sl::kBufferTypeScalingOutputColor, sl::ResourceLifecycle::eValidUntilPresent);
    const sl::BaseStructure* in[] = {&vp, &outTag};
    return slEvaluateFeature(f, t, in, f == sl::kFeatureDLSS_G ? 2 : 1, reinterpret_cast<sl::CommandBuffer*>(6));
}

void options(uint32_t viewport)
{
    sl::DLSSOptions o;
    o.mode = sl::DLSSMode::eMaxPerformance;
    o.outputWidth = 1280, o.outputHeight = 720;
    CHECK(feature<PFun_slDLSSSetOptions>(sl::kFeatureDLSS, "slDLSSSetOptions")(sl::ViewportHandle(viewport), o) == sl::Result::eOk);
    sl::DLSSDOptions d;
    d.mode = sl::DLSSMode::eMaxPerformance;
    d.outputWidth = 1280, d.outputHeight = 720;
    d.normalRoughnessMode = sl::DLSSDNormalRoughnessMode::ePacked;
    CHECK(feature<PFun_slDLSSDSetOptions>(sl::kFeatureDLSS_RR, "slDLSSDSetOptions")(sl::ViewportHandle(viewport), d) == sl::Result::eOk);
}

// One frame of a viewport, from its token to the evaluate.
sl::Result oneFrame(sl::Feature f, uint32_t number, uint32_t viewport, Inputs& in)
{
    sl::FrameToken& t = token(number);
    if (auto r = constants(t, viewport); r != sl::Result::eOk)
        return r;
    if (auto r = tag(t, viewport, in.images); r != sl::Result::eOk)
        return r;
    return evaluate(f, t, viewport);
}

// ---- the tests ----

// An application's frame numbers may go back: the frame just handed over is
// the one kept, whatever its number.
void frameNumbersGoBack()
{
    Library lib;
    options(0);
    Inputs in;
    for (uint32_t n = 100; n < 110; n++)
        CHECK(oneFrame(sl::kFeatureDLSS, n, 0, in) == sl::Result::eOk);
    CHECK(oneFrame(sl::kFeatureDLSS, 5, 0, in) == sl::Result::eOk);
    CHECK(oneFrame(sl::kFeatureDLSS, 6, 0, in) == sl::Result::eOk);
    CHECK(ngx.evaluated.size() == 12);

    // a feature made outside a frame goes by the newest constants, whatever
    // the number of their frame
    CHECK(constants(token(7), 0, true) == sl::Result::eOk);
    CHECK(slAllocateResources(reinterpret_cast<sl::CommandBuffer*>(6), sl::kFeatureDLSS, sl::ViewportHandle(0)) ==
        sl::Result::eOk);
    CHECK((int)ngx.made.back().number(NVSDK_NGX_Parameter_DLSS_Feature_Create_Flags) &
        NVSDK_NGX_DLSS_Feature_Flags_DepthInverted);
}

// A frame dropped because the window gives no image is dropped without a wait
// for the presenter's queue, so a pause and the frames after it go on.
void droppedFrameDoesNotWaitForTheQueue(uint32_t generated)
{
    Library lib;
    Presenter p;
    CHECK(p.present(1) == VK_SUCCESS);
    CHECK(p.releasedUpTo(1));
    // the first image is given (with a generated frame), no other
    dev->change([&](Device& d) {
        d.queueStuck = true;
        d.queueWaits = 0;
        (generated ? d.imagesAfterFirst : d.noImages) = generated ? false : true;
    });
    CHECK(p.present(generated) == VK_SUCCESS);
    // dropped after 1 s; the next is taken up then
    CHECK(p.present(0, true, 1800000000ull) == VK_SUCCESS);
    CHECK(p.waitStats([](auto& s) { return s.framesSkipped >= 1; }, 2s));
    CHECK(dev->read([](Device& d) { return d.queueWaits; }) == 0);
    // released by the GPU, in order, once the queue moves again
    CHECK(dev->read([&](Device& d) { return d.timeline[p.released]; }) == 1);
    dev->change([](Device& d) {
        d.queueStuck = d.noImages = false;
        d.imagesAfterFirst = true;
    });
    CHECK(p.releasedUpTo(3));
    const uint64_t before = p.stats().realPresented;
    for (int i = 0; i < 5; i++)
        CHECK(p.present(1) == VK_SUCCESS);
    CHECK(p.waitStats([&](auto& s) { return s.realPresented >= before + 5; }));
    CHECK(p.stats().lastError == VK_SUCCESS);
}
void droppedWithNothingSubmitted() { droppedFrameDoesNotWaitForTheQueue(0); }
void droppedAfterItsGeneratedFrame() { droppedFrameDoesNotWaitForTheQueue(1); }

// The slot of a frame dropped after some of its copies is not used again
// before the GPU is done with them.
void droppedFrameKeepsItsSlot()
{
    Library lib;
    Presenter p;
    for (int i = 0; i < 3; i++)
        CHECK(p.present(1) == VK_SUCCESS);
    CHECK(p.releasedUpTo(3));
    CHECK(p.waitStats([](auto& s) { return s.realPresented == 3; }));
    dev->change([](Device& d) { d.queueStuck = true, d.imagesAfterFirst = false; });
    CHECK(p.present(1) == VK_SUCCESS); // slot 0, dropped after its first copy
    CHECK(p.waitStats([](auto& s) { return s.framesSkipped == 1; }));
    dev->change([](Device& d) { d.noImages = false, d.imagesAfterFirst = true; });
    CHECK(p.present(1) == VK_SUCCESS);
    CHECK(p.present(1) == VK_SUCCESS); // the slots after it, pending
    CHECK(p.waitStats([](auto& s) { return s.realPresented == 5; }));
    const uint32_t copies = dev->read([](Device& d) { return d.acquires; });
    CHECK(p.present(1) == VK_SUCCESS); // slot 0 again: waits, the queue stuck
    sleepFor(200ms);
    CHECK(dev->read([](Device& d) { return d.acquires; }) == copies);
    dev->change([](Device& d) { d.queueStuck = false; });
    CHECK(p.waitStats([](auto& s) { return s.realPresented == 6; }));
}

// A swapchain replaced while its presents are outstanding is destroyed once
// they are over.
void oldSwapchainIsDestroyed(bool atTheEnd)
{
    Library lib;
    Presenter p;
    dev->change([](Device& d) { d.holdPresentFences = true; });
    CHECK(p.present(1) == VK_SUCCESS);
    CHECK(p.waitStats([](auto& s) { return s.realPresented == 1; }));
    slngxPresenterResize(p.p, 800, 600);
    CHECK(p.present(1) == VK_SUCCESS);
    CHECK(p.waitStats([](auto& s) { return s.swapchainsMade == 2 && s.realPresented == 2; }));
    CHECK(dev->read([](Device& d) { return d.swapchains.size(); }) == 2); // kept: in use
    if (!atTheEnd)
    {
        dev->change([](Device& d) { d.holdPresentFences = false; });
        CHECK(p.present(1) == VK_SUCCESS);
        CHECK(p.waitStats([](auto& s) { return s.realPresented == 3; }));
        CHECK(dev->read([](Device& d) { return d.swapchains.size(); }) == 1);
    }
    p.end();
    CHECK(dev->read([](Device& d) { return d.swapchains.size(); }) == 0);
}
// A swapchain with a present outstanding is kept over the frames after it,
// and nothing of it once it is over.
void oldSwapchainInUseIsKept()
{
    Library lib;
    Presenter p;
    CHECK(p.present(0) == VK_SUCCESS);
    CHECK(p.waitStats([](auto& s) { return s.realPresented == 1; }));
    const size_t semaphores = dev->read([](Device& d) { return d.semaphores.size(); });
    dev->change([](Device& d) { d.holdPresentFences = true; });
    CHECK(p.present(0) == VK_SUCCESS);
    CHECK(p.waitStats([](auto& s) { return s.realPresented == 2; }));
    dev->change([](Device& d) { d.holdPresentFences = true; });
    slngxPresenterResize(p.p, 800, 600);
    for (uint64_t n = 3; n <= 4; n++) // the second looks at what was left
    {
        CHECK(p.present(0) == VK_SUCCESS);
        CHECK(p.waitStats([&](auto& s) { return s.realPresented == n; }));
        CHECK(dev->read([](Device& d) { return d.swapchainsDestroyed; }) == 0);
    }
    CHECK(p.stats().swapchainsMade == 2);
    dev->change([](Device& d) { d.holdPresentFences = false; });
    CHECK(p.present(0) == VK_SUCCESS);
    CHECK(p.waitStats([](auto& s) { return s.realPresented == 5; }));
    CHECK(dev->read([](Device& d) { return d.swapchainsDestroyed; }) == 1);
    CHECK(dev->read([](Device& d) { return d.semaphores.size(); }) == semaphores);
}
// A swapchain whose own presents are over goes, whatever an older one waits for.
void oldSwapchainWaitsForItsOwn()
{
    Library lib;
    Presenter p;
    dev->change([](Device& d) { d.holdPresentFences = true; });
    CHECK(p.present(1) == VK_SUCCESS); // its two presents stay outstanding
    CHECK(p.waitStats([](auto& s) { return s.realPresented == 1; }));
    slngxPresenterResize(p.p, 640, 480);
    CHECK(p.present(0) == VK_SUCCESS);
    CHECK(p.waitStats([](auto& s) { return s.realPresented == 2; }));
    CHECK(p.stats().swapchainsMade == 2);
    slngxPresenterResize(p.p, 800, 600);
    CHECK(p.present(0) == VK_SUCCESS);
    CHECK(p.waitStats([](auto& s) { return s.realPresented == 3; }));
    CHECK(p.stats().swapchainsMade == 3);
    dev->change([](Device& d) {
        CHECK(d.swapchainsDestroyed == 0 && d.heldFences.size() == 4);
        for (size_t i = 2; i < d.heldFences.size(); i++)
            d.fences[d.heldFences[i]] = true;
        d.heldFences.resize(2);
    });
    CHECK(p.present(0) == VK_SUCCESS);
    // (its place is the first frame's, whose present is outstanding: dropped)
    CHECK(p.waitStats([](auto& s) { return s.framesSkipped == 1; }));
    CHECK(dev->read([](Device& d) { return d.swapchainsDestroyed; }) == 1);
    dev->change([](Device& d) { d.holdPresentFences = false; });
}

void oldSwapchainDestroyedLater() { oldSwapchainIsDestroyed(false); }
void oldSwapchainDestroyedAtTheEnd() { oldSwapchainIsDestroyed(true); }

#if SLNGX_WINDOWS_PRESENTS
// The old swapchain is ended before the next is made, which gets none handed
// over, but for one still in use.
void oldSwapchainIsEndedFirst()
{
    Library lib;
    Presenter p;
    size_t alive = 9;
    const auto resize = [&](uint32_t width) {
        dev->change([&](Device& d) { d.duringCreateSwapchain = [&] { alive = dev->read([](Device& d) { return d.swapchains.size(); }); }; });
        slngxPresenterResize(p.p, width, 600);
        const uint64_t n = p.stats().realPresented + 1;
        CHECK(p.present(1) == VK_SUCCESS);
        CHECK(p.waitStats([&](auto& s) { return s.realPresented == n; }));
        CHECK(p.stats().lastError == VK_SUCCESS);
    };
    CHECK(p.present(1) == VK_SUCCESS);
    CHECK(p.waitStats([](auto& s) { return s.realPresented == 1; }));
    resize(800);
    CHECK(alive == 0);
    CHECK(dev->read([](Device& d) { return d.swapchainsHandedOver; }) == 0);
    dev->change([](Device& d) { d.holdPresentFences = true; });
    CHECK(p.present(1) == VK_SUCCESS);
    CHECK(p.waitStats([](auto& s) { return s.realPresented == 3; }));
    resize(900);
    CHECK(alive == 1);
    CHECK(dev->read([](Device& d) { return d.swapchainsHandedOver; }) == 1);
    dev->change([](Device& d) { d.holdPresentFences = false; });
    resize(1000);
    CHECK(alive == 0);
    CHECK(dev->read([](Device& d) { return d.swapchainsHandedOver; }) == 1);
}

// The window's size is asked for again once the old swapchain is ended, which
// takes a while; and where it has none then, the one still in use is handed
// over to the next that is made.
void sizeChangesWhileTheOldSwapchainEnds()
{
    Library lib;
    Presenter p;
    const auto extent = [](uint32_t w, uint32_t h) { dev->change([=](Device& d) { d.extent = {w, h}; }); };
    const auto shown = [&](uint64_t n) { return p.waitStats([=](auto& s) { return s.realPresented == n; }); };
    extent(800, 600);
    slngxPresenterResize(p.p, 800, 600);
    CHECK(p.present(1) == VK_SUCCESS);
    CHECK(shown(1));
    dev->change([&](Device& d) { d.afterSize = [&] { extent(900, 600); }; });
    slngxPresenterResize(p.p, 810, 600);
    CHECK(p.present(1) == VK_SUCCESS);
    CHECK(shown(2));
    CHECK(p.stats().width == 900);
    // minimised meanwhile, the old one still in use
    dev->change([](Device& d) { d.holdPresentFences = true; });
    CHECK(p.present(1) == VK_SUCCESS);
    CHECK(shown(3));
    dev->change([&](Device& d) { d.afterSize = [&] { extent(0, 0); }; });
    slngxPresenterResize(p.p, 820, 600);
    CHECK(p.present(1) == VK_SUCCESS);
    CHECK(p.waitStats([](auto& s) { return s.framesSkipped == 1; }));
    CHECK(p.stats().lastError == VK_SUCCESS);
    extent(700, 600);
    CHECK(p.present(1) == VK_SUCCESS);
    CHECK(shown(4));
    CHECK(p.stats().width == 700);
    CHECK(dev->read([](Device& d) { return d.swapchainsHandedOver; }) == 1);
    // once only
    slngxPresenterResize(p.p, 830, 600);
    CHECK(p.present(1) == VK_SUCCESS);
    CHECK(shown(5));
    CHECK(p.stats().lastError == VK_SUCCESS);
    dev->change([](Device& d) { d.holdPresentFences = false; });
}

// A copy waits for the one before, so that the frames wait in the queue and
// not on the GPU; no longer than for an image of the window's, and no frame is lost.
void copiesWaitForTheOneBefore()
{
    Library lib;
    Presenter p;
    const auto copies = [] { return dev->read([](Device& d) { return d.acquires; }); };
    CHECK(p.present(1) == VK_SUCCESS);
    CHECK(p.waitStats([](auto& s) { return s.realPresented == 1; }));
    dev->change([](Device& d) { d.queueStuck = true; });
    CHECK(p.present(1) == VK_SUCCESS);
    sleepFor(100ms);
    CHECK(copies() == 3);
    CHECK(p.window().waitingFor == SLNGX_WINDOW_WAIT_IMAGE);
    dev->change([](Device& d) { d.queueStuck = false; });
    CHECK(p.waitStats([](auto& s) { return s.realPresented == 2; }));
    CHECK(!p.window().blocked);
    // a copy that does not end: the frame goes on, after one such wait for
    // all of its copies
    dev->change([](Device& d) { d.queueStuck = true; });
    CHECK(p.present(5) == VK_SUCCESS);
    CHECK(p.waitStats([](auto& s) { return s.realPresented == 3; }, 1800ms));
    CHECK(p.window().blocked);
    CHECK(p.window().imageTimeouts == 0);
    dev->change([](Device& d) { d.queueStuck = false; });
    CHECK(p.releasedUpTo(3));
    CHECK(p.stats().framesSkipped == 0);
}
#endif

// While a present blocks, a marker waits for it (Vulkan allows one user of a
// swapchain at a time), and holds up nothing but itself.
void markerHoldsUpNoOtherCall()
{
    Library lib;
    auto p = std::make_unique<Presenter>();
    auto mark = feature<PFun_slPCLSetMarker>(sl::kFeaturePCL, "slPCLSetMarker");
    dev->change([](Device& d) { d.presentBlocks = true; });
    CHECK(p->present(0) == VK_SUCCESS);
    CHECK(dev->waitFor([](Device& d) { return d.inPresent; }));
    sl::FrameToken& t = token(2);
    std::atomic<bool> marked{false};
    std::thread marker([&] {
        mark(sl::PCLMarker::eSimulationStart, t);
        marked = true;
    });
    sleepFor(50ms); // (it waits now)
    CHECK(!marked);
    auto unblock = [] { dev->change([](Device& d) { d.presentBlocks = false; }); };
    CHECK(returnsWithin(100ms, [&] { CHECK(p->window().waitingFor == SLNGX_WINDOW_WAIT_PRESENT); }, unblock));
    dev->change([](Device& d) { d.presentBlocks = d.inPresent; });
    // a new device leaves the presenter without a wait either; the marker,
    // once through, makes no call on the old one
    CHECK(returnsWithin(100ms, [&] { CHECK(setDevice(1)); }, unblock));
    CHECK(!marked);
    unblock();
    marker.join();
    CHECK(dev->read([](Device& d) { return d.markers; }) == 0);
    p.reset(); // (its handle: freed, its thread joined)
}

// The end waits for a marker under way, and none comes after it.
void endWaitsForTheMarker()
{
    Library lib;
    auto p = std::make_unique<Presenter>();
    auto mark = feature<PFun_slPCLSetMarker>(sl::kFeaturePCL, "slPCLSetMarker");
    auto sleep = feature<PFun_slReflexSleep>(sl::kFeatureReflex, "slReflexSleep");
    auto set = feature<PFun_slReflexSetOptions>(sl::kFeatureReflex, "slReflexSetOptions");
    sl::ReflexOptions o;
    o.mode = sl::ReflexMode::eLowLatency;
    CHECK(set(o) == sl::Result::eOk);
    sl::FrameToken& t = token(1);
    std::atomic<bool> stop{false};
    std::vector<std::thread> callers;
    for (int i = 0; i < 4; i++)
        callers.emplace_back([&, i] {
            while (!stop)
            {
                if (i & 1)
                    sleep(t);
                else
                    mark(sl::PCLMarker::eSimulationStart, t);
            }
        });
    for (int i = 0; i < 20; i++)
    {
        for (int k = 0; k < 3; k++)
            CHECK(p->present(1) == VK_SUCCESS);
        p.reset();
        p = std::make_unique<Presenter>();
    }
    stop = true;
    for (auto& c : callers)
        c.join();
    CHECK(dev->read([](Device& d) { return d.markers; }) > 0);
}

// A presenter that cannot be made (a minimised window) is an error, not a
// crash, and the next one is made.
void creationRefused()
{
    Library lib;
    dev->change([](Device& d) { d.extent = {0, 0}; });
    SlngxPresenterDesc d{};
    d.version = SLNGX_PRESENTER_VERSION;
    d.surface = reinterpret_cast<VkSurfaceKHR>(5);
    d.queueIndex = 1;
    d.deviceBits = SLNGX_DEVICE_LOW_LATENCY2 | SLNGX_DEVICE_SWAPCHAIN_MAINTENANCE1;
    d.width = 640, d.height = 360;
    d.format = VK_FORMAT_B8G8R8A8_UNORM;
    SlngxPresenter* none = nullptr;
    CHECK(slngxPresenterCreate(&d, &none) == VK_NOT_READY);
    CHECK(!none);
    dev->change([](Device& d) { d.extent = {640, 360}; });
    Presenter p;
    CHECK(p.present(1) == VK_SUCCESS);
    CHECK(p.waitStats([](auto& s) { return s.realPresented == 1; }));
}

// The driver is told once that a queue presents out of band, whatever number
// of presenters are made on it, and again on another device.
void toldOutOfBandOnce()
{
    Library lib;
    for (int i = 0; i < 3; i++)
        Presenter p;
    CHECK(dev->read([](Device& d) { return d.toldOutOfBand; }) == 1);
    CHECK(setDevice(1));
    for (int i = 0; i < 2; i++)
        Presenter p;
    CHECK(dev->read([](Device& d) { return d.toldOutOfBand; }) == 2);
}

// Neither the end of a presenter nor of one left on a replaced device frees
// it under a call that is still on it.
void endWaitsForASleep(bool replaced)
{
    Library lib;
    Presenter p;
    auto sleep = feature<PFun_slReflexSleep>(sl::kFeatureReflex, "slReflexSleep");
    auto set = feature<PFun_slReflexSetOptions>(sl::kFeatureReflex, "slReflexSetOptions");
    sl::ReflexOptions o;
    o.mode = sl::ReflexMode::eLowLatency;
    CHECK(set(o) == sl::Result::eOk);
    CHECK(p.present(0) == VK_SUCCESS);
    CHECK(p.waitStats([](auto& s) { return s.realPresented == 1; }));
    dev->change([](Device& d) { d.holdWaiter = true; });
    sl::FrameToken& t = token(2);
    std::thread sleeper([&] {
        gHeldWaiter = true;
        sleep(t);
    });
    CHECK(dev->waitFor([](Device& d) { return d.waiterHeld; }));
    if (replaced)
        CHECK(setDevice(1));
    CHECK(!returnsWithin(300ms, [&] { p.end(); }, [] { dev->change([](Device& d) { d.holdWaiter = false; }); }));
    dev->change([](Device& d) { d.holdWaiter = false; });
    sleeper.join();
}
void endWaitsForASleepUnderWay() { endWaitsForASleep(false); }
void replacedEndWaitsForASleep() { endWaitsForASleep(true); }

#ifdef SLNGX_PRESENT_HOOK_VERSION

struct Hook
{
    std::atomic<bool> hold{false}, inside{false};
    std::atomic<int> begun{0}, ended{0};
    VkResult last = VK_NOT_READY;
    SlngxPresentHook hook()
    {
        SlngxPresentHook h{};
        h.version = SLNGX_PRESENT_HOOK_VERSION;
        h.user = this;
        h.begin = [](void* u) {
            auto s = static_cast<Hook*>(u);
            dev->change([](Device& d) { d.events.push_back("begin"); });
            s->begun++;
            s->inside = true;
            while (s->hold)
                sleepFor(1ms);
        };
        h.end = [](void* u, VkResult r) {
            auto s = static_cast<Hook*>(u);
            dev->change([](Device& d) { d.events.push_back("end"); });
            s->last = r;
            s->ended++;
            s->inside = false;
        };
        return h;
    }
};

// The hook goes around every present, and what it waits for holds up neither
// a marker nor the window's state.
void hookGoesAroundEachPresent()
{
    Library lib;
    Hook h;
    Presenter p;
    const SlngxPresentHook hook = h.hook();
    CHECK(slngxPresenterSetPresentHook(p.p, &hook) == VK_SUCCESS);
    for (int i = 0; i < 4; i++)
        CHECK(p.present(2) == VK_SUCCESS);
    CHECK(p.waitStats([](auto& s) { return s.realPresented == 4; }));
    CHECK(h.begun == 12 && h.ended == 12 && h.last == VK_SUCCESS);
    CHECK(dev->read([](Device& d) {
        for (size_t i = 0; i < d.events.size(); i++)
            if (d.events[i] != (i % 3 == 0 ? "begin" : i % 3 == 1 ? "present" : "end"))
                return false;
        return d.events.size() == 36;
    }));

    auto mark = feature<PFun_slPCLSetMarker>(sl::kFeaturePCL, "slPCLSetMarker");
    sl::FrameToken& t = token(5);
    h.hold = true;
    CHECK(p.present(0) == VK_SUCCESS);
    while (!h.inside)
        sleepFor(1ms);
    auto letGo = [&] { h.hold = false; };
    CHECK(returnsWithin(100ms, [&] { mark(sl::PCLMarker::eSimulationStart, t); }, letGo));
    CHECK(returnsWithin(100ms, [&] { p.window(); }, letGo));
    CHECK(h.hold);
    // taking the hook away waits for the present under way
    std::atomic<bool> away{false};
    std::thread taker([&] {
        CHECK(slngxPresenterSetPresentHook(p.p, nullptr) == VK_SUCCESS);
        away = true;
    });
    sleepFor(50ms);
    CHECK(!away);
    letGo();
    taker.join();
    CHECK(h.begun == 13 && h.ended == 13);
    CHECK(p.present(0) == VK_SUCCESS);
    CHECK(p.waitStats([](auto& s) { return s.realPresented == 6; }));
    CHECK(h.begun == 13);
    // a present that fails has its `end` too, and is told what it was
    CHECK(slngxPresenterSetPresentHook(p.p, &hook) == VK_SUCCESS);
    dev->change([](Device& d) { d.presentAnswers = VK_ERROR_OUT_OF_DATE_KHR; });
    CHECK(p.present(0) == VK_SUCCESS);
    CHECK(p.releasedUpTo(p.frame));
    for (int i = 0; i < 1000 && h.ended < 14; i++)
        sleepFor(1ms);
    dev->change([](Device& d) { d.presentAnswers = VK_SUCCESS; });
    CHECK(slngxPresenterPause(p.p) == VK_SUCCESS); // (`last` is the presenter's thread's)
    CHECK(h.ended == 14 && h.begun == 14 && h.last == VK_ERROR_OUT_OF_DATE_KHR);
    slngxPresenterResume(p.p);
    SlngxPresentHook half = hook;
    half.end = nullptr;
    CHECK(slngxPresenterSetPresentHook(p.p, &half) == VK_ERROR_INITIALIZATION_FAILED);
}

VkPresentModeKHR modeInUse(Presenter& p)
{
    VkPresentModeKHR m{};
    CHECK(slngxPresenterGetPresentMode(p.p, &m) == VK_SUCCESS);
    return m;
}

// The mode is the application's until it generates frames.
void presentModes()
{
    Library lib;
    Presenter p;
    int asked = 0;
    SlngxPresentGate gate{SLNGX_GATE_VERSION, &asked, [](void*, uint64_t) -> uint32_t { return 1; },
        [](void* n) { ++*static_cast<int*>(n); }};
    CHECK(slngxPresenterSetGate(p.p, &gate) == VK_SUCCESS);
    auto frame = [&](uint32_t generated) {
        const uint64_t before = p.stats().realPresented;
        CHECK(p.present(generated) == VK_SUCCESS);
        CHECK(p.waitStats([&](auto& s) { return s.realPresented == before + 1; }));
    };
    auto shownIn = [] { return dev->read([](Device& d) { return d.swapchains[d.presentedTo]; }); };
    frame(0);
    CHECK(shownIn() == VK_PRESENT_MODE_FIFO_KHR && modeInUse(p) == VK_PRESENT_MODE_FIFO_KHR && asked == 1);
    VkPresentModeKHR used{};
    CHECK(slngxPresenterSetPresentMode(p.p, VK_PRESENT_MODE_MAILBOX_KHR, &used) == VK_SUCCESS);
    CHECK(used == VK_PRESENT_MODE_MAILBOX_KHR);
    frame(0);
    frame(0);
    CHECK(shownIn() == VK_PRESENT_MODE_MAILBOX_KHR && modeInUse(p) == VK_PRESENT_MODE_MAILBOX_KHR);
    CHECK(asked == 1); // the gate has nothing to say there
    CHECK(p.stats().swapchainsMade == 2);
    frame(1); // generated frames: FIFO, and it stays
    CHECK(shownIn() == VK_PRESENT_MODE_FIFO_KHR && asked == 3);
    frame(0);
    CHECK(modeInUse(p) == VK_PRESENT_MODE_FIFO_KHR && p.stats().swapchainsMade == 3);
    // asked for what it has: no swapchain made
    CHECK(slngxPresenterSetPresentMode(p.p, VK_PRESENT_MODE_FIFO_KHR, nullptr) == VK_SUCCESS);
    frame(0);
    CHECK(p.stats().swapchainsMade == 3);
    // (what the surface offers is asked as a swapchain is made)
    dev->change([](Device& d) { d.modes = {VK_PRESENT_MODE_FIFO_KHR}; });
    slngxPresenterResize(p.p, 800, 600);
    frame(0);
    CHECK(slngxPresenterSetPresentMode(p.p, VK_PRESENT_MODE_IMMEDIATE_KHR, &used) == VK_SUCCESS);
    CHECK(used == VK_PRESENT_MODE_FIFO_KHR);
    frame(0);
    CHECK(shownIn() == VK_PRESENT_MODE_FIFO_KHR);
    CHECK(slngxPresenterSetPresentMode(p.p, VK_PRESENT_MODE_SHARED_DEMAND_REFRESH_KHR, &used) ==
        VK_ERROR_INITIALIZATION_FAILED);
}

// The order of an application that turns frame generation off: a frame with a
// generated one is still under way as the mode is asked for. That one is shown
// in FIFO, the next in what was asked for, and one swapchain is made for it.
void modeAskedForBehindAGeneratedFrame()
{
    Library lib;
    Presenter p;
    CHECK(p.present(1) == VK_SUCCESS);
    CHECK(p.waitStats([](auto& s) { return s.realPresented == 1; }));
    CHECK(p.present(1, false) == VK_SUCCESS); // taken up, its GPU work not over
    CHECK(p.present(1, false) == VK_SUCCESS); // waits behind it
    VkPresentModeKHR used{};
    CHECK(slngxPresenterSetPresentMode(p.p, VK_PRESENT_MODE_MAILBOX_KHR, &used) == VK_SUCCESS);
    CHECK(used == VK_PRESENT_MODE_MAILBOX_KHR);
    dev->change([&](Device& d) { d.timeline[p.ready] = 3; });
    CHECK(p.waitStats([](auto& s) { return s.realPresented == 3; }));
    CHECK(modeInUse(p) == VK_PRESENT_MODE_FIFO_KHR && p.stats().swapchainsMade == 1);
    CHECK(p.present(0) == VK_SUCCESS);
    CHECK(p.waitStats([](auto& s) { return s.realPresented == 4; }));
    CHECK(modeInUse(p) == VK_PRESENT_MODE_MAILBOX_KHR && p.stats().swapchainsMade == 2);
}

// A mode asked for while the presenter makes a swapchain: a generated frame is
// shown in FIFO all the same, and the frame after it goes by what was asked.
void modeAskedForMeanwhile()
{
    Library lib;
    Presenter p;
    auto frame = [&](uint32_t generated) {
        const uint64_t before = p.stats().realPresented;
        CHECK(p.present(generated) == VK_SUCCESS);
        CHECK(p.waitStats([&](auto& s) { return s.realPresented == before + 1; }));
        return dev->read([](Device& d) { return d.swapchains[d.presentedTo]; });
    };
    auto ask = [&](VkPresentModeKHR m) { CHECK(slngxPresenterSetPresentMode(p.p, m, nullptr) == VK_SUCCESS); };
    ask(VK_PRESENT_MODE_MAILBOX_KHR);
    CHECK(frame(0) == VK_PRESENT_MODE_MAILBOX_KHR);
    dev->change([&](Device& d) { d.duringQueueWait = [&] { ask(VK_PRESENT_MODE_MAILBOX_KHR); }; });
    CHECK(frame(1) == VK_PRESENT_MODE_FIFO_KHR);
    CHECK(frame(0) == VK_PRESENT_MODE_MAILBOX_KHR);

    ask(VK_PRESENT_MODE_IMMEDIATE_KHR);
    dev->change([&](Device& d) { d.duringCreateSwapchain = [&] { ask(VK_PRESENT_MODE_MAILBOX_KHR); }; });
    CHECK(frame(0) == VK_PRESENT_MODE_IMMEDIATE_KHR);
    CHECK(frame(0) == VK_PRESENT_MODE_MAILBOX_KHR);

    // the surface no longer has the mode as the swapchain is made: FIFO, and
    // no swapchain at every frame
    ask(VK_PRESENT_MODE_IMMEDIATE_KHR);
    dev->change([](Device& d) { d.modes = {VK_PRESENT_MODE_FIFO_KHR}; });
    CHECK(frame(0) == VK_PRESENT_MODE_FIFO_KHR);
    const auto made = p.stats().swapchainsMade;
    frame(0), frame(0);
    CHECK(p.stats().swapchainsMade == made);
}

#endif

#ifdef SLNGX_NUMBER_VERSION

VkImage native(uint64_t n) { return reinterpret_cast<VkImage>(n); }

// The names under which no pointer may be left once an evaluate is over.
bool noImageLeft()
{
    for (auto& o : ngx.objects)
        for (auto& [name, v] : o->v)
            if (v.kind == 'p' && v.pointer && name.find("Callback") == std::string::npos)
            {
                std::printf("  left: %s\n", name.c_str());
                return false;
            }
    return true;
}

// An input only some applications have reaches NGX under its name, and is
// gone from its parameters afterwards.
void furtherInputs()
{
    Library lib;
    options(0);
    Inputs in;
    const std::vector<std::pair<sl::BufferType, const char*>> rr = {
        {sl::kBufferTypeBiasCurrentColorHint, NVSDK_NGX_Parameter_DLSS_Input_Bias_Current_Color_Mask},
        {sl::kBufferTypeTransparencyLayer, "DLSS.TransparencyLayer"},
        {sl::kBufferTypeTransparencyLayerOpacity, "DLSS.TransparencyLayerOpacity"},
        {sl::kBufferTypeColorBeforeTransparency, "DLSSD.ColorBeforeTransparency"},
        {sl::kBufferTypeScreenSpaceSubsurfaceScatteringGuide, "DLSSD.ScreenSpaceSubsurfaceScatteringGuide"},
        {sl::kBufferTypeColorBeforeScreenSpaceSubsurfaceScattering, "DLSSD.ColorBeforeScreenSpaceSubsurfaceScattering"},
        {sl::kBufferTypeColorAfterScreenSpaceSubsurfaceScattering, "DLSSD.ColorAfterScreenSpaceSubsurfaceScattering"},
        {sl::kBufferTypeDepthOfFieldGuide, "DLSSD.DepthOfFieldGuide"},
        {sl::kBufferTypeDisocclusionMask, NVSDK_NGX_Parameter_DLSS_DisocclusionMask},
        {sl::kBufferTypeSpecularMotionVectors, "GBuffer.SpecularMvec"},
        {sl::kBufferTypeParticleHint, "IsParticleMask"},
        {sl::kBufferTypeAnimatedTextureHint, "AnimatedTextureMask"},
    };
    // none of them tagged: none handed on, and nothing said
    CHECK(oneFrame(sl::kFeatureDLSS_RR, 1, 0, in) == sl::Result::eOk);
    for (auto& [type, name] : rr)
        CHECK(!ngx.evaluated.back().image(name));
    CHECK(!said("further inputs"));
    for (auto& [type, name] : rr)
        in.images.emplace(type, image(200 + type, 640, 360, VK_FORMAT_R16_SFLOAT));
    CHECK(oneFrame(sl::kFeatureDLSS_RR, 2, 0, in) == sl::Result::eOk);
    const Call c = ngx.evaluated.back();
    for (auto& [type, name] : rr)
        if (c.image(name) != native(200 + type))
        {
            std::printf("  %s did not come through\n", name);
            gFailed++;
        }
    CHECK(c.number(NVSDK_NGX_Parameter_DLSS_TransparencyLayer_Subrect_Base_X) == 3);
    CHECK(c.number(NVSDK_NGX_Parameter_DLSSD_DepthOfFieldGuide_Subrect_Base_Y) == 2);
    CHECK(c.number(NVSDK_NGX_Parameter_DLSS_Input_Bias_Current_Color_SubrectBase_X) == 3);
    CHECK(c.number(NVSDK_NGX_Parameter_DLSS_Input_Bias_Current_Color_SubrectBase_Y) == 2);
    CHECK(c.image(NVSDK_NGX_Parameter_Color) == native(1));
    CHECK(noImageLeft());
    // each its own corner
    const std::string bias = NVSDK_NGX_Parameter_DLSS_Input_Bias_Current_Color_Mask;
    for (auto& [type, name] : rr)
        gCorners[type] = type;
    CHECK(oneFrame(sl::kFeatureDLSS_RR, 3, 0, in) == sl::Result::eOk);
    gCorners.clear();
    int corners = 0;
    for (auto& [type, name] : rr)
    {
        std::string x = std::string(name) + ".Subrect.Base.X", y = std::string(name) + ".Subrect.Base.Y";
        if (name == bias)
            x = NVSDK_NGX_Parameter_DLSS_Input_Bias_Current_Color_SubrectBase_X,
            y = NVSDK_NGX_Parameter_DLSS_Input_Bias_Current_Color_SubrectBase_Y;
        const Call& own = ngx.evaluated.back();
        if (!own.has(x.c_str()))
            continue; // (NGX takes none for three of them)
        corners++;
        if (own.number(x.c_str()) != type || own.number(y.c_str()) != type + 1)
        {
            std::printf("  %s: another's corner\n", name);
            gFailed++;
        }
    }
    CHECK(corners == 9);
    CHECK(said("Ray Reconstruction's further inputs: current colour bias, transparency layer"));

    CHECK(oneFrame(sl::kFeatureDLSS, 4, 0, in) == sl::Result::eOk);
    CHECK(ngx.evaluated.back().image(NVSDK_NGX_Parameter_DLSS_Input_Bias_Current_Color_Mask) == native(229));
    CHECK(!ngx.evaluated.back().image("DLSS.TransparencyLayer"));
    CHECK(noImageLeft());

    in.images.emplace(sl::kBufferTypeUIColorAndAlpha, image(223, 1280, 720, VK_FORMAT_R8G8B8A8_UNORM));
    in.images.emplace(sl::kBufferTypeUIAlpha, image(269, 1280, 720, VK_FORMAT_R8_UNORM));
    CHECK(oneFrame(sl::kFeatureDLSS_G, 5, 0, in) == sl::Result::eOk);
    CHECK(ngx.evaluated.back().image(NVSDK_NGX_DLSSG_Parameter_UI) == native(223));
    CHECK(ngx.evaluated.back().image(NVSDK_NGX_DLSSG_Parameter_UIAlpha) == native(269));
    CHECK(ngx.evaluated.back().image(NVSDK_NGX_DLSSG_Parameter_HUDLess)); // NGX wants it beside them
    CHECK(ngx.evaluated.back().number(NVSDK_NGX_DLSSG_Parameter_UISubrectBaseX) == 3);
    CHECK(ngx.evaluated.back().number(NVSDK_NGX_DLSSG_Parameter_UISubrectWidth) == 1277);
    CHECK(noImageLeft());
}

VkResult setNumber(uint32_t viewport, sl::Feature feature, const char* name, uint32_t type, double v, bool atCreate = false)
{
    SlngxNgxNumber n{};
    n.version = SLNGX_NUMBER_VERSION;
    n.feature = feature;
    n.name = name;
    n.type = type;
    n.atCreate = atCreate;
    if (type == SLNGX_NUMBER_FLOAT)
        n.value.f = (float)v;
    else
        n.value.u = (uint32_t)(int32_t)v;
    return slngxSetNgxNumber(viewport, &n);
}

const char* const kLite = NVSDK_NGX_DLSSG_Parameter_LiteCandidateBlendingEnabled;
const char* const kEdge = NVSDK_NGX_DLSSG_Parameter_MinRelativeLinearDepthObjectSeparation;
const char* const kScale = NVSDK_NGX_DLSSG_Parameter_LinearizedDepth_Scale;

// With no numbers set everything goes through the one shared object.
void noNumbersNothingNew()
{
    Library lib;
    options(0);
    Inputs in;
    uint32_t n = 0;
    for (auto f : {sl::kFeatureDLSS, sl::kFeatureDLSS_RR, sl::kFeatureDLSS_G, sl::kFeatureDLSS_G})
        CHECK(oneFrame(f, ++n, 0, in) == sl::Result::eOk);
    CHECK(ngx.handedOut == 1);
    for (auto& c : ngx.evaluated)
        CHECK(c.object == ngx.objects[0].get());
    CHECK(ngx.made.size() == 3);
    CHECK(ngx.evaluated.back().number(kEdge) == 40); // NVIDIA's own default
}

// A number reaches the feature it is for, made and evaluated, and no other.
void numbersReachTheirFeature()
{
    Library lib;
    options(0), options(1);
    Inputs in;
    uint32_t n = 0;
    auto fg = [&](uint32_t viewport) {
        CHECK(oneFrame(sl::kFeatureDLSS_G, ++n, viewport, in) == sl::Result::eOk);
        return ngx.evaluated.back();
    };
    CHECK(!fg(0).has(kLite));
    CHECK(ngx.made.size() == 1);
    CHECK(setNumber(0, sl::kFeatureDLSS_G, kLite, SLNGX_NUMBER_UINT, 1, true) == VK_SUCCESS);
    CHECK(fg(0).number(kLite) == 1);
    CHECK(ngx.made.size() == 2 && ngx.made.back().number(kLite) == 1); // made again
    CHECK(fg(0).number(kLite) == 1 && ngx.made.size() == 2);           // once
    CHECK(!fg(1).has(kLite) && !ngx.made.back().has(kLite));           // not the other viewport's
    CHECK(oneFrame(sl::kFeatureDLSS, ++n, 0, in) == sl::Result::eOk);
    CHECK(!ngx.evaluated.back().has(kLite));                           // nor another feature's

    // one read at each evaluate makes nothing again
    const size_t made = ngx.made.size();
    CHECK(setNumber(0, sl::kFeatureDLSS_G, kScale, SLNGX_NUMBER_FLOAT, 0.1) == VK_SUCCESS);
    CHECK(fg(0).number(kScale) == (double)0.1f && ngx.made.size() == made);
    // the edge setting, which NVIDIA's helper writes itself
    CHECK(setNumber(0, sl::kFeatureDLSS_G, kEdge, SLNGX_NUMBER_FLOAT, 4) == VK_SUCCESS);
    CHECK(fg(0).number(kEdge) == 4 && fg(1).number(kEdge) == 40);
    CHECK(!said("does not reach NGX"));

    // taken back: gone from NGX's parameters, not left at 0
    CHECK(setNumber(0, sl::kFeatureDLSS_G, kLite, SLNGX_NUMBER_NONE, 0) == VK_SUCCESS);
    CHECK(!fg(0).has(kLite) && ngx.made.size() == made + 1 && !ngx.made.back().has(kLite));
    CHECK(ngx.evaluated.back().number(kEdge) == 4); // the others stay
    // freed with the feature
    CHECK(slFreeResources(sl::kFeatureDLSS_G, sl::ViewportHandle(0)) == sl::Result::eOk);
    CHECK(!fg(0).has(kScale) && ngx.evaluated.back().number(kEdge) == 40);
    // and a new one after that is seen as new
    CHECK(setNumber(0, sl::kFeatureDLSS_G, kLite, SLNGX_NUMBER_UINT, 1, true) == VK_SUCCESS);
    fg(0);
    CHECK(ngx.made.back().number(kLite) == 1);

    // the parameters left behind go: at once where no call was made with them,
    // else with the feature
    CHECK(slFreeResources(sl::kFeatureDLSS_G, sl::ViewportHandle(0)) == sl::Result::eOk);
    const size_t objects = ngx.objects.size();
    for (int i = 0; i < 20; i++)
    {
        CHECK(setNumber(0, sl::kFeatureDLSS_G, kLite, SLNGX_NUMBER_UINT, 1, true) == VK_SUCCESS);
        if (i >= 15)
            fg(0);
        CHECK(setNumber(0, sl::kFeatureDLSS_G, kLite, SLNGX_NUMBER_NONE, 0) == VK_SUCCESS);
        CHECK(ngx.objects.size() == objects + (i < 15 ? 0 : i - 14));
    }
    CHECK(slFreeResources(sl::kFeatureDLSS_G, sl::ViewportHandle(0)) == sl::Result::eOk);
    CHECK(ngx.objects.size() == objects);

    // for the upscalers too
    CHECK(setNumber(1, sl::kFeatureDLSS_RR, "DLSSD.Something", SLNGX_NUMBER_INT, -3, true) == VK_SUCCESS);
    CHECK(oneFrame(sl::kFeatureDLSS_RR, ++n, 1, in) == sl::Result::eOk);
    CHECK(ngx.made.back().number("DLSSD.Something") == -3 && ngx.evaluated.back().number("DLSSD.Something") == -3);
    CHECK(noImageLeft());
}

// A number changed between a rendered frame's generated ones waits for the next.
void numberChangedWithinASet()
{
    Library lib;
    options(0);
    Inputs in;
    uint32_t n = 0;
    auto set = [&](uint32_t from, uint32_t to) {
        sl::FrameToken& t = token(++n);
        constants(t, 0), tag(t, 0, in.images);
        for (uint32_t i = from; i <= to; i++)
        {
            CHECK(slngxSetGeneratedFrame(0, i, 3) == VK_SUCCESS);
            CHECK(evaluate(sl::kFeatureDLSS_G, t, 0) == sl::Result::eOk);
        }
    };
    set(1, 1);
    CHECK(setNumber(0, sl::kFeatureDLSS_G, kLite, SLNGX_NUMBER_UINT, 1, true) == VK_SUCCESS);
    set(2, 3);
    CHECK(ngx.made.size() == 1);
    set(1, 3);
    CHECK(ngx.made.size() == 2);
}

// Numbers are a device's features': none is left on the next one.
void numbersGoWithTheDevice()
{
    Library lib;
    options(0);
    Inputs in;
    CHECK(setNumber(0, sl::kFeatureDLSS_G, kLite, SLNGX_NUMBER_UINT, 1, true) == VK_SUCCESS);
    CHECK(oneFrame(sl::kFeatureDLSS_G, 1, 0, in) == sl::Result::eOk);
    CHECK(ngx.evaluated.back().number(kLite) == 1 && ngx.objects.size() == 2);
    CHECK(setDevice(1));
    options(0);
    CHECK(oneFrame(sl::kFeatureDLSS_G, 2, 0, in) == sl::Result::eOk);
    CHECK(!ngx.evaluated.back().has(kLite) && !ngx.made.back().has(kLite));
    // (the old device may be lost: what was NGX's there is left, with no call)
    CHECK(ngx.objects.size() == 3);
}

// What NGX says itself is not set, and what goes wrong is told.
void numbersRefused()
{
    Library lib;
    options(0);
    const auto fg = sl::kFeatureDLSS_G;
    for (const char* name : {NVSDK_NGX_DLSSG_Parameter_MultiFrameCountMax, NVSDK_NGX_DLSSG_Parameter_MultiFrameCount,
             NVSDK_NGX_DLSSG_Parameter_MultiFrameIndex, NVSDK_NGX_Parameter_FrameGeneration_Available,
             NVSDK_NGX_Parameter_DLSSOptimalSettingsCallback})
        CHECK(setNumber(0, fg, name, SLNGX_NUMBER_UINT, 9) == VK_ERROR_NOT_PERMITTED_KHR);
    CHECK(setNumber(0, fg, "", SLNGX_NUMBER_UINT, 1) == VK_ERROR_INITIALIZATION_FAILED);
    CHECK(setNumber(0, fg, "a", 4, 1) == VK_ERROR_INITIALIZATION_FAILED);
    CHECK(setNumber(0, sl::kFeatureReflex, "a", SLNGX_NUMBER_UINT, 1) == VK_ERROR_INITIALIZATION_FAILED);
    CHECK(setNumber(0, fg, "never set", SLNGX_NUMBER_NONE, 0) == VK_SUCCESS);
    CHECK(ngx.objects.size() == 1); // nothing kept for any of these
    SlngxMultiFrame most{SLNGX_MULTI_VERSION, 0};
    CHECK(slngxGetMultiFrame(&most) == VK_SUCCESS && most.maxGenerated == 5);
    // one that the helper writes over: said, once
    Inputs in;
    CHECK(setNumber(0, fg, NVSDK_NGX_DLSSG_Parameter_CameraNear, SLNGX_NUMBER_FLOAT, 77) == VK_SUCCESS);
    CHECK(oneFrame(fg, 1, 0, in) == sl::Result::eOk);
    CHECK(said("DLSSG.CameraNear does not reach NGX"));
    ngx.noMoreObjects = true;
    CHECK(setNumber(1, fg, "b", SLNGX_NUMBER_UINT, 1) == VK_ERROR_OUT_OF_HOST_MEMORY);
    CHECK(oneFrame(fg, 2, 0, in) == sl::Result::eOk);
    ngx.noMoreObjects = false;
    slShutdown();
    CHECK(ngx.objects.empty());
}

#endif

// ---- a set that is late ----

using Shown = std::vector<uint64_t>;

// The present ids of frame `n` with `generated` frames before it, all shown.
Shown idsOf(uint64_t n, uint32_t generated)
{
    Shown ids;
    for (uint64_t id = 8 * n + 8 - generated; id <= 8 * n + 8; id++)
        ids.push_back(id);
    return ids;
}
Shown operator+(Shown a, const Shown& b)
{
    a.insert(a.end(), b.begin(), b.end());
    return a;
}
Shown shownIds()
{
    return dev->read([](Device& d) { return d.presentIds; });
}
void ready(Presenter& p, uint64_t n)
{
    dev->change([&](Device& d) { d.timeline[p.ready] = n; });
}

// The card is late with the set in hand: the rendered frame whose hand-over
// ran out is taken, a third is not. `behind`: the set after the one in hand is
// ready with it, which is then shown without its generated frames; else every
// set is shown whole.
void lateSet(bool behind)
{
    Library lib;
    Presenter p;
    CHECK(p.present(5) == VK_SUCCESS);
    CHECK(p.releasedUpTo(1));
    CHECK(p.present(5, false) == VK_SUCCESS); // in hand, not ready
    CHECK(p.present(5, false) == VK_SUCCESS); // waits
    const auto from = Clock::now();
    CHECK(p.present(5, false, 50000000ull) == VK_SUCCESS); // waits too, once its time ran out
    CHECK(Clock::now() - from >= 50ms);
    CHECK(p.present(5, false, 50000000ull) == VK_TIMEOUT);
    CHECK(shownIds() == idsOf(1, 5)); // nothing of a set that is not ready
    ready(p, behind ? 3 : 2);
    CHECK(p.releasedUpTo(2));
    ready(p, 4);
    CHECK(p.releasedUpTo(4));
    CHECK(p.waitStats([](auto& s) { return s.realPresented == 4; }));
    CHECK(shownIds() == idsOf(1, 5) + idsOf(2, behind ? 0 : 5) + idsOf(3, 5) + idsOf(4, 5));
    CHECK(p.stats().framesSkipped == 0);
}
void lateSetIsShownWhole() { lateSet(false); }
void lateSetGivesUpItsGeneratedFrames() { lateSet(true); }

// The rendered frame of a set that gave its generated ones up is shown at once,
// not at the end of the time they had.
void lateSetShowsItsRenderedFrameAtOnce()
{
    Library lib;
    Presenter p;
    for (int i = 0; i < 3; i++) // 120 ms a frame: the rendered one comes 83 ms after the first
    {
        CHECK(p.present(5) == VK_SUCCESS);
        sleepFor(120ms);
    }
    CHECK(p.waitStats([](auto& s) { return s.realPresented == 3; }));
    CHECK(p.present(5, false) == VK_SUCCESS);
    CHECK(p.present(5, false) == VK_SUCCESS);
    CHECK(p.present(5, false, 5000000ull) == VK_SUCCESS);
    ready(p, 5);
    CHECK(p.waitStats([](auto& s) { return s.realPresented == 4; }, 50ms));
}

// Each waiting set counts its own time in the queue.
void lateSetsTimeInTheQueue()
{
    Library lib;
    Presenter p;
    CHECK(p.present(5, false) == VK_SUCCESS);
    CHECK(p.present(5, false) == VK_SUCCESS);
    sleepFor(100ms);
    CHECK(p.present(5, false, 5000000ull) == VK_SUCCESS);
    ready(p, 3);
    CHECK(p.waitStats([](auto& s) { return s.realPresented == 3; }));
    SlngxPresenterPaceStats pace{};
    pace.version = SLNGX_PACE_VERSION;
    CHECK(slngxPresenterGetPace(p.p, &pace) == VK_SUCCESS);
    CHECK(pace.queuedMs > 1 && pace.queuedMs < 100);
}

// Frames that were ready before the presenter took them: it sets the pace,
// also where it takes a while to learn that they were.
void paceWithASlowAnswer()
{
    Library lib;
    Presenter p;
    dev->askTakesMs = 2;
    dev->presentTakesMs = 5;
    for (int i = 0; i < 60; i++)
        CHECK(p.present(1) == VK_SUCCESS);
    SlngxPresenterPaceStats pace{};
    pace.version = SLNGX_PACE_VERSION;
    CHECK(slngxPresenterGetPace(p.p, &pace) == VK_SUCCESS);
    CHECK(pace.pacing == 1);
    CHECK(pace.readyWaitMs == 0);
}

// The set in hand has shown some of its generated frames, and has begun
// another: that one is shown, those after it are not.
void lateSetShowsWhatItBegan()
{
    Library lib;
    Presenter p;
    CHECK(p.present(5) == VK_SUCCESS);
    CHECK(p.releasedUpTo(1));
    CHECK(p.waitStats([](auto& s) { return s.realPresented == 1; }));
    dev->change([](Device& d) { d.imagesAfterFirst = false; });
    CHECK(p.present(5) == VK_SUCCESS);
    CHECK(dev->waitFor([](Device& d) { return d.presentIds.size() == 7; }));
    CHECK(p.present(5) == VK_SUCCESS);
    CHECK(p.present(5, true, 50000000ull) == VK_SUCCESS);
    dev->change([](Device& d) { d.noImages = false, d.imagesAfterFirst = true; });
    CHECK(p.releasedUpTo(4));
    CHECK(p.waitStats([](auto& s) { return s.realPresented == 4; }));
    const Shown begun{8 * 2 + 3, 8 * 2 + 4, 8 * 2 + 8};
    CHECK(shownIds() == idsOf(1, 5) + begun + idsOf(3, 5) + idsOf(4, 5));
    CHECK(p.stats().framesSkipped == 0);
}

// The slots of sets that gave frames up are used again: many in a row, and
// every rendered frame is shown.
void lateSetsInARow()
{
    Library lib;
    Presenter p;
    uint64_t taken = 0;
    CHECK(p.present(5) == VK_SUCCESS);
    for (int i = 0; i < 12; i++)
    {
        CHECK(p.releasedUpTo(p.frame));
        taken = p.frame;
        CHECK(p.present(5, false) == VK_SUCCESS);
        CHECK(p.present(3, false) == VK_SUCCESS);
        CHECK(p.present(5, false, 5000000ull) == VK_SUCCESS);
        ready(p, taken + 3);
    }
    CHECK(p.releasedUpTo(p.frame));
    CHECK(p.waitStats([&](auto& s) { return s.realPresented == p.frame; }));
    const Shown ids = shownIds();
    CHECK(std::is_sorted(ids.begin(), ids.end()) && std::adjacent_find(ids.begin(), ids.end()) == ids.end());
    CHECK(p.stats().framesSkipped == 0 && p.stats().lastError == VK_SUCCESS);
}

// Nothing changes where a set has one generated frame or none, for a caller
// that does not wait, and in time.
void onlyALateSetOfSeveral()
{
    for (uint32_t generated : {0u, 1u})
    {
        Library lib;
        Presenter p;
        CHECK(p.present(generated, false) == VK_SUCCESS);
        CHECK(p.present(generated, false) == VK_SUCCESS);
        CHECK(p.present(generated, false, 50000000ull) == VK_TIMEOUT);
        ready(p, 2);
        CHECK(p.waitStats([](auto& s) { return s.realPresented == 2; }));
        CHECK(shownIds() == idsOf(1, generated) + idsOf(2, generated));
    }
    Library lib;
    Presenter p;
    CHECK(p.present(5, false) == VK_SUCCESS);
    CHECK(p.present(5, false) == VK_SUCCESS);
    CHECK(p.present(5, false, 0) == VK_TIMEOUT);
    // a set in hand with one generated frame keeps it
    ready(p, 2);
    CHECK(p.waitStats([](auto& s) { return s.realPresented == 2; }));
    CHECK(shownIds() == idsOf(1, 5) + idsOf(2, 5));
    CHECK(p.present(1, false) == VK_SUCCESS);
    CHECK(p.present(5, false) == VK_SUCCESS);
    CHECK(p.present(5, false, 50000000ull) == VK_SUCCESS);
    ready(p, p.frame);
    CHECK(p.waitStats([](auto& s) { return s.realPresented == 5; }));
    CHECK(shownIds() == idsOf(1, 5) + idsOf(2, 5) + idsOf(4, 1) + idsOf(5, 5) + idsOf(6, 5));
}

// A window that takes no frames takes none of this either.
void lateSetForAHiddenWindow()
{
    Library lib;
    Presenter p;
    CHECK(p.present(5) == VK_SUCCESS);
    CHECK(p.releasedUpTo(1));
    dev->change([](Device& d) { d.noImages = true; });
    CHECK(p.present(5) == VK_SUCCESS);
    for (const auto until = Clock::now() + 3s; Clock::now() < until && !p.window().blocked;)
        sleepFor(1ms);
    CHECK(p.window().blocked);
    CHECK(p.present(5) == VK_SUCCESS);
    CHECK(p.present(5) == VK_SUCCESS); // (the set in hand dropped for the one waiting)
    CHECK(p.present(5, true, 5000000ull) == VK_TIMEOUT);
    dev->change([](Device& d) { d.noImages = false; });
    CHECK(p.releasedUpTo(p.frame - 1));
}

// Nor does one whose present does not return, which only the time says.
void lateSetBehindABlockedPresent()
{
    Library lib;
    Presenter p;
    dev->change([](Device& d) { d.presentBlocks = true; });
    CHECK(p.present(5) == VK_SUCCESS);
    CHECK(dev->waitFor([](Device& d) { return d.inPresent; }));
    CHECK(p.present(5) == VK_SUCCESS);
    CHECK(p.present(5, true, 400000000ull) == VK_TIMEOUT);
    dev->change([](Device& d) { d.presentBlocks = false; });
    CHECK(p.releasedUpTo(2));
}

#ifdef SLNGX_PRESENT_HOOK_VERSION
// A rendered frame alone that waits keeps the present mode asked for.
void lateSetBehindARenderedFrameAlone()
{
    Library lib;
    Presenter p;
    VkPresentModeKHR used{};
    CHECK(slngxPresenterSetPresentMode(p.p, VK_PRESENT_MODE_MAILBOX_KHR, &used) == VK_SUCCESS);
    CHECK(p.present(0, false) == VK_SUCCESS);
    CHECK(p.present(0, false) == VK_SUCCESS);
    CHECK(p.present(5, false, 50000000ull) == VK_TIMEOUT);
    ready(p, 2);
    CHECK(p.waitStats([](auto& s) { return s.realPresented == 2; }));
    CHECK(dev->read([](Device& d) { return d.swapchains[d.presentedTo]; }) == VK_PRESENT_MODE_MAILBOX_KHR);
}
#endif

// A pause releases both sets that wait.
void pauseWithTwoSetsWaiting()
{
    Library lib;
    Presenter p;
    CHECK(p.present(5, false) == VK_SUCCESS);
    CHECK(p.present(5, false) == VK_SUCCESS);
    CHECK(p.present(5, false, 50000000ull) == VK_SUCCESS);
    auto paused = std::async(std::launch::async, [&] { return slngxPresenterPause(p.p); });
    CHECK(paused.wait_for(100ms) == std::future_status::timeout); // the set in hand is not ready
    ready(p, 3);
    CHECK(paused.get() == VK_SUCCESS);
    CHECK(p.releasedUpTo(3, 0ms));
    CHECK(p.stats().realPresented == 1 && p.stats().framesSkipped == 2);
    slngxPresenterResume(p.p);
    CHECK(p.present(5) == VK_SUCCESS);
    CHECK(p.waitStats([](auto& s) { return s.realPresented == 2; }));
}

// ---- the time between two rendered frames ----

// `n` sets of five, one every `each`: the average the presenter then has, over
// the time they took, a frame.
double averageAfter(Presenter& p, int n, Clock::duration each)
{
    auto due = Clock::now();
    const auto from = due;
    for (int i = 0; i < n; i++)
    {
        sleepUntil(due += each);
        CHECK(p.present(5) == VK_SUCCESS);
    }
    CHECK(p.releasedUpTo(p.frame));
    return p.stats().intervalMs / (std::chrono::duration<double, std::milli>(Clock::now() - from).count() / n);
}

// A frame rate that stays lower is followed: frames half as long again within
// 22 of them, longer ones within 26, after a start with no time between two too.
void averageFollowsALowerRate()
{
    Library lib;
    Presenter p;
    averageAfter(p, 20, 16ms);
    CHECK(averageAfter(p, 22, 24ms) > 0.9);
    CHECK(averageAfter(p, 26, 72ms) > 0.9);
    p.end();
    Presenter q;
    CHECK(q.present(5) == VK_SUCCESS);
    CHECK(q.present(5) == VK_SUCCESS);
    CHECK(averageAfter(q, 30, 40ms) > 0.85);
}

// Three late frames in a row are not: the sets after them are spread as before.
void averageAfterALateFrame()
{
    Library lib;
    Presenter p;
    averageAfter(p, 20, 20ms);
    const float before = p.stats().intervalMs;
    for (int i = 0; i < 3; i++)
    {
        sleepFor(180ms);
        CHECK(p.present(5) == VK_SUCCESS);
        CHECK(p.releasedUpTo(p.frame));
    }
    CHECK(p.stats().intervalMs < before * 1.2);
    // nor once a hitch or a pause came between
    const auto late = [&](std::vector<Clock::duration> each) {
        for (const auto t : each)
        {
            sleepFor(t);
            CHECK(p.present(5) == VK_SUCCESS);
            CHECK(p.releasedUpTo(p.frame));
        }
    };
    averageAfter(p, 40, 20ms);
    late({180ms, 180ms, 180ms, 260ms, 180ms, 180ms, 180ms});
    CHECK(p.stats().intervalMs < before * 1.5);
    averageAfter(p, 40, 20ms);
    late({180ms, 180ms, 180ms});
    CHECK(slngxPresenterPause(p.p) == VK_SUCCESS);
    slngxPresenterResume(p.p);
    late({20ms, 180ms, 180ms, 180ms});
    CHECK(p.stats().intervalMs < before * 1.5);
    // (with one generated frame a tenth of it counts)
    CHECK(p.waitStats([&](auto& s) { return s.realPresented == p.frame; }));
    sleepFor(180ms);
    CHECK(p.present(1) == VK_SUCCESS);
    CHECK(p.releasedUpTo(p.frame));
    CHECK(p.stats().intervalMs > before * 1.5);
}

// The frames refused between two sets count: the card did their work too. Each
// does once, however often it is handed over and whatever its number; one that
// is taken in the end is none.
void averageWithFramesRefused()
{
    for (const bool taken : {false, true})
    {
        Library lib;
        Presenter p;
        p.oneNumber = !taken;
        averageAfter(p, 12, 40ms);
        CHECK(p.waitStats([&](auto& s) { return s.realPresented == p.frame; }));
        CHECK(p.present(5, false) == VK_SUCCESS); // in hand
        CHECK(p.present(5, false) == VK_SUCCESS); // waits
        auto due = Clock::now();
        for (int i = 0; i < 24; i++)
        {
            // the one in hand, `next` waits, and one more is refused twice
            const uint64_t next = p.frame, last = next - (i && !taken ? 2 : 1);
            CHECK(p.present(5, false, 0) == VK_TIMEOUT);
            p.frame--;
            CHECK(p.present(5, false, 0) == VK_TIMEOUT);
            sleepUntil(due += taken || !i ? 40ms : 80ms);
            dev->change([&](Device& d) { d.timeline[p.ready] = last; });
            CHECK(p.releasedUpTo(last));
            if (taken)
                p.frame--;
            CHECK(p.present(5, false) == VK_SUCCESS);
        }
        CHECK(p.stats().intervalMs > 36 && p.stats().intervalMs < 50);
        dev->change([&](Device& d) { d.timeline[p.ready] = p.frame; });
    }
}

struct Test
{
    const char* name;
    void (*run)();
};

const Test kTests[] = {
    {"frame numbers that go back", frameNumbersGoBack},
    {"a dropped frame, nothing submitted", droppedWithNothingSubmitted},
    {"a dropped frame, its generated one submitted", droppedAfterItsGeneratedFrame},
    {"a dropped frame keeps its slot", droppedFrameKeepsItsSlot},
    {"an old swapchain destroyed later", oldSwapchainDestroyedLater},
    {"an old swapchain destroyed at the end", oldSwapchainDestroyedAtTheEnd},
    {"an old swapchain in use is kept", oldSwapchainInUseIsKept},
    {"an old swapchain waits for its own presents", oldSwapchainWaitsForItsOwn},
#if SLNGX_WINDOWS_PRESENTS
    {"an old swapchain ended first", oldSwapchainIsEndedFirst},
    {"the size changes while an old swapchain ends", sizeChangesWhileTheOldSwapchainEnds},
    {"a copy waits for the one before", copiesWaitForTheOneBefore},
#endif
    {"a marker that waits holds up no other call", markerHoldsUpNoOtherCall},
    {"the end waits for calls under way", endWaitsForTheMarker},
    {"a creation refused", creationRefused},
    {"the pace with a slow answer", paceWithASlowAnswer},
    {"a queue told once that it presents out of band", toldOutOfBandOnce},
    {"the end waits for a sleep under way", endWaitsForASleepUnderWay},
    {"a replaced device's end waits for a sleep", replacedEndWaitsForASleep},
    {"a late set is shown whole", lateSetIsShownWhole},
    {"a late set gives up its generated frames", lateSetGivesUpItsGeneratedFrames},
    {"a late set shows its rendered frame at once", lateSetShowsItsRenderedFrameAtOnce},
    {"late sets' time in the queue", lateSetsTimeInTheQueue},
    {"a late set shows what it began", lateSetShowsWhatItBegan},
    {"late sets in a row", lateSetsInARow},
    {"only a late set of several", onlyALateSetOfSeveral},
    {"a late set for a hidden window", lateSetForAHiddenWindow},
    {"a late set behind a blocked present", lateSetBehindABlockedPresent},
    {"a pause with two sets waiting", pauseWithTwoSetsWaiting},
    {"a lower frame rate is followed", averageFollowsALowerRate},
    {"the average after a late frame", averageAfterALateFrame},
    {"the average with frames refused", averageWithFramesRefused},
#ifdef SLNGX_PRESENT_HOOK_VERSION
    {"the present hook", hookGoesAroundEachPresent},
    {"a late set behind a rendered frame alone", lateSetBehindARenderedFrameAlone},
    {"present modes", presentModes},
    {"a mode asked for meanwhile", modeAskedForMeanwhile},
    {"a mode asked for behind a generated frame", modeAskedForBehindAGeneratedFrame},
#endif
#ifdef SLNGX_NUMBER_VERSION
    {"further inputs", furtherInputs},
    {"no numbers, nothing new", noNumbersNothingNew},
    {"numbers reach their feature", numbersReachTheirFeature},
    {"a number changed within a set", numberChangedWithinASet},
    {"numbers go with the device", numbersGoWithTheDevice},
    {"numbers refused", numbersRefused},
#endif
};

} // namespace

int main(int argc, char** argv)
{
    int run = 0, bad = 0;
    for (auto& t : kTests)
    {
        if (argc > 1 && !std::strstr(t.name, argv[1]))
            continue;
        gTest = t.name;
        const int before = gFailed;
        t.run();
        const bool ok = gFailed == before;
        std::printf("%s: %s\n", ok ? "ok  " : "FAIL", t.name);
        std::fflush(stdout);
        run++, bad += !ok;
    }
    std::printf("%d run, %d failed\n", run, bad);
    return bad || !run;
}
