// SPDX-License-Identifier: MIT
//
// What sl_ngx.cpp and presenter.cpp share.

#pragma once

#include <vulkan/vulkan.h>

#include "sl/sl.h"
#include "sl/sl_reflex.h"

// Whether the window's images are Windows' (WINDOWS=1 with `make unit` builds
// the unit tests so elsewhere), where the driver
// - gives an image before it is free, its semaphore to come: the presenter
//   waits for the copy before (acquire in presenter.cpp), or they pile up;
// - can lose its pace for good after a swapchain made from another (its
//   oldSwapchain), one whose presents are over too: the old one is ended
//   first (makeSwapchain).
#ifndef SLNGX_WINDOWS_PRESENTS
#ifdef _WIN32
#define SLNGX_WINDOWS_PRESENTS 1
#else
#define SLNGX_WINDOWS_PRESENTS 0
#endif
#endif

namespace slngx
{

// The device slSetVulkanInfo gave, or false when there is none.
bool currentDevice(VkInstance& instance, VkPhysicalDevice& physicalDevice, VkDevice& device);

void log(sl::LogType type, const char* fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 2, 3)))
#endif
    ;

// Reflex and PCL, on the presenter's swapchain (no-ops without one).
sl::Result reflexGetState(sl::ReflexState& state);
sl::Result reflexSleep(const sl::FrameToken& frame);
sl::Result reflexSetOptions(const sl::ReflexOptions& options);
sl::Result pclSetMarker(sl::PCLMarker marker, const sl::FrameToken& frame);

// Whether the physical device has the extension.
bool deviceHasExtension(VkPhysicalDevice physicalDevice, const char* name);
bool instanceHasExtension(const char* name);

// A presenter left running at slShutdown: stopped and its Vulkan objects
// destroyed (the device still works).
void endPresenter();
// A presenter left running on a replaced device: stopped without a Vulkan
// call or a join (the old device may be lost); its objects leak there.
void abandonPresenter();

} // namespace slngx
