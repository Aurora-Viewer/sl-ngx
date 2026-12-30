// SPDX-License-Identifier: MIT
//
// sl-ngx's way to a number of NVIDIA NGX's that Streamline's interface has no
// field for (sl-ngx's own function, not Streamline's: find it with
// dlsym/GetProcAddress).

#pragma once

#include <stdint.h>
#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SLNGX_NUMBER_VERSION 1

typedef enum SlngxNumberType
{
    SLNGX_NUMBER_NONE = 0, // taken back: NGX's own default again
    SLNGX_NUMBER_UINT = 1, // (a boolean of NGX's is one, 0 or 1)
    SLNGX_NUMBER_INT = 2,
    SLNGX_NUMBER_FLOAT = 3
} SlngxNumberType;

typedef struct SlngxNgxNumber
{
    uint32_t version;           // SLNGX_NUMBER_VERSION
    uint32_t feature;           // sl::Feature: DLSS, Ray Reconstruction or Frame Generation, which each have their own
    const char* name;           // NGX's name for it, from NVIDIA's headers ("DLSSG.LiteCandidateBlendingEnabled")
    uint32_t type;              // SlngxNumberType, the one NVIDIA's header says; NGX need not take another
    uint32_t atCreate;          // not 0: NGX reads it as it makes the feature, which is made again at the next
                                // evaluate where the number changed (with its history lost, and a hitch)
    union
    {
        uint32_t u;
        int32_t i;
        float f;
    } value;
} SlngxNgxNumber;

// Hands NGX a number with every feature of that kind made and every evaluate
// on the viewport, from its next evaluate on, until it is taken back or the
// feature is freed (slFreeResources). It starts with none, as it does on a
// new device. What a number does, and whether the driver's or the model
// library's version knows it at all, is NGX's business: an unknown one is
// ignored there without a word. A number that sl-ngx or NVIDIA's helpers
// write themselves from the inputs does not come through, which the log says
// once, except "DLSSG.MinRelativeLinearDepthObjectSeparation", which is taken
// from here.
// VK_ERROR_INITIALIZATION_FAILED: a null argument, another version, no name,
// or an unknown feature or type. VK_ERROR_NOT_PERMITTED_KHR: a name that is
// NGX's own to say, such as what the card can do or how many frames it may
// generate, which are read, not set, or what slngxSetGeneratedFrame sets. VK_ERROR_DEVICE_LOST: no device yet
// (slSetVulkanInfo), or NGX did not start on it. Any other: NGX gave no
// parameters to write to, and the number is not set.
VkResult slngxSetNgxNumber(uint32_t viewport, const SlngxNgxNumber* number);

typedef VkResult (*PFN_slngxSetNgxNumber)(uint32_t, const SlngxNgxNumber*);

#ifdef __cplusplus
}
#endif
