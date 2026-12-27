// Smoke test: drives libsl_ngx.so through Streamline's public interface
// only, on a real NVIDIA Vulkan device. Upscales a flat colour and checks
// the output took it on.
//
//   tests/smoke <model folder> [rr|rr-guides|both|abandon|fg|fg-multi|fg-abandon|fg-evaluate-fails|fg-fails-run|optimal-refused|exposure|auto-exposure|late-exposure|late-submit|rr-inputs|dlss-bias|fg-numbers]
// "rr-guides" runs Ray Reconstruction with its two optional guides tagged,
// the reflections' hit distance and the responsivity mask, each for the first
// half of the run: the log must name both while they are tagged, neither once
// they are not, and once each. "both" runs Ray Reconstruction, then DLSS, on
// one device. "abandon" runs
// DLSS on one device, leaves its feature there and runs DLSS again on a
// second device (as after a device loss: no NGX call on the first);
// "fg-abandon" does the same with Frame Generation. "fg-multi" pans a picture
// and has one to as many frames generated as the card allows, the count
// changing from one rendered frame to the next: each must show the picture at
// its own part of the way; and generated frames asked for out of order, or
// after a refused one, must be refused and leave the next ones whole.
// "fg-evaluate-fails"
// hands Frame Generation's first evaluate an output region larger than its
// image: NGX makes the feature, then refuses the evaluate, and the call must
// say so with eErrorComputeFailed, not eErrorNGXFailed (a feature not
// made); the next evaluates use that feature. "fg-fails-run" has the first
// frame refused 601 times after one evaluate with no output: the missing
// output logged once, the refusal twice (the first and the 601st), and the
// success after them once. "optimal-refused" asks DLSS's optimal settings
// for a size NGX refuses, then a size it answers, by turns, the second
// answer from the cache: each refusal after a success is logged, and each
// success after a refusal once. "exposure" runs DLSS as Aurora Viewer does:
// automatic exposure off, its own exposure tagged, and slAllocateResources
// called before the frame's tags (here at every frame). Each DLSS feature
// runs at Quality, then Performance (a new feature inside the evaluate):
// two features made per run, no more. "auto-exposure" allocates before the
// tags at every frame too, with no exposure tagged: three, the first
// evaluate making the allocation's feature again with automatic exposure,
// and no more. "late-exposure" allocates after the tags at every frame,
// with no exposure tagged until Performance, which tags one: the allocation
// that makes the Performance feature takes that tag, two features and no
// more. "late-submit" holds back the command buffer that replaces the
// Quality feature while ten frame tokens are taken: the feature must be kept
// all that time, and be released at the first token after the GPU ran it.
// "rr-inputs" runs Ray Reconstruction with the further inputs of its that
// only some applications have (a transparency layer, a particle mask and so
// on) tagged for the first half of the run, "dlss-bias" DLSS with its
// current colour bias: the log must name them once, then once that there are
// none. "fg-numbers" sets numbers of NGX's (slngxSetNgxNumber): the lighter
// blending from the first frame, the edge setting from the third, the
// blending taken back at the fifth, which makes the feature again; and what
// NGX says itself must be refused.
// Exit 0: every run wrote the input colour. Exit 2: not supported here.
#include <vulkan/vulkan.h>

#include "sl/sl.h"
#include "sl/sl_dlss.h"
#include "sl/sl_dlss_d.h"
#include "sl/sl_helpers_vk.h"
#include "sl_ngx/number.h"
#include "sl_ngx/present.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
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

static VkDevice dev;
static VkPhysicalDevice pd;

static uint32_t memoryType(uint32_t bits, VkMemoryPropertyFlags want)
{
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want)
            return i;
    std::fprintf(stderr, "no memory type\n");
    std::exit(1);
}

struct Image
{
    VkImage image;
    VkImageView view;
    VkDeviceMemory memory;
    VkFormat format;
    uint32_t w, h;
    VkImageUsageFlags usage;
};

static Image makeImage(uint32_t w, uint32_t h, VkFormat format, VkImageUsageFlags usage, VkImageAspectFlags aspect)
{
    Image im{};
    im.format = format;
    im.w = w;
    im.h = h;
    im.usage = usage;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = format;
    ci.extent = {w, h, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage;
    VK(vkCreateImage(dev, &ci, nullptr, &im.image));
    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(dev, im.image, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = memoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VK(vkAllocateMemory(dev, &ai, nullptr, &im.memory));
    VK(vkBindImageMemory(dev, im.image, im.memory, 0));
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = im.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    vi.subresourceRange = {aspect, 0, 1, 0, 1};
    VK(vkCreateImageView(dev, &vi, nullptr, &im.view));
    return im;
}

static void barrier(VkCommandBuffer cmd, const Image& im, VkImageAspectFlags aspect, VkImageLayout from,
    VkImageLayout to)
{
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = im.image;
    b.subresourceRange = {aspect, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr,
        0, nullptr, 1, &b);
}

static sl::Resource resourceOf(const Image& im, VkImageLayout layout)
{
    sl::Resource r(sl::ResourceType::eTex2d, (void*)im.image, (void*)im.memory, (void*)im.view, (uint32_t)layout);
    r.width = im.w;
    r.height = im.h;
    r.nativeFormat = (uint32_t)im.format;
    r.mipLevels = 1;
    r.arrayLayers = 1;
    r.usage = (uint32_t)im.usage;
    return r;
}

static float half(uint16_t h)
{
    uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float v = e == 0 ? std::ldexp((float)m, -24) : e == 31 ? INFINITY : std::ldexp((float)(m | 1024), (int)e - 25);
    return s ? -v : v;
}

static int upscalerMade; // "DLSS feature made" or "Ray Reconstruction feature made" lines
static int fgMade;      // "frame generation made" lines: one per feature made
static int fgFailLines; // "NGX frame generation failed" lines logged
static int fgAgain;     // "frame generation works again" lines
static int fgMissing;   // "frame generation needs" lines
static int fg601;       // refusal lines that say "(601 in a row)"
static int fgFirst;     // "first frame generation" lines: one per feature's first frame taken
static char fgAgainLine[256]; // the last "works again" line
static int optimalFailLines; // "no optimal settings" or "no render size" lines
static int optimalAgain;     // "the optimal settings query works again" lines
static int guidesOn;         // "optional guides" lines that name both as tagged
static int guidesOff;        // "optional guides" lines that name neither
static int replacedReleased; // "a replaced feature released" lines
static int inputsOn;         // "further inputs" lines that name some
static int inputsOff;        // "further inputs: none" lines
static int notReached;       // "does not reach NGX" lines

static void logMessage(sl::LogType type, const char* msg)
{
    std::fprintf(stderr, "[sl %d] %s\n", (int)type, msg);
    if (std::strstr(msg, " feature made, "))
        upscalerMade++;
    if (std::strstr(msg, "sl-ngx: a replaced feature released"))
        replacedReleased++;
    if (std::strstr(msg, "optional guides: hit distance tagged, responsivity mask tagged"))
        guidesOn++;
    if (std::strstr(msg, "optional guides: hit distance none, responsivity mask none"))
        guidesOff++;
    if (std::strstr(msg, "'s further inputs: "))
        (std::strstr(msg, "'s further inputs: none") ? inputsOff : inputsOn)++;
    if (std::strstr(msg, "does not reach NGX"))
        notReached++;
    if (std::strstr(msg, "sl-ngx: frame generation made"))
        fgMade++;
    if (std::strstr(msg, "sl-ngx: NGX frame generation failed"))
        fgFailLines++;
    if (std::strstr(msg, "sl-ngx: no optimal settings") || std::strstr(msg, "sl-ngx: NGX has no render size"))
        optimalFailLines++;
    if (std::strstr(msg, "sl-ngx: the optimal settings query works again"))
        optimalAgain++;
    if (std::strstr(msg, "sl-ngx: frame generation works again"))
    {
        fgAgain++;
        std::snprintf(fgAgainLine, sizeof fgAgainLine, "%s", msg);
    }
    if (std::strstr(msg, "sl-ngx: frame generation needs"))
        fgMissing++;
    if (std::strstr(msg, "sl-ngx: NGX frame generation failed") && std::strstr(msg, "(601 in a row)"))
        fg601++;
    if (std::strstr(msg, "sl-ngx: first frame generation"))
        fgFirst++;
}

// Frame generation: the same flat frame twice over, with no motion, so the
// frame NGX puts between them must be that frame again.
// `free`: the feature freed at the end, else left on this device.
// `numbers`: NGX's numbers set on the way ("fg-numbers").
static int frameGeneration(VkQueue queue, uint32_t family, bool free = true, int refusals = 0, bool numbers = false)
{
    std::printf("--- Frame Generation\n");
    sl::AdapterInfo adapter{};
    adapter.vkPhysicalDevice = pd;
    sl::Result supported = slIsFeatureSupported(sl::kFeatureDLSS_G, adapter);
    std::printf("supported: %d\n", (int)supported);
    if (supported != sl::Result::eOk)
        return 2;

    const uint32_t w = 1920, h = 1080;
    const VkImageUsageFlags in = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    Image hudless = makeImage(w, h, VK_FORMAT_R8G8B8A8_UNORM, in, VK_IMAGE_ASPECT_COLOR_BIT);
    Image depth = makeImage(w, h, VK_FORMAT_D32_SFLOAT, in, VK_IMAGE_ASPECT_DEPTH_BIT);
    Image motion = makeImage(w, h, VK_FORMAT_R16G16_SFLOAT, in, VK_IMAGE_ASPECT_COLOR_BIT);
    Image output = makeImage(w, h, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT);

    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = (VkDeviceSize)w * h * 4;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer readback;
    VK(vkCreateBuffer(dev, &bci, nullptr, &readback));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, readback, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex =
        memoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkDeviceMemory readbackMem;
    VK(vkAllocateMemory(dev, &ai, nullptr, &readbackMem));
    VK(vkBindBufferMemory(dev, readback, readbackMem, 0));

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = family;
    VkCommandPool pool;
    VK(vkCreateCommandPool(dev, &pci, nullptr, &pool));
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    VK(vkAllocateCommandBuffers(dev, &cai, &cmd));
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence;
    VK(vkCreateFence(dev, &fci, nullptr, &fence));
    auto submit = [&] {
        VK(vkEndCommandBuffer(cmd));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VK(vkQueueSubmit(queue, 1, &si, fence));
        VK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 5000000000ull));
        VK(vkResetFences(dev, 1, &fence));
    };
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};

    const float want[3] = {0.25f, 0.5f, 0.75f};
    const VkImageAspectFlags C = VK_IMAGE_ASPECT_COLOR_BIT;
    VK(vkBeginCommandBuffer(cmd, &begin));
    auto clear = [&](Image& im, VkClearColorValue v) {
        barrier(cmd, im, C, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkImageSubresourceRange range{C, 0, 1, 0, 1};
        vkCmdClearColorImage(cmd, im.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &v, 1, &range);
    };
    clear(hudless, {{want[0], want[1], want[2], 1.0f}});
    clear(motion, {{0, 0, 0, 0}});
    clear(output, {{0, 0, 0, 0}});
    barrier(cmd, depth, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkClearDepthStencilValue far{1.0f, 0};
    VkImageSubresourceRange drange{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    vkCmdClearDepthStencilImage(cmd, depth.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &far, 1, &drange);
    for (Image* im : {&hudless, &motion})
        barrier(cmd, *im, C, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    barrier(cmd, depth, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    barrier(cmd, output, C, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
    submit();

    const auto RO = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    sl::Resource rHudless = resourceOf(hudless, RO), rDepth = resourceOf(depth, RO), rMotion = resourceOf(motion, RO),
                 rOut = resourceOf(output, VK_IMAGE_LAYOUT_GENERAL);
    const auto L = sl::ResourceLifecycle::eValidUntilEvaluate;
    sl::Extent ext{0, 0, w, h};
    sl::ResourceTag tags[] = {
        sl::ResourceTag(&rHudless, sl::kBufferTypeHUDLessColor, L, &ext),
        sl::ResourceTag(&rDepth, sl::kBufferTypeDepth, L, &ext),
        sl::ResourceTag(&rMotion, sl::kBufferTypeMotionVectors, L, &ext),
    };
    // the output goes with the evaluate, not with the frame's tags
    sl::ResourceTag outTag(&rOut, sl::kBufferTypeScalingOutputColor, L, &ext);
    // past the output image: NGX refuses the evaluate, the feature is made
    sl::Extent tooBig{0, 0, 2 * w, 2 * h};
    sl::ResourceTag badOutTag(&rOut, sl::kBufferTypeScalingOutputColor, L, &tooBig);
    int bad = 0;

    sl::Constants c{};
    sl::float4x4 identity;
    identity.setRow(0, {1, 0, 0, 0});
    identity.setRow(1, {0, 1, 0, 0});
    identity.setRow(2, {0, 0, 1, 0});
    identity.setRow(3, {0, 0, 0, 1});
    c.cameraViewToClip = c.clipToCameraView = c.clipToLensClip = c.clipToPrevClip = c.prevClipToClip = identity;
    c.jitterOffset = {0, 0};
    c.mvecScale = {1.0f / w, 1.0f / h};
    c.cameraPinholeOffset = {0, 0};
    c.cameraPos = {0, 0, 0};
    c.cameraUp = {0, 1, 0};
    c.cameraRight = {1, 0, 0};
    c.cameraFwd = {0, 0, -1};
    c.cameraNear = 0.1f;
    c.cameraFar = 1000.0f;
    c.cameraFOV = 1.0f;
    c.cameraAspectRatio = (float)w / h;
    c.depthInverted = sl::Boolean::eFalse;
    c.cameraMotionIncluded = sl::Boolean::eTrue;
    c.motionVectors3D = sl::Boolean::eFalse;
    c.orthographicProjection = sl::Boolean::eFalse;
    c.motionVectorsDilated = sl::Boolean::eFalse;
    c.motionVectorsJittered = sl::Boolean::eFalse;

    sl::ViewportHandle viewport(9);
    for (uint32_t frame = 0; frame < 8; frame++)
    {
        sl::FrameToken* token = nullptr;
        SL(slGetNewFrameToken(token, nullptr));
        c.reset = frame == 0 ? sl::Boolean::eTrue : sl::Boolean::eFalse;
        SL(slSetConstants(c, *token, viewport));
        VK(vkBeginCommandBuffer(cmd, &begin));
        SL(slSetTagForFrame(*token, viewport, tags, 3, (sl::CommandBuffer*)cmd));
        if (numbers)
        {
            const char* lite = "DLSSG.LiteCandidateBlendingEnabled";
            const auto set = [&](const char* name, uint32_t type, uint32_t atCreate, float v) {
                SlngxNgxNumber x{SLNGX_NUMBER_VERSION, sl::kFeatureDLSS_G, name, type, atCreate, {}};
                if (type == SLNGX_NUMBER_FLOAT)
                    x.value.f = v;
                else
                    x.value.u = (uint32_t)v;
                const VkResult r = slngxSetNgxNumber((uint32_t)viewport, &x);
                std::printf("frame %u, %s (type %u) to %g: %d\n", frame, name, type, v, (int)r);
                return r;
            };
            if (frame == 0)
            {
                for (const char* own : {"DLSSG.MultiFrameCountMax", "FrameInterpolation.Available"})
                    if (set(own, SLNGX_NUMBER_UINT, 0, 5) != VK_ERROR_NOT_PERMITTED_KHR)
                        bad++;
                if (set(lite, SLNGX_NUMBER_UINT, 1, 1) != VK_SUCCESS)
                    bad++;
            }
            if (frame == 2 && set("DLSSG.MinRelativeLinearDepthObjectSeparation", SLNGX_NUMBER_FLOAT, 0, 4) != VK_SUCCESS)
                bad++;
            if (frame == 4 && set(lite, SLNGX_NUMBER_NONE, 1, 0) != VK_SUCCESS)
                bad++;
        }
        if (frame == 0)
            SL(slAllocateResources((sl::CommandBuffer*)cmd, sl::kFeatureDLSS_G, viewport));
        if (refusals && frame == 0)
        {
            const sl::BaseStructure* inputs[] = {&viewport, &badOutTag};
            if (refusals > 1)
            {
                // a failure of another kind first: the refusals after it
                // must still be logged from the first
                const sl::BaseStructure* noOutput[] = {&viewport};
                if (slEvaluateFeature(sl::kFeatureDLSS_G, *token, noOutput, 1, (sl::CommandBuffer*)cmd) !=
                    sl::Result::eErrorMissingInputParameter)
                    bad++;
            }
            for (int i = 0; i < refusals; i++)
            {
                sl::Result r = slEvaluateFeature(sl::kFeatureDLSS_G, *token, inputs, 2, (sl::CommandBuffer*)cmd);
                if (i == 0)
                    std::printf("evaluate past the output: %d (eErrorComputeFailed is %d)\n", (int)r,
                        (int)sl::Result::eErrorComputeFailed);
                if (r != sl::Result::eErrorComputeFailed)
                    bad++;
                if (r == sl::Result::eOk)
                {
                    // NGX took the region past the image: never run it
                    VK(vkEndCommandBuffer(cmd));
                    VK(vkResetCommandBuffer(cmd, 0));
                    return 1;
                }
            }
        }
        else
        {
            const sl::BaseStructure* inputs[] = {&viewport, &outTag};
            SL(slEvaluateFeature(sl::kFeatureDLSS_G, *token, inputs, 2, (sl::CommandBuffer*)cmd));
        }
        submit();
    }

    VK(vkBeginCommandBuffer(cmd, &begin));
    barrier(cmd, output, C, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    VkBufferImageCopy copy{};
    copy.imageSubresource = {C, 0, 0, 1};
    copy.imageExtent = {w, h, 1};
    vkCmdCopyImageToBuffer(cmd, output.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback, 1, &copy);
    submit();

    uint8_t* px = nullptr;
    VK(vkMapMemory(dev, readbackMem, 0, VK_WHOLE_SIZE, 0, (void**)&px));
    const uint32_t samples[][2] = {{w / 2, h / 2}, {10, 10}, {w - 10, h - 10}, {w / 3, 2 * h / 3}};
    for (auto& s : samples)
    {
        const uint8_t* p = px + ((size_t)s[1] * w + s[0]) * 4;
        float r = p[0] / 255.0f, g = p[1] / 255.0f, b = p[2] / 255.0f;
        std::printf("pixel %u,%u: %.3f %.3f %.3f\n", s[0], s[1], r, g, b);
        if (std::fabs(r - want[0]) > 0.05f || std::fabs(g - want[1]) > 0.05f || std::fabs(b - want[2]) > 0.05f)
            bad++;
    }
    vkUnmapMemory(dev, readbackMem);
    if (refusals)
    {
        // the refused evaluate's feature is the one the next evaluates use;
        // the refusals are logged at the first and once in 600 in a row, and
        // the success after them once
        const int wantLines = (refusals - 1) / 600 + 1;
        const int wantMissing = refusals > 1 ? 1 : 0;
        std::printf("features made: %d, first frames: %d, failure lines: %d of %d refusals (want %d), missing-input "
                    "lines: %d (want %d), works again: %d\n",
            fgMade, fgFirst, fgFailLines, refusals, wantLines, fgMissing, wantMissing, fgAgain);
        if (fgMade != 1 || fgFirst != 1 || fgFailLines != wantLines || fgMissing != wantMissing || fgAgain != 1)
            bad++;
        // the success line counts every failure, the missing output's too
        const int failures = refusals + wantMissing;
        char wantAgain[64];
        if (failures > 1)
            std::snprintf(wantAgain, sizeof wantAgain, "after %d failures in a row", failures);
        else
            std::snprintf(wantAgain, sizeof wantAgain, "after a failure");
        if (!std::strstr(fgAgainLine, wantAgain))
            bad++;
        // the second line is the 601st refusal's, with its count
        if (refusals == 601 && fg601 != 1)
            bad++;
    }
    if (numbers)
    {
        std::printf("features made: %d (want 2), numbers that did not come through: %d (want 0)\n", fgMade, notReached);
        if (fgMade != 2 || notReached)
            bad++;
    }
    if (free)
        SL(slFreeResources(sl::kFeatureDLSS_G, viewport));
    return bad ? 1 : 0;
}

// Several generated frames: a textured picture that moves kPan pixels to the
// right each frame, with a bright square whose place tells where a generated
// frame has it.
static int generatedFrames(VkQueue queue, uint32_t family)
{
    std::printf("--- Multi Frame Generation\n");
    SlngxMultiFrame multi{SLNGX_MULTI_VERSION, 0};
    VK(slngxGetMultiFrame(&multi));
    const uint32_t most = multi.maxGenerated;
    std::printf("generated frames at most: %u\n", most);
    if (!most)
        return 2;
    int bad = 0;
    auto check = [&](bool ok, const char* what) {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
        bad += !ok;
    };
    const uint32_t view = 11;
    check(slngxSetGeneratedFrame(view, 0, 1) != VK_SUCCESS && slngxSetGeneratedFrame(view, 2, 1) != VK_SUCCESS &&
            slngxSetGeneratedFrame(view, 1, most + 1) != VK_SUCCESS,
        "no index 0, none above the count, no count above the card's");
    SlngxMultiFrame other{SLNGX_MULTI_VERSION + 1, 0};
    check(slngxGetMultiFrame(&other) != VK_SUCCESS && slngxGetMultiFrame(nullptr) != VK_SUCCESS,
        "another version is refused");

    const uint32_t w = 1920, h = 1080, kPan = 48, kSquare = 200;
    const VkImageAspectFlags C = VK_IMAGE_ASPECT_COLOR_BIT, D = VK_IMAGE_ASPECT_DEPTH_BIT;
    const VkImageUsageFlags in = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    Image picture = makeImage(w, h, VK_FORMAT_R8G8B8A8_UNORM, in, C);
    Image depth = makeImage(w, h, VK_FORMAT_D32_SFLOAT, in, D);
    Image motion = makeImage(w, h, VK_FORMAT_R16G16_SFLOAT, in, C);
    Image output = makeImage(w, h, VK_FORMAT_R8G8B8A8_UNORM, in | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, C);

    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = (VkDeviceSize)w * h * 4;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer buffer;
    VK(vkCreateBuffer(dev, &bci, nullptr, &buffer));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, buffer, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex =
        memoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkDeviceMemory memory;
    VK(vkAllocateMemory(dev, &ai, nullptr, &memory));
    VK(vkBindBufferMemory(dev, buffer, memory, 0));
    uint8_t* px = nullptr;
    VK(vkMapMemory(dev, memory, 0, VK_WHOLE_SIZE, 0, (void**)&px));

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = family;
    VkCommandPool pool;
    VK(vkCreateCommandPool(dev, &pci, nullptr, &pool));
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    VK(vkAllocateCommandBuffers(dev, &cai, &cmd));
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence;
    VK(vkCreateFence(dev, &fci, nullptr, &fence));
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    auto submit = [&] {
        VK(vkEndCommandBuffer(cmd));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VK(vkQueueSubmit(queue, 1, &si, fence));
        VK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 5000000000ull));
        VK(vkResetFences(dev, 1, &fence));
    };
    VkBufferImageCopy whole{};
    whole.imageSubresource = {C, 0, 0, 1};
    whole.imageExtent = {w, h, 1};
    const auto DST = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, SRC = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    const auto RO = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, GEN = VK_IMAGE_LAYOUT_GENERAL;

    VK(vkBeginCommandBuffer(cmd, &begin));
    barrier(cmd, motion, C, VK_IMAGE_LAYOUT_UNDEFINED, DST);
    // from this frame to the last one, in pixels
    VkClearColorValue back{{-(float)kPan, 0, 0, 0}};
    VkImageSubresourceRange crange{C, 0, 1, 0, 1}, drange{D, 0, 1, 0, 1};
    vkCmdClearColorImage(cmd, motion.image, DST, &back, 1, &crange);
    barrier(cmd, motion, C, DST, RO);
    barrier(cmd, depth, D, VK_IMAGE_LAYOUT_UNDEFINED, DST);
    VkClearDepthStencilValue mid{0.5f, 0};
    vkCmdClearDepthStencilImage(cmd, depth.image, DST, &mid, 1, &drange);
    barrier(cmd, depth, D, DST, RO);
    barrier(cmd, picture, C, VK_IMAGE_LAYOUT_UNDEFINED, RO);
    barrier(cmd, output, C, VK_IMAGE_LAYOUT_UNDEFINED, GEN);
    submit();

    sl::Resource rPicture = resourceOf(picture, RO), rDepth = resourceOf(depth, RO), rMotion = resourceOf(motion, RO),
                 rOut = resourceOf(output, GEN);
    const auto L = sl::ResourceLifecycle::eValidUntilEvaluate;
    sl::Extent ext{0, 0, w, h}, tooBig{0, 0, 2 * w, 2 * h};
    sl::ResourceTag tags[] = {
        sl::ResourceTag(&rPicture, sl::kBufferTypeHUDLessColor, L, &ext),
        sl::ResourceTag(&rDepth, sl::kBufferTypeDepth, L, &ext),
        sl::ResourceTag(&rMotion, sl::kBufferTypeMotionVectors, L, &ext),
    };
    sl::ResourceTag outTag(&rOut, sl::kBufferTypeScalingOutputColor, L, &ext);
    sl::ResourceTag badOutTag(&rOut, sl::kBufferTypeScalingOutputColor, L, &tooBig);

    sl::Constants c{};
    sl::float4x4 identity;
    identity.setRow(0, {1, 0, 0, 0});
    identity.setRow(1, {0, 1, 0, 0});
    identity.setRow(2, {0, 0, 1, 0});
    identity.setRow(3, {0, 0, 0, 1});
    c.cameraViewToClip = c.clipToCameraView = c.clipToLensClip = c.clipToPrevClip = c.prevClipToClip = identity;
    c.jitterOffset = {0, 0};
    c.mvecScale = {1.0f / w, 1.0f / h};
    c.cameraPinholeOffset = {0, 0};
    c.cameraPos = {0, 0, 0};
    c.cameraUp = {0, 1, 0};
    c.cameraRight = {1, 0, 0};
    c.cameraFwd = {0, 0, -1};
    c.cameraNear = 0.1f;
    c.cameraFar = 1000.0f;
    c.cameraFOV = 1.0f;
    c.cameraAspectRatio = (float)w / h;
    c.depthInverted = sl::Boolean::eFalse;
    c.cameraMotionIncluded = sl::Boolean::eTrue;
    c.motionVectors3D = sl::Boolean::eFalse;
    c.orthographicProjection = sl::Boolean::eFalse;
    c.motionVectorsDilated = sl::Boolean::eFalse;
    c.motionVectorsJittered = sl::Boolean::eFalse;
    c.reset = sl::Boolean::eFalse;

    sl::ViewportHandle viewport(view);
    sl::FrameToken* token = nullptr;
    uint32_t rendered = 0;
    auto left = [&](uint32_t frame) { return 100.0 + (frame % 30) * kPan; };
    // the next rendered frame, drawn and tagged
    auto render = [&] {
        const uint32_t frame = rendered++, x0 = (uint32_t)left(frame), y0 = (h - kSquare) / 2;
        for (uint32_t y = 0; y < h; y++)
            for (uint32_t x = 0; x < w; x++)
            {
                const uint32_t u = x + 4096 - x0;
                const bool square = x >= x0 && x < x0 + kSquare && y >= y0 && y < y0 + kSquare;
                const uint8_t v = (uint8_t)(30 + ((u / 16 * 7 + y / 16 * 13) % 11) * 5);
                uint8_t* q = px + ((size_t)y * w + x) * 4;
                q[0] = square ? 250 : v;
                q[1] = v, q[2] = (uint8_t)(90 - v / 2), q[3] = 255;
            }
        VK(vkBeginCommandBuffer(cmd, &begin));
        barrier(cmd, picture, C, RO, DST);
        vkCmdCopyBufferToImage(cmd, buffer, picture.image, DST, 1, &whole);
        barrier(cmd, picture, C, DST, RO);
        submit();
        SL(slGetNewFrameToken(token, nullptr));
        SL(slSetConstants(c, *token, viewport));
        VK(vkBeginCommandBuffer(cmd, &begin));
        SL(slSetTagForFrame(*token, viewport, tags, 3, (sl::CommandBuffer*)cmd));
        submit();
    };
    auto evaluate = [&](sl::ResourceTag& out) {
        const sl::BaseStructure* inputs[] = {&viewport, &out};
        VK(vkBeginCommandBuffer(cmd, &begin));
        const sl::Result r = slEvaluateFeature(sl::kFeatureDLSS_G, *token, inputs, 2, (sl::CommandBuffer*)cmd);
        submit();
        return r;
    };
    // where the square stands in the output, by its middle row's red
    auto square = [&] {
        VK(vkBeginCommandBuffer(cmd, &begin));
        barrier(cmd, output, C, GEN, SRC);
        vkCmdCopyImageToBuffer(cmd, output.image, SRC, buffer, 1, &whole);
        barrier(cmd, output, C, SRC, GEN);
        submit();
        double sum = 0, at = 0;
        for (uint32_t y = h / 2 - 40; y < h / 2 + 40; y++)
            for (uint32_t x = 0; x < w; x++)
                if (const uint8_t r = px[((size_t)y * w + x) * 4]; r > 165)
                    sum += r, at += (double)r * x;
        return sum > 0 ? at / sum - (kSquare - 1) / 2.0 : -1e9;
    };
    // the generated frames of the rendered frame under way, each where it
    // should be: `from` the last rendered frame or this one (a history
    // started again gives this one)
    auto makes = [&](uint32_t count, bool again, const char* what) {
        double worst = 0;
        bool made = true;
        const double now = left(rendered - 1), was = again ? now : left(rendered - 2);
        for (uint32_t i = 1; i <= count; i++)
        {
            if (count > 1)
                VK(slngxSetGeneratedFrame(view, i, count));
            made = made && evaluate(outTag) == sl::Result::eOk;
            worst = std::max(worst, std::fabs(square() - (was + (now - was) * i / (count + 1))));
        }
        char line[160];
        std::snprintf(line, sizeof line, "%s: %u generated, at most %.2f pixels from their place", what, count, worst);
        check(made && worst <= 1.0, line);
    };

    render();
    makes(1, true, "the first frame");
    for (uint32_t round = 0; round < 2; round++)
        for (uint32_t count = 1; count <= most; count++)
        {
            render();
            makes(round ? most + 1 - count : count, false, round ? "the count going down" : "the count going up");
        }
    if (most > 1)
    {
        const auto invalid = sl::Result::eErrorInvalidParameter;
        render();
        VK(slngxSetGeneratedFrame(view, 1, most));
        SL(evaluate(outTag));
        render();
        makes(most, false, "after a frame with the first of its generated ones alone");
        render();
        VK(slngxSetGeneratedFrame(view, 2, 2));
        check(evaluate(outTag) == invalid, "the second without the first is refused");
        makes(2, false, "after it");
        render();
        VK(slngxSetGeneratedFrame(view, 1, 2));
        SL(evaluate(outTag));
        // the second never asked for
        render();
        makes(2, false, "after a frame whose second was not made");
        render();
        makes(2, false, "the frame after");
        render();
        VK(slngxSetGeneratedFrame(view, 1, 2));
        SL(evaluate(outTag));
        VK(slngxSetGeneratedFrame(view, 2, 2));
        check(evaluate(badOutTag) == sl::Result::eErrorComputeFailed, "a second NGX refuses says so");
        VK(slngxSetGeneratedFrame(view, 2, 2));
        check(evaluate(outTag) == invalid, "and is not made after that");
        render();
        makes(1, false, "after a refused second");
        render();
        makes(most, false, "the frame after");
    }
    check(fgMade == 1, "one feature made for all of it");
    SL(slFreeResources(sl::kFeatureDLSS_G, viewport));
    return bad ? 1 : 0;
}

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::fprintf(stderr, "usage: %s <model folder> [rr|rr-guides|both|abandon|fg|fg-multi|fg-abandon|fg-evaluate-fails|fg-fails-run|optimal-refused|exposure|auto-exposure|late-exposure|late-submit|rr-inputs|dlss-bias|fg-numbers]\n", argv[0]);
        return 1;
    }
    std::vector<sl::Feature> features = {sl::kFeatureDLSS};
    const bool rrGuides = argc > 2 && std::strcmp(argv[2], "rr-guides") == 0;
    const bool rrInputs = argc > 2 && std::strcmp(argv[2], "rr-inputs") == 0;
    const bool further = rrInputs || (argc > 2 && std::strcmp(argv[2], "dlss-bias") == 0);
    if (rrGuides || rrInputs || (argc > 2 && std::strcmp(argv[2], "rr") == 0))
        features = {sl::kFeatureDLSS_RR};
    else if (argc > 2 && std::strcmp(argv[2], "both") == 0)
        features = {sl::kFeatureDLSS_RR, sl::kFeatureDLSS};
    const bool fgAbandon = argc > 2 && std::strcmp(argv[2], "fg-abandon") == 0;
    const bool fgFails = argc > 2 && std::strcmp(argv[2], "fg-evaluate-fails") == 0;
    const bool fgFailsRun = argc > 2 && std::strcmp(argv[2], "fg-fails-run") == 0;
    const bool optimalRefused = argc > 2 && std::strcmp(argv[2], "optimal-refused") == 0;
    const bool fgMulti = argc > 2 && std::strcmp(argv[2], "fg-multi") == 0;
    const bool fgNumbers = argc > 2 && std::strcmp(argv[2], "fg-numbers") == 0;
    const bool fg = fgNumbers || fgAbandon || fgMulti || fgFails || fgFailsRun || (argc > 2 && std::strcmp(argv[2], "fg") == 0);
    if (fg)
        features = {sl::kFeatureDLSS_G};
    const bool exposure = argc > 2 && std::strcmp(argv[2], "exposure") == 0;
    const bool autoExposure = argc > 2 && std::strcmp(argv[2], "auto-exposure") == 0;
    const bool allocateFirst = exposure || autoExposure;
    const bool lateExposure = argc > 2 && std::strcmp(argv[2], "late-exposure") == 0;
    const bool lateSubmit = argc > 2 && std::strcmp(argv[2], "late-submit") == 0;
    const bool abandon = argc > 2 && std::strcmp(argv[2], "abandon") == 0;
    if (abandon)
        features = {sl::kFeatureDLSS, sl::kFeatureDLSS};
    auto addAll = [](std::vector<const char*>& to, const char* const* names, uint32_t n) {
        for (uint32_t i = 0; i < n; i++)
        {
            bool have = false;
            for (auto t : to)
                have = have || std::strcmp(t, names[i]) == 0;
            if (!have)
                to.push_back(strdup(names[i]));
        }
    };
    std::string folder = argv[1];
    std::wstring wfolder(folder.begin(), folder.end());
    const wchar_t* paths[] = {wfolder.c_str()};

    sl::Preferences pref{};
    pref.logLevel = sl::LogLevel::eVerbose;
    pref.logMessageCallback = logMessage;
    pref.pathsToPlugins = paths;
    pref.numPathsToPlugins = 1;
    pref.pathToLogsAndData = L"/tmp";
    pref.flags = sl::PreferenceFlags::eUseManualHooking;
    pref.engine = sl::EngineType::eCustom;
    pref.engineVersion = "1.0";
    pref.projectId = "a0f57b54-1daf-4934-90ae-c4035c19df04";
    pref.renderAPI = sl::RenderAPI::eVulkan;
    SL(slInit(pref, sl::kSDKVersion));

    // the instance, with what the feature names
    sl::FeatureRequirements req{};
    std::vector<const char*> instExts;
    for (auto f : features)
    {
        SL(slGetFeatureRequirements(f, req));
        addAll(instExts, req.vkInstanceExtensions, req.vkNumInstanceExtensions);
    }
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = (uint32_t)instExts.size();
    ici.ppEnabledExtensionNames = instExts.data();
    VkInstance instance;
    VK(vkCreateInstance(&ici, nullptr, &instance));

    uint32_t n = 0;
    vkEnumeratePhysicalDevices(instance, &n, nullptr);
    std::vector<VkPhysicalDevice> pds(n);
    vkEnumeratePhysicalDevices(instance, &n, pds.data());
    pd = VK_NULL_HANDLE;
    for (auto p : pds)
    {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(p, &props);
        if (props.vendorID == 0x10de)
        {
            pd = p;
            std::printf("device: %s\n", props.deviceName);
            break;
        }
    }
    if (!pd)
    {
        std::fprintf(stderr, "no NVIDIA device\n");
        return 2;
    }

    // the device, with what NGX names for it
    sl::VulkanInfo vk{};
    vk.instance = instance;
    vk.physicalDevice = pd;
    SL(slSetVulkanInfo(vk));
    std::vector<const char*> devExts;
    for (auto f : features)
    {
        SL(slGetFeatureRequirements(f, req));
        addAll(devExts, req.vkDeviceExtensions, req.vkNumDeviceExtensions);
    }
    for (auto e : devExts)
        std::printf("device extension: %s\n", e);
    uint32_t qfCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qfCount, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qfCount);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qfCount, qfs.data());
    uint32_t family = 0;
    while (family < qfCount && !(qfs[family].queueFlags & VK_QUEUE_GRAPHICS_BIT))
        family++;
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.timelineSemaphore = VK_TRUE;
    f12.descriptorIndexing = VK_TRUE;
    f12.bufferDeviceAddress = VK_TRUE;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f12;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = (uint32_t)devExts.size();
    dci.ppEnabledExtensionNames = devExts.data();
    VK(vkCreateDevice(pd, &dci, nullptr, &dev));
    VkQueue queue;
    vkGetDeviceQueue(dev, family, 0, &queue);
    vk.device = dev;
    vk.graphicsQueueFamily = family;
    SL(slSetVulkanInfo(vk));

    if (optimalRefused)
    {
        // refused, answered, refused, answered from the cache, refused
        const uint32_t sizes[][2] = {{100000, 100000}, {1920, 1080}, {100000, 100000}, {1920, 1080}, {100000, 100000}};
        int refused = 0;
        for (const auto& size : sizes)
        {
            sl::DLSSOptions o{};
            o.mode = sl::DLSSMode::eMaxQuality;
            o.outputWidth = size[0];
            o.outputHeight = size[1];
            sl::DLSSOptimalSettings st{};
            const sl::Result r = slDLSSGetOptimalSettings(o, st);
            std::printf("%ux%u: %d, render %ux%u\n", size[0], size[1], (int)r, st.optimalRenderWidth,
                st.optimalRenderHeight);
            if (size[0] == 100000 && r != sl::Result::eOk)
                refused++;
            if (size[0] != 100000 && r != sl::Result::eOk)
            {
                std::puts("not supported");
                return 2;
            }
        }
        SL(slShutdown());
        std::printf("refused: %d (want 3), failure lines: %d (want 3), works again: %d (want 2)\n", refused,
            optimalFailLines, optimalAgain);
        const bool ok = refused == 3 && optimalFailLines == 3 && optimalAgain == 2;
        std::puts(ok ? "PASS" : "FAIL: a refusal after a success was not logged, or a success after a refusal not once");
        return ok ? 0 : 1;
    }

    if (fg)
    {
        if (fgMulti)
        {
            const int r = generatedFrames(queue, family);
            SL(slShutdown());
            std::puts(r == 0 ? "PASS" : r == 2 ? "not supported" : "FAIL: see above");
            return r;
        }
        int r = frameGeneration(queue, family, !fgAbandon, fgFails ? 1 : fgFailsRun ? 601 : 0, fgNumbers);
        if (fgAbandon && r == 0)
        {
            // the first device is kept, its feature left on it, and a
            // second one takes over
            VK(vkCreateDevice(pd, &dci, nullptr, &dev));
            vkGetDeviceQueue(dev, family, 0, &queue);
            vk.device = dev;
            SL(slSetVulkanInfo(vk));
            std::printf("--- second device\n");
            r = frameGeneration(queue, family);
        }
        SL(slShutdown());
        const char* fail = fgFailsRun ? "FAIL: the refusals were not logged twice, or the success after them "
                                        "not once, or the generated frame is not the input\n"
                           : fgFails ? "FAIL: the refused evaluate did not say eErrorComputeFailed, or the generated "
                                     "frame is not the input\n"
                           : fgNumbers ? "FAIL: a number was not taken, or one of NGX's own was, or the generated frame "
                                       "is not the input\n"
                                   : "FAIL: the generated frame is not the input\n";
        std::fputs(r == 0 ? "PASS\n" : r == 2 ? "not supported\n" : fail, stdout);
        return r;
    }

    int bad = 0;
    size_t run = 0;
    for (const sl::Feature feature : features)
    {
    if (abandon && run++ == 1)
    {
        // the first device is kept (never destroyed: NGX holds objects on
        // it) and a second one takes over
        VK(vkCreateDevice(pd, &dci, nullptr, &dev));
        vkGetDeviceQueue(dev, family, 0, &queue);
        vk.device = dev;
        SL(slSetVulkanInfo(vk));
        std::printf("--- second device\n");
    }
    const bool rr = feature == sl::kFeatureDLSS_RR;
    std::printf("--- %s\n", rr ? "Ray Reconstruction" : "DLSS");
    upscalerMade = 0;
    sl::AdapterInfo adapter{};
    adapter.vkPhysicalDevice = pd;
    sl::Result supported = slIsFeatureSupported(feature, adapter);
    std::printf("supported: %d\n", (int)supported);
    if (supported != sl::Result::eOk)
    {
        slShutdown();
        return 2;
    }

    const uint32_t outW = 1920, outH = 1080;
    sl::ViewportHandle viewport(7);
    uint32_t renderW, renderH;
    if (rr)
    {
        sl::DLSSDOptions o{};
        o.mode = sl::DLSSMode::eMaxQuality;
        o.outputWidth = outW;
        o.outputHeight = outH;
        o.colorBuffersHDR = sl::Boolean::eTrue;
        o.normalRoughnessMode = sl::DLSSDNormalRoughnessMode::ePacked;
        sl::DLSSDOptimalSettings s{};
        SL(slDLSSDGetOptimalSettings(o, s));
        SL(slDLSSDSetOptions(viewport, o));
        renderW = s.optimalRenderWidth;
        renderH = s.optimalRenderHeight;
    }
    else
    {
        sl::DLSSOptions o{};
        o.mode = sl::DLSSMode::eMaxQuality;
        o.outputWidth = outW;
        o.outputHeight = outH;
        o.colorBuffersHDR = sl::Boolean::eTrue;
        sl::DLSSOptimalSettings s{};
        SL(slDLSSGetOptimalSettings(o, s));
        SL(slDLSSSetOptions(viewport, o));
        renderW = s.optimalRenderWidth;
        renderH = s.optimalRenderHeight;
    }
    std::printf("render %ux%u -> %ux%u\n", renderW, renderH, outW, outH);

    const VkImageUsageFlags in = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    Image color = makeImage(renderW, renderH, VK_FORMAT_R16G16B16A16_SFLOAT, in, VK_IMAGE_ASPECT_COLOR_BIT);
    Image depth = makeImage(renderW, renderH, VK_FORMAT_D32_SFLOAT, in, VK_IMAGE_ASPECT_DEPTH_BIT);
    Image motion = makeImage(renderW, renderH, VK_FORMAT_R16G16_SFLOAT, in, VK_IMAGE_ASPECT_COLOR_BIT);
    Image albedo = makeImage(renderW, renderH, VK_FORMAT_R8G8B8A8_UNORM, in, VK_IMAGE_ASPECT_COLOR_BIT);
    Image specular = makeImage(renderW, renderH, VK_FORMAT_R8G8B8A8_UNORM, in, VK_IMAGE_ASPECT_COLOR_BIT);
    Image normals = makeImage(renderW, renderH, VK_FORMAT_R16G16B16A16_SFLOAT, in, VK_IMAGE_ASPECT_COLOR_BIT);
    Image hitDistance = makeImage(renderW, renderH, VK_FORMAT_R16_SFLOAT, in, VK_IMAGE_ASPECT_COLOR_BIT);
    Image responsivity = makeImage(renderW, renderH, VK_FORMAT_R16_SFLOAT, in, VK_IMAGE_ASPECT_COLOR_BIT);
    // nothing in any mask, no layer, and the colour itself where a "before" is wanted
    Image none = makeImage(renderW, renderH, VK_FORMAT_R16_SFLOAT, in, VK_IMAGE_ASPECT_COLOR_BIT);
    Image noLayer = makeImage(renderW, renderH, VK_FORMAT_R16G16B16A16_SFLOAT, in, VK_IMAGE_ASPECT_COLOR_BIT);
    Image exposureImage = makeImage(1, 1, VK_FORMAT_R32_SFLOAT, in, VK_IMAGE_ASPECT_COLOR_BIT);
    Image output = makeImage(outW, outH, VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT);

    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = (VkDeviceSize)outW * outH * 8;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer readback;
    VK(vkCreateBuffer(dev, &bci, nullptr, &readback));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, readback, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex =
        memoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkDeviceMemory readbackMem;
    VK(vkAllocateMemory(dev, &ai, nullptr, &readbackMem));
    VK(vkBindBufferMemory(dev, readback, readbackMem, 0));

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = family;
    VkCommandPool pool;
    VK(vkCreateCommandPool(dev, &pci, nullptr, &pool));
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    VK(vkAllocateCommandBuffers(dev, &cai, &cmd));
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence;
    VK(vkCreateFence(dev, &fci, nullptr, &fence));
    auto submit = [&] {
        VK(vkEndCommandBuffer(cmd));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VK(vkQueueSubmit(queue, 1, &si, fence));
        VK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 5000000000ull));
        VK(vkResetFences(dev, 1, &fence));
    };
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};

    // inputs: a flat colour, far depth, no motion; output cleared to zero
    const float want[3] = {0.25f, 0.5f, 0.75f};
    VK(vkBeginCommandBuffer(cmd, &begin));
    const VkImageAspectFlags C = VK_IMAGE_ASPECT_COLOR_BIT;
    auto clear = [&](Image& im, VkClearColorValue v) {
        barrier(cmd, im, C, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkImageSubresourceRange range{C, 0, 1, 0, 1};
        vkCmdClearColorImage(cmd, im.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &v, 1, &range);
    };
    clear(color, {{want[0], want[1], want[2], 1.0f}});
    clear(motion, {{0, 0, 0, 0}});
    clear(albedo, {{1, 1, 1, 1}});
    clear(specular, {{0.04f, 0.04f, 0.04f, 1}});
    clear(normals, {{0, 0, 1, 0.5f}});
    clear(hitDistance, {{10, 0, 0, 0}});
    clear(responsivity, {{1, 0, 0, 0}});
    clear(exposureImage, {{1, 0, 0, 0}});
    clear(none, {{0, 0, 0, 0}});
    clear(noLayer, {{0, 0, 0, 0}});
    clear(output, {{0, 0, 0, 0}});
    barrier(cmd, depth, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkClearDepthStencilValue far{1.0f, 0};
    VkImageSubresourceRange drange{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    vkCmdClearDepthStencilImage(cmd, depth.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &far, 1, &drange);
    for (Image* im : {&color, &motion, &albedo, &specular, &normals, &hitDistance, &responsivity, &exposureImage, &none, &noLayer})
        barrier(cmd, *im, C, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    barrier(cmd, depth, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    barrier(cmd, output, C, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
    submit();

    const auto RO = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    sl::Resource rColor = resourceOf(color, RO), rDepth = resourceOf(depth, RO), rMotion = resourceOf(motion, RO),
                 rOut = resourceOf(output, VK_IMAGE_LAYOUT_GENERAL), rAlbedo = resourceOf(albedo, RO),
                 rSpec = resourceOf(specular, RO), rNormals = resourceOf(normals, RO),
                 rHit = resourceOf(hitDistance, RO), rResponsivity = resourceOf(responsivity, RO),
                 rExposure = resourceOf(exposureImage, RO), rNone = resourceOf(none, RO), rNoLayer = resourceOf(noLayer, RO);
    const auto L = sl::ResourceLifecycle::eValidUntilEvaluate;
    sl::Extent inExt{0, 0, renderW, renderH}, outExt{0, 0, outW, outH};
    std::vector<sl::ResourceTag> tags = {
        sl::ResourceTag(&rColor, sl::kBufferTypeScalingInputColor, L, &inExt),
        sl::ResourceTag(&rDepth, sl::kBufferTypeDepth, L, &inExt),
        sl::ResourceTag(&rMotion, sl::kBufferTypeMotionVectors, L, &inExt),
        sl::ResourceTag(&rOut, sl::kBufferTypeScalingOutputColor, L, &outExt),
    };
    sl::Extent oneExt{0, 0, 1, 1};
    if (exposure)
        tags.push_back(sl::ResourceTag(&rExposure, sl::kBufferTypeExposure, L, &oneExt));
    if (rr)
    {
        tags.push_back(sl::ResourceTag(&rAlbedo, sl::kBufferTypeAlbedo, L, &inExt));
        tags.push_back(sl::ResourceTag(&rSpec, sl::kBufferTypeSpecularAlbedo, L, &inExt));
        tags.push_back(sl::ResourceTag(&rNormals, sl::kBufferTypeNormalRoughness, L, &inExt));
    }
    if (rrGuides)
    {
        // last, so that they can be dropped halfway
        tags.push_back(sl::ResourceTag(&rHit, sl::kBufferTypeSpecularHitDistance, L, &inExt));
        tags.push_back(sl::ResourceTag(&rResponsivity, sl::kBufferTypeResponsivityMask, L, &inExt));
    }
    const size_t plainTags = tags.size();
    if (further)
        tags.push_back(sl::ResourceTag(&rNone, sl::kBufferTypeBiasCurrentColorHint, L, &inExt));
    if (rrInputs)
    {
        for (auto type : {sl::kBufferTypeTransparencyLayer, sl::kBufferTypeTransparencyLayerOpacity,
                 sl::kBufferTypeScreenSpaceSubsurfaceScatteringGuide})
            tags.push_back(sl::ResourceTag(&rNoLayer, type, L, &inExt));
        for (auto type : {sl::kBufferTypeColorBeforeTransparency,
                 sl::kBufferTypeColorBeforeScreenSpaceSubsurfaceScattering,
                 sl::kBufferTypeColorAfterScreenSpaceSubsurfaceScattering})
            tags.push_back(sl::ResourceTag(&rColor, type, L, &inExt));
        for (auto type : {sl::kBufferTypeDepthOfFieldGuide, sl::kBufferTypeDisocclusionMask, sl::kBufferTypeParticleHint,
                 sl::kBufferTypeAnimatedTextureHint})
            tags.push_back(sl::ResourceTag(&rNone, type, L, &inExt));
        tags.push_back(sl::ResourceTag(&rMotion, sl::kBufferTypeSpecularMotionVectors, L, &inExt));
    }

    sl::Constants c{};
    sl::float4x4 identity;
    identity.setRow(0, {1, 0, 0, 0});
    identity.setRow(1, {0, 1, 0, 0});
    identity.setRow(2, {0, 0, 1, 0});
    identity.setRow(3, {0, 0, 0, 1});
    c.cameraViewToClip = c.clipToCameraView = c.clipToLensClip = c.clipToPrevClip = c.prevClipToClip = identity;
    c.jitterOffset = {0, 0};
    c.mvecScale = {1, 1};
    c.cameraPinholeOffset = {0, 0};
    c.cameraPos = {0, 0, 0};
    c.cameraUp = {0, 1, 0};
    c.cameraRight = {1, 0, 0};
    c.cameraFwd = {0, 0, -1};
    c.cameraNear = 0.1f;
    c.cameraFar = 1000.0f;
    c.cameraFOV = 1.0f;
    c.cameraAspectRatio = (float)outW / outH;
    c.depthInverted = sl::Boolean::eFalse;
    c.cameraMotionIncluded = sl::Boolean::eTrue;
    c.motionVectors3D = sl::Boolean::eFalse;
    c.orthographicProjection = sl::Boolean::eFalse;
    c.motionVectorsDilated = sl::Boolean::eFalse;
    c.motionVectorsJittered = sl::Boolean::eFalse;
    if (rr)
    {
        sl::DLSSDOptions o{};
        o.mode = sl::DLSSMode::eMaxQuality;
        o.outputWidth = outW;
        o.outputHeight = outH;
        o.colorBuffersHDR = sl::Boolean::eTrue;
        o.normalRoughnessMode = sl::DLSSDNormalRoughnessMode::ePacked;
        o.worldToCameraView = o.cameraViewToWorld = identity;
        SL(slDLSSDSetOptions(viewport, o));
    }

    for (uint32_t frame = 0; frame < 8; frame++)
    {
        if (frame == 4)
        {
            // Performance: a smaller render size inside the same images, so
            // the evaluate itself has to make a new feature
            uint32_t w, h;
            if (rr)
            {
                sl::DLSSDOptions o{};
                o.mode = sl::DLSSMode::eMaxPerformance;
                o.outputWidth = outW;
                o.outputHeight = outH;
                o.colorBuffersHDR = sl::Boolean::eTrue;
                o.normalRoughnessMode = sl::DLSSDNormalRoughnessMode::ePacked;
                o.worldToCameraView = o.cameraViewToWorld = identity;
                sl::DLSSDOptimalSettings st{};
                SL(slDLSSDGetOptimalSettings(o, st));
                SL(slDLSSDSetOptions(viewport, o));
                w = st.optimalRenderWidth;
                h = st.optimalRenderHeight;
            }
            else
            {
                sl::DLSSOptions o{};
                o.mode = sl::DLSSMode::eMaxPerformance;
                o.outputWidth = outW;
                o.outputHeight = outH;
                o.colorBuffersHDR = sl::Boolean::eTrue;
                sl::DLSSOptimalSettings st{};
                SL(slDLSSGetOptimalSettings(o, st));
                SL(slDLSSSetOptions(viewport, o));
                w = st.optimalRenderWidth;
                h = st.optimalRenderHeight;
            }
            std::printf("performance: render %ux%u\n", w, h);
            if (rrGuides)
                tags.resize(tags.size() - 2);
            if (further)
                tags.resize(plainTags);
            inExt = {0, 0, w, h};
            for (auto& t : tags)
                if (t.type != sl::kBufferTypeScalingOutputColor && t.type != sl::kBufferTypeExposure)
                    t.extent = inExt;
            if (lateExposure)
                tags.push_back(sl::ResourceTag(&rExposure, sl::kBufferTypeExposure, L, &oneExt));
        }
        sl::FrameToken* token = nullptr;
        SL(slGetNewFrameToken(token, nullptr));
        if (lateSubmit && frame == 5)
        {
            std::printf("released once the GPU was done: %d (want 1)\n", replacedReleased);
            if (replacedReleased != 1)
                bad++;
        }
        c.reset = frame == 0 ? sl::Boolean::eTrue : sl::Boolean::eFalse;
        SL(slSetConstants(c, *token, viewport));
        VK(vkBeginCommandBuffer(cmd, &begin));
        if (frame == 4)
        {
            // so only the new feature's evaluates can put the colour back
            barrier(cmd, output, C, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            VkClearColorValue zero{{0, 0, 0, 0}};
            VkImageSubresourceRange range{C, 0, 1, 0, 1};
            vkCmdClearColorImage(cmd, output.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &range);
            barrier(cmd, output, C, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
        }
        // Aurora Viewer allocates before the frame's tags, others after
        if (allocateFirst)
            SL(slAllocateResources((sl::CommandBuffer*)cmd, feature, viewport));
        SL(slSetTagForFrame(*token, viewport, tags.data(), (uint32_t)tags.size(), (sl::CommandBuffer*)cmd));
        if ((frame == 0 || lateExposure) && !allocateFirst)
            SL(slAllocateResources((sl::CommandBuffer*)cmd, feature, viewport));
        const sl::BaseStructure* inputs[] = {&viewport};
        SL(slEvaluateFeature(feature, *token, inputs, 1, (sl::CommandBuffer*)cmd));
        if (lateSubmit && frame == 4)
        {
            for (int i = 0; i < 10; i++)
                SL(slGetNewFrameToken(token, nullptr));
            std::printf("released before the submit: %d (want 0)\n", replacedReleased);
            if (replacedReleased != 0)
                bad++;
        }
        submit();
    }

    VK(vkBeginCommandBuffer(cmd, &begin));
    barrier(cmd, output, C, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    VkBufferImageCopy copy{};
    copy.imageSubresource = {C, 0, 0, 1};
    copy.imageExtent = {outW, outH, 1};
    vkCmdCopyImageToBuffer(cmd, output.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback, 1, &copy);
    submit();

    uint64_t vram = 0;
    if (rr)
    {
        sl::DLSSDState st{};
        SL(slDLSSDGetState(viewport, st));
        vram = st.estimatedVRAMUsageInBytes;
    }
    else
    {
        sl::DLSSState st{};
        SL(slDLSSGetState(viewport, st));
        vram = st.estimatedVRAMUsageInBytes;
    }
    std::printf("estimated VRAM: %llu bytes\n", (unsigned long long)vram);
    // Quality, then Performance: a feature made again for the same shape
    // (the allocation's, remade at the first evaluate) would be a third
    const int wantMade = autoExposure ? 3 : 2;
    std::printf("features made: %d (want %d)\n", upscalerMade, wantMade);
    if (upscalerMade != wantMade)
        bad++;
    if (rrGuides)
    {
        std::printf("optional guides named: %d, then not: %d (want 1, 1)\n", guidesOn, guidesOff);
        if (guidesOn != 1 || guidesOff != 1)
            bad++;
    }

    if (further)
    {
        std::printf("further inputs named: %d, then none: %d (want 1, 1)\n", inputsOn, inputsOff);
        if (inputsOn != 1 || inputsOff != 1)
            bad++;
    }

    uint16_t* px = nullptr;
    VK(vkMapMemory(dev, readbackMem, 0, VK_WHOLE_SIZE, 0, (void**)&px));
    const uint32_t samples[][2] = {{outW / 2, outH / 2}, {10, 10}, {outW - 10, outH - 10}, {outW / 3, 2 * outH / 3}};
    for (auto& s : samples)
    {
        const uint16_t* p = px + ((size_t)s[1] * outW + s[0]) * 4;
        float r = half(p[0]), g = half(p[1]), b = half(p[2]);
        std::printf("pixel %u,%u: %.3f %.3f %.3f\n", s[0], s[1], r, g, b);
        // Ray Reconstruction re-lights from the guides, so only DLSS is held to the input colour
        const float tol = rr ? 0.6f : 0.05f;
        if (std::fabs(r - want[0]) > tol || std::fabs(g - want[1]) > tol || std::fabs(b - want[2]) > tol ||
            (r == 0 && g == 0 && b == 0))
            bad++;
    }
    vkUnmapMemory(dev, readbackMem);

    if (!abandon || run == 2)
        SL(slFreeResources(feature, viewport));
    }
    SL(slShutdown());
    std::printf(bad ? "FAIL: output did not take the input colour, a feature was made again, or released at the wrong time\n" : "PASS\n");
    return bad ? 1 : 0;
}
