// What tests/present takes from Linux and SDL, for Windows: a window, and the
// test's own Vulkan functions put in front of the loader's for the library.
#pragma once
#define NOMINMAX
#define VK_USE_PLATFORM_WIN32_KHR
#include <windows.h>
#include <vulkan/vulkan.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

#define __attribute__(x)
#define RTLD_DEFAULT ((HMODULE)0)
#define RTLD_NEXT ((HMODULE)1)

inline void* dlsym(HMODULE where, const char* name)
{
    return (void*)GetProcAddress(GetModuleHandleW(where == RTLD_NEXT ? L"vulkan-1.dll" : L"sl_ngx.dll"), name);
}

// sl_ngx.dll's imports from vulkan-1.dll named here answer with ours: an
// executable's functions do not come before a DLL's by themselves on Windows.
inline int takeImport(const char* name, void* ours)
{
    auto* base = (uint8_t*)GetModuleHandleW(L"sl_ngx.dll");
    auto* nt = (IMAGE_NT_HEADERS*)(base + ((IMAGE_DOS_HEADER*)base)->e_lfanew);
    auto* d = (IMAGE_IMPORT_DESCRIPTOR*)(base +
        nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT].VirtualAddress);
    for (; d->Name; d++)
    {
        if (_stricmp((const char*)base + d->Name, "vulkan-1.dll"))
            continue;
        auto* names = (IMAGE_THUNK_DATA*)(base + d->OriginalFirstThunk);
        auto* calls = (IMAGE_THUNK_DATA*)(base + d->FirstThunk);
        for (; names->u1.AddressOfData; names++, calls++)
        {
            if (IMAGE_SNAP_BY_ORDINAL(names->u1.Ordinal) ||
                std::strcmp((const char*)((IMAGE_IMPORT_BY_NAME*)(base + names->u1.AddressOfData))->Name, name))
                continue;
            DWORD was;
            VirtualProtect(&calls->u1.Function, sizeof(void*), PAGE_READWRITE, &was);
            calls->u1.Function = (ULONGLONG)ours;
            VirtualProtect(&calls->u1.Function, sizeof(void*), was, &was);
            return 1;
        }
    }
    std::fprintf(stderr, "sl_ngx.dll does not import %s\n", name);
    return 0;
}

using Uint32 = uint32_t;
using SDL_Window = HWND__;
constexpr int SDL_INIT_VIDEO = 0, SDL_WINDOW_VULKAN = 0, SDL_WINDOW_RESIZABLE = 0;

inline bool SDL_Init(int)
{
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    WNDCLASSW c{};
    c.lpfnWndProc = DefWindowProcW;
    c.hInstance = GetModuleHandleW(nullptr);
    c.lpszClassName = L"sl-ngx-test";
    return RegisterClassW(&c) != 0;
}
inline const char* SDL_GetError()
{
    static char text[32];
    std::snprintf(text, sizeof text, "Windows error %lu", GetLastError());
    return text;
}
inline void SDL_PumpEvents()
{
    MSG m;
    while (PeekMessageW(&m, nullptr, 0, 0, PM_REMOVE))
        DispatchMessageW(&m);
}
inline void SDL_SetWindowSize(SDL_Window* w, int width, int height)
{
    RECT r{0, 0, width, height};
    AdjustWindowRect(&r, WS_OVERLAPPEDWINDOW, FALSE);
    SetWindowPos(w, nullptr, 0, 0, r.right - r.left, r.bottom - r.top, SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE);
}
inline SDL_Window* SDL_CreateWindow(const char* title, int width, int height, int)
{
    HWND w = CreateWindowExA(0, "sl-ngx-test", title, WS_OVERLAPPEDWINDOW, 60, 60, width, height, nullptr, nullptr,
        GetModuleHandleW(nullptr), nullptr);
    if (w)
    {
        SDL_SetWindowSize(w, width, height);
        ShowWindow(w, SW_SHOWNORMAL);
        SDL_PumpEvents();
    }
    return w;
}
inline const char* const* SDL_Vulkan_GetInstanceExtensions(Uint32* n)
{
    static const char* const names[] = {VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_WIN32_SURFACE_EXTENSION_NAME};
    *n = 2;
    return names;
}
inline bool SDL_Vulkan_CreateSurface(SDL_Window* w, VkInstance instance, const void*, VkSurfaceKHR* out)
{
    VkWin32SurfaceCreateInfoKHR ci{VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR};
    ci.hinstance = GetModuleHandleW(nullptr);
    ci.hwnd = w;
    return vkCreateWin32SurfaceKHR(instance, &ci, nullptr, out) == VK_SUCCESS;
}
inline void SDL_DestroyWindow(SDL_Window* w) { DestroyWindow(w); }
inline void SDL_Quit() {}
