// Vulkan layer: lets SAPIEN 2.2 create a device on lavapipe, which has no VK_KHR_external_semaphore_fd.
// The extension is taken out of vkCreateDevice, and export requests out of vkCreateSemaphore (they serve CUDA).
#include <stdlib.h>
#include <string.h>
#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.h>

#define EXPORT __attribute__((visibility("default")))
static PFN_vkGetInstanceProcAddr next_gipa;
static PFN_vkGetDeviceProcAddr next_gdpa;
static PFN_vkCreateSemaphore next_create_semaphore;

static VkInstance last_instance;

static VKAPI_ATTR VkResult VKAPI_CALL create_instance(const VkInstanceCreateInfo *info, const VkAllocationCallbacks *a,
                                                      VkInstance *out) {
  VkLayerInstanceCreateInfo *link = (VkLayerInstanceCreateInfo *)info->pNext;
  while (link && !(link->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO && link->function == VK_LAYER_LINK_INFO))
    link = (VkLayerInstanceCreateInfo *)link->pNext;
  if (!link) return VK_ERROR_INITIALIZATION_FAILED;
  next_gipa = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
  link->u.pLayerInfo = link->u.pLayerInfo->pNext;
  PFN_vkCreateInstance create = (PFN_vkCreateInstance)next_gipa(VK_NULL_HANDLE, "vkCreateInstance");
  VkResult r = create(info, a, out);
  if (r == VK_SUCCESS) last_instance = *out;
  return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL create_device(VkPhysicalDevice gpu, const VkDeviceCreateInfo *info,
                                                    const VkAllocationCallbacks *a, VkDevice *out) {
  VkLayerDeviceCreateInfo *link = (VkLayerDeviceCreateInfo *)info->pNext;
  while (link && !(link->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO && link->function == VK_LAYER_LINK_INFO))
    link = (VkLayerDeviceCreateInfo *)link->pNext;
  if (!link) return VK_ERROR_INITIALIZATION_FAILED;
  PFN_vkGetInstanceProcAddr gipa = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
  next_gdpa = link->u.pLayerInfo->pfnNextGetDeviceProcAddr;
  link->u.pLayerInfo = link->u.pLayerInfo->pNext;
  PFN_vkCreateDevice create = (PFN_vkCreateDevice)gipa(last_instance, "vkCreateDevice");
  VkDeviceCreateInfo copy = *info;
  const char **names = malloc(sizeof(char *) * (info->enabledExtensionCount + 1));
  if (!names) return VK_ERROR_OUT_OF_HOST_MEMORY;
  copy.enabledExtensionCount = 0;
  for (uint32_t i = 0; i < info->enabledExtensionCount; i++)
    if (strcmp(info->ppEnabledExtensionNames[i], "VK_KHR_external_semaphore_fd"))
      names[copy.enabledExtensionCount++] = info->ppEnabledExtensionNames[i];
  copy.ppEnabledExtensionNames = names;
  VkResult r = create(gpu, &copy, a, out);
  free(names);
  if (r == VK_SUCCESS) next_create_semaphore = (PFN_vkCreateSemaphore)next_gdpa(*out, "vkCreateSemaphore");
  return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL create_semaphore(VkDevice d, const VkSemaphoreCreateInfo *info,
                                                       const VkAllocationCallbacks *a, VkSemaphore *out) {
  VkSemaphoreCreateInfo copy = *info;
  VkSemaphoreTypeCreateInfo type;
  copy.pNext = NULL;
  for (const VkBaseInStructure *p = info->pNext; p; p = p->pNext)
    if (p->sType == VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO) {
      type = *(const VkSemaphoreTypeCreateInfo *)p;
      type.pNext = NULL;
      copy.pNext = &type;
    }
  return next_create_semaphore(d, &copy, a, out);
}

EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL magic_GetDeviceProcAddr(VkDevice d, const char *n) {
  if (!strcmp(n, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)magic_GetDeviceProcAddr;
  if (!strcmp(n, "vkCreateSemaphore")) return (PFN_vkVoidFunction)create_semaphore;
  return next_gdpa(d, n);
}

EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL magic_GetInstanceProcAddr(VkInstance i, const char *n) {
  if (!strcmp(n, "vkGetInstanceProcAddr")) return (PFN_vkVoidFunction)magic_GetInstanceProcAddr;
  if (!strcmp(n, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)magic_GetDeviceProcAddr;
  if (!strcmp(n, "vkCreateInstance")) return (PFN_vkVoidFunction)create_instance;
  if (!strcmp(n, "vkCreateDevice")) return (PFN_vkVoidFunction)create_device;
  if (!strcmp(n, "vkCreateSemaphore")) return (PFN_vkVoidFunction)create_semaphore;
  return next_gipa ? next_gipa(i, n) : NULL;
}
