#include "graphics/host_gpu/vulkanCommon.h"

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wnullability-completeness"
#pragma clang diagnostic ignored "-Wunused-private-field"
#pragma clang diagnostic ignored "-Wunused-variable"
#endif

#define VMA_IMPLEMENTATION
#include <vk_mem_alloc.h>

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

#include "common/alignment.h"
#include "common/assert.h"
#include "common/compileLimit.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/host_gpu/deviceLostDebug.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/masterSemaphore.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fmt/format.h>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vulkan/vulkan_format_traits.hpp>
#include <xxhash.h>

namespace Libs::Graphics {

// Every VkDeviceMemory in a device-local type gets the highest priority. At the default 0.5, one
// allocated while the card is full stays in system memory, although textures of the host heap that
// the driver placed on the card could make room. VMA cannot do this: its shared blocks have 0.5.
static uint32_t g_device_local_types = 0;

static VKAPI_ATTR VkResult VKAPI_CALL AllocateWithPriority(VkDevice                     device,
                                                           const VkMemoryAllocateInfo*  info,
                                                           const VkAllocationCallbacks* callbacks,
                                                           VkDeviceMemory*              memory) {
	const bool local = (g_device_local_types >> info->memoryTypeIndex & 1u) != 0;
	const VkMemoryPriorityAllocateInfoEXT priority {
	    .sType    = VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT,
	    .pNext    = info->pNext,
	    .priority = local ? 1.0f : 0.5f};
	auto prioritized  = *info;
	prioritized.pNext = &priority;
	return VULKAN_HPP_DEFAULT_DISPATCHER.vkAllocateMemory(device, &prioritized, callbacks, memory);
}

static VKAPI_ATTR VkResult VKAPI_CALL AllocateForUpscaler(VkDevice                     device,
                                                          const VkMemoryAllocateInfo*  info,
                                                          const VkAllocationCallbacks* callbacks,
                                                          VkDeviceMemory*              memory) {
	bool has_priority = g_device_local_types == 0; // Without the extension.
	for (auto* next = static_cast<const VkBaseInStructure*>(info->pNext); next != nullptr;
	     next       = next->pNext) {
		has_priority |= next->sType == VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT;
	}
	if (info->allocationSize >= 1u << 20u) {
		Log::WriteToConsoleAndLog(fmt::format(
		    "Upscaler: {:.1f} MB of memory type {}{}\n",
		    static_cast<double>(info->allocationSize) / 1048576.0, info->memoryTypeIndex,
		    has_priority ? ", priority left as it is" : ""));
	}
	return has_priority
	           ? VULKAN_HPP_DEFAULT_DISPATCHER.vkAllocateMemory(device, info, callbacks, memory)
	           : AllocateWithPriority(device, info, callbacks, memory);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GraphicContext::UpscalerDeviceProcAddr(VkDevice    device,
                                                                                const char* name) {
	return std::strcmp(name, "vkAllocateMemory") == 0
	           ? reinterpret_cast<PFN_vkVoidFunction>(AllocateForUpscaler)
	           : VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr(device, name);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
GraphicContext::UpscalerInstanceProcAddr(VkInstance instance, const char* name) {
	if (std::strcmp(name, "vkGetDeviceProcAddr") == 0) {
		return reinterpret_cast<PFN_vkVoidFunction>(UpscalerDeviceProcAddr);
	}
	return std::strcmp(name, "vkAllocateMemory") == 0
	           ? reinterpret_cast<PFN_vkVoidFunction>(AllocateForUpscaler)
	           : VULKAN_HPP_DEFAULT_DISPATCHER.vkGetInstanceProcAddr(instance, name);
}

static bool DisabledByEnvironment(const char* name);

static bool MakesBlocksAhead() {
	static const bool enabled = !DisabledByEnvironment("KYTY_FIRST_BLOCKS");
	return enabled;
}

constexpr uint32_t NvidiaId = 0x10de;

bool GraphicContext::CreateAllocator() {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(instance == nullptr || physical_device == nullptr || device == nullptr ||
	        allocator != nullptr);

	VmaVulkanFunctions functions {};
	functions.vkGetInstanceProcAddr = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetInstanceProcAddr;
	functions.vkGetDeviceProcAddr   = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr;
	// Windows makes one or two more of its slow steps for it with every allocation.
	if (memory_priority_enabled && !DisabledByEnvironment("KYTY_MEMORY_PRIORITY")) {
		g_device_local_types = 0;
		for (uint32_t type = 0; type < physical_device_memory_properties.memoryTypeCount; type++) {
			g_device_local_types |= static_cast<uint32_t>(IsDeviceLocal(type)) << type;
		}
		functions.vkAllocateMemory = AllocateWithPriority;
	}
	DeviceLostDebug::HookAllocator(functions);

	VmaAllocatorCreateInfo info {};
	info.instance         = instance;
	info.physicalDevice   = physical_device;
	info.device           = device;
	info.pVulkanFunctions = &functions;
	info.vulkanApiVersion = VULKAN_TARGET_API_VERSION;
	info.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
	// VMA's 256 MiB blocks keep what a loading screen freed: up to 0.8 GB on a card that is full.
	info.preferredLargeHeapBlockSize = MemoryBlockSize;
	if (memory_budget_ext_enabled) {
		info.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT;
	}

	// Counted here because the caches ask on every collection, and VMA's own statistics by memory
	// type walk every allocation.
	VmaDeviceMemoryCallbacks callbacks {};
	callbacks.pUserData   = this;
	callbacks.pfnAllocate = [](VmaAllocator, uint32_t type, VkDeviceMemory, VkDeviceSize size, void* data) {
		auto& context = *static_cast<GraphicContext*>(data);
		context.m_device_memories++;
		context.memories_made++;
		Common::LongFrames::AddVideoMemory(size, false);
		if (!context.physical_device_memory_properties.memoryTypes[type].propertyFlags) {
			context.m_hidden_host_blocks += size;
		}
	};
	callbacks.pfnFree = [](VmaAllocator, uint32_t type, VkDeviceMemory, VkDeviceSize size, void* data) {
		auto& context = *static_cast<GraphicContext*>(data);
		context.m_device_memories--;
		Common::LongFrames::AddVideoMemory(size, true);
		if (!context.physical_device_memory_properties.memoryTypes[type].propertyFlags) {
			context.m_hidden_host_blocks -= size;
		}
	};
	info.pDeviceMemoryCallbacks = &callbacks;

	const auto result = static_cast<vk::Result>(vmaCreateAllocator(&info, &allocator));
	if (result != vk::Result::eSuccess) {
		LOGF("vmaCreateAllocator failed: %s\n", vk::to_string(result).c_str());
		return false;
	}
	if (physical_device_properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu) {
		// Other device memory needs about 7.5 GiB, so cards up to 8 GiB reserve none for textures.
		// NVIDIA drivers still keep host-placed textures in video memory while there is room.
		constexpr uint64_t others = 7680ull << 20u;
		uint64_t           local  = 0;
		for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
			const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
			if (properties.flags & vk::MemoryHeapFlagBits::eDeviceLocal) {
				local = std::max<uint64_t>(local, properties.size);
			}
		}
		m_texture_device_limit = local > 8192ull << 20u ? local - others : 0;
		if (const auto* limit = std::getenv("KYTY_TEXTURE_VRAM_MB"); limit != nullptr) {
			m_texture_device_limit = std::strtoull(limit, nullptr, 10) << 20u;
		}
	}
	return true;
}

void GraphicContext::DestroyAllocator() {
	if (allocator == nullptr) {
		return;
	}
	if (m_free_thread.joinable()) {
		m_free_thread.request_stop(); // It frees what is left first.
		m_free_thread.join();
	}
	if (m_measuring.valid()) {
		m_measuring.wait();
		m_measuring = {};
	}
	device.destroySemaphore(texture_bind_semaphore, nullptr);
	texture_bind_semaphore = nullptr;
	texture_binds          = 0;
	FreeMeasureBuffer();
	for (auto& pool: m_texture_pools) {
		if (pool != nullptr) {
			vmaDestroyPool(allocator, pool.exchange(nullptr));
		}
	}
	for (const auto& [pool, type]: m_blocks) {
		vmaDestroyPool(allocator, pool);
	}
	m_blocks.clear();
	m_levels.clear();
	vmaDestroyAllocator(allocator);
	allocator = nullptr;
}

void GraphicContext::LogMemoryBudget() const {
	if (allocator == nullptr || physical_device == nullptr) {
		return;
	}

	const auto& properties = physical_device_memory_properties;
	VmaBudget   budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	for (uint32_t i = 0; i < properties.memoryHeapCount; i++) {
		LOGF("VMA heap %u: usage=%" PRIu64 ", budget=%" PRIu64 ", allocation=%" PRIu64
		     ", blocks=%" PRIu64 "\n",
		     i, static_cast<uint64_t>(budgets[i].usage), static_cast<uint64_t>(budgets[i].budget),
		     static_cast<uint64_t>(budgets[i].statistics.allocationBytes),
		     static_cast<uint64_t>(budgets[i].statistics.blockBytes));
	}
}

static bool DisabledByEnvironment(const char* name) {
	const auto* value = std::getenv(name);
	return value != nullptr && value[0] == '0';
}

uint64_t GraphicContext::GetDeviceMemoryUsage() const {
	if (!CanReportMemoryUsage() || allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const bool discrete =
	    physical_device_properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu;
	uint64_t usage = 0;
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		const bool device_local =
		    static_cast<bool>(physical_device_memory_properties.memoryHeaps[heap].flags &
		                      vk::MemoryHeapFlagBits::eDeviceLocal);
		if (!discrete || device_local) {
			usage += budgets[heap].usage;
		}
	}
	return usage - std::min<uint64_t>(usage, m_freeing_device_bytes);
}

// System-memory blocks the driver charges to the card instead: usage missing from the host heap that
// the device heap shows beyond its own blocks. Past the host heap's budget they cannot leave the
// card, so they count again.
// Only blocks the host cannot map (`hidden`) are ever charged so.
static constexpr uint64_t MischargedHostBytes(const VmaBudget& host, const VmaBudget& device,
                                              uint64_t hidden) {
	const auto below = [](uint64_t value, uint64_t limit) {
		return limit > value ? limit - value : uint64_t {0};
	};
	return host.statistics.blockBytes > host.budget
	           ? 0
	           : std::min({below(host.usage, host.statistics.blockBytes),
	                       below(device.statistics.blockBytes, device.usage), hidden});
}
// In MB: an RTX 3070 Ti, a driver that charges each heap its own blocks, one that reports no host
// usage, system memory over its budget, and few blocks the host cannot map.
static_assert(MischargedHostBytes({{0, 0, 4256}, 573, 15556}, {{0, 0, 3659}, 8314, 7009}, 3808) == 3683);
static_assert(MischargedHostBytes({{0, 0, 4256}, 4500, 15556}, {{0, 0, 3659}, 4500, 7009}, 3808) == 0);
static_assert(MischargedHostBytes({{0, 0, 4256}, 0, 15556}, {{0, 0, 3659}, 3800, 7009}, 3808) == 141);
static_assert(MischargedHostBytes({{0, 0, 4256}, 573, 4000}, {{0, 0, 3659}, 8314, 7009}, 3808) == 0);
static_assert(MischargedHostBytes({{0, 0, 4256}, 0, 15556}, {{0, 0, 3659}, 8314, 7009}, 500) == 500);

uint64_t GraphicContext::GetCacheMemoryUsage() const {
	if (!CanReportMemoryUsage() || allocator == nullptr || DisabledByEnvironment("KYTY_CACHE_BUDGET_FIX") ||
	    physical_device_properties.deviceType != vk::PhysicalDeviceType::eDiscreteGpu) {
		return GetDeviceMemoryUsage();
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	VmaBudget host {};
	uint32_t  device = 0; // The card's largest heap, which the driver charges.
	uint64_t  usage  = 0;
	uint64_t  size   = 0;
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
		if (properties.flags & vk::MemoryHeapFlagBits::eDeviceLocal) {
			usage += budgets[heap].usage;
			if (properties.size > size) {
				size   = properties.size;
				device = heap;
			}
			continue;
		}
		host.statistics.blockBytes += budgets[heap].statistics.blockBytes;
		host.usage += budgets[heap].usage;
		host.budget += budgets[heap].budget;
	}
	usage -= MischargedHostBytes(host, budgets[device], GetHiddenHostBlocks());
	// Holes in shared blocks: collecting makes more of them, but seldom gives a block back.
	uint64_t   unused = m_freeing_device_bytes;
	const auto add    = [&](VmaPool pool) {
		VmaStatistics statistics {};
		vmaGetPoolStatistics(allocator, pool, &statistics);
		unused += statistics.blockBytes - statistics.allocationBytes;
	};
	{
		std::scoped_lock lock(m_blocks_mutex);
		for (const auto& [pool, type]: m_blocks) {
			add(pool);
		}
	}
	for (uint32_t type = 0; type < m_texture_pools.size(); type++) {
		if (const auto pool = m_texture_pools[type].load(); pool != nullptr && IsDeviceLocal(type)) {
			add(pool);
		}
	}
	return usage - std::min(usage, unused);
}

bool GraphicContext::IsCardFull() const {
	return IsOverBudget(-static_cast<int64_t>(m_freeing_device_bytes));
}

bool GraphicContext::IsOverBudget(int64_t more) const {
	if (!CanReportMemoryUsage() || allocator == nullptr) {
		return false;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	uint64_t size = 0;
	bool     over = false;
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
		if ((properties.flags & vk::MemoryHeapFlagBits::eDeviceLocal) && properties.size > size) {
			size = properties.size;
			over = static_cast<int64_t>(budgets[heap].usage) + more >
			       static_cast<int64_t>(budgets[heap].budget);
		}
	}
	return over;
}

uint32_t GraphicContext::GetHeapUsage(std::span<HeapUsage, VK_MAX_MEMORY_HEAPS> heaps) const {
	if (allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const auto count = physical_device_memory_properties.memoryHeapCount;
	for (uint32_t heap = 0; heap < count; heap++) {
		const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
		heaps[heap] = {.usage        = budgets[heap].usage,
		               .budget       = budgets[heap].budget,
		               .allocations  = budgets[heap].statistics.allocationCount,
		               .allocated    = budgets[heap].statistics.allocationBytes,
		               .blocks       = budgets[heap].statistics.blockBytes,
		               .device_local = static_cast<bool>(properties.flags &
		                                                 vk::MemoryHeapFlagBits::eDeviceLocal)};
	}
	return count;
}

uint32_t GraphicContext::FindTransferQueueFamily(vk::PhysicalDevice device) {
	if (DisabledByEnvironment("KYTY_TRANSFER_READBACK")) {
		return static_cast<uint32_t>(-1);
	}
	const auto families = device.getQueueFamilyProperties();
	for (uint32_t family = 0; family < families.size(); family++) {
		const auto flags = families[family].queueFlags;
		if (families[family].queueCount != 0 && (flags & vk::QueueFlagBits::eTransfer) &&
		    !(flags & (vk::QueueFlagBits::eGraphics | vk::QueueFlagBits::eCompute))) {
			return family;
		}
	}
	return static_cast<uint32_t>(-1);
}

bool GraphicContext::FinishedCopiesFirst() {
	static const bool enabled = !DisabledByEnvironment("KYTY_READY_TRANSFER_QUEUE");
	return enabled;
}

uint32_t GraphicContext::TransferQueueCount(vk::PhysicalDevice device, uint32_t family) {
	const auto families = device.getQueueFamilyProperties();
	return family < families.size() && FinishedCopiesFirst()
	           ? std::min(families[family].queueCount, 2u)
	           : 1u;
}

bool GraphicContext::SupportsSparseBuffers(vk::PhysicalDevice device, uint32_t family) {
	const auto families = device.getQueueFamilyProperties();
	const auto features = device.getFeatures();
	return !DisabledByEnvironment("KYTY_SPARSE_BDA") && family < families.size() &&
	       (families[family].queueFlags & vk::QueueFlagBits::eSparseBinding) &&
	       features.sparseBinding && features.sparseResidencyBuffer &&
	       device.getProperties().sparseProperties.residencyNonResidentStrict;
}

uint64_t GraphicContext::GetTotalMemoryBudget() const {
	if (allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const bool discrete =
	    physical_device_properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu;
	uint64_t budget = 0;
	uint64_t local  = 0;
	uint64_t usage  = 0;
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
		const bool  device_local =
		    static_cast<bool>(properties.flags & vk::MemoryHeapFlagBits::eDeviceLocal);
		if (device_local) {
			local += properties.size;
		}
		if (!discrete || device_local) {
			budget += CanReportMemoryUsage() ? budgets[heap].budget : properties.size;
			usage += CanReportMemoryUsage() ? budgets[heap].usage : 0;
		}
	}
	if (discrete) {
		return budget - std::min<uint64_t>(budget / 8, 1024ull * 1024 * 1024);
	}
	constexpr uint64_t system_reserve = 8ull * 1024 * 1024 * 1024;
	const auto         available      = budget > usage ? budget - usage : uint64_t {0};
	return std::max(local, available > system_reserve ? available - system_reserve : uint64_t {0});
}

// Large images get memory of their own, which goes back to the driver with them. The driver
// rounds it up to 64 KiB. A device promises only so many (4096 on NVIDIA), and VMA does not watch
// the limit when asked for dedicated memory, so the last quarter is kept for shared blocks.
VmaAllocationCreateFlags GraphicContext::DedicatedFlag(uint64_t size) const {
	return size >= 512u << 10u && m_device_memories < physical_device_properties.limits
	                                                          .maxMemoryAllocationCount / 4u * 3u
	           ? VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT
	           : 0;
}

bool GraphicContext::CreateImage(const vk::ImageCreateInfo& image_info, VulkanImage& image,
                                 bool texture) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(allocator == nullptr || image.image != nullptr || image.allocation != nullptr);

	VmaAllocationCreateInfo alloc_info {};
	// Not WITHIN_BUDGET: that would silently put late images, mostly render targets, in system
	// memory.
	alloc_info.usage = texture && m_texture_device_bytes >= m_texture_device_limit
	                       ? VMA_MEMORY_USAGE_AUTO_PREFER_HOST
	                       : VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	const vk::DeviceImageMemoryRequirements query {.pCreateInfo = &image_info};
	vk::MemoryDedicatedRequirements         own {};
	vk::MemoryRequirements2                 requirements {.pNext = &own};
	device.getImageMemoryRequirements(&query, &requirements);
	const auto size  = requirements.memoryRequirements.size;
	static const bool in_blocks = !DisabledByEnvironment("KYTY_TEXTURE_BLOCKS");
	const bool        share     = texture && in_blocks && texture_blocks && size <= MemoryBlockSize / 2;
	alloc_info.flags = share ? 0 : DedicatedFlag(size);
	// NVIDIA's driver prefers memory of their own for images from 2 MB on, but on an RTX 3070 Ti drawing to
	// them, blending, depth tests and copies take the same time in a block.
	static const bool targets_in_blocks = !DisabledByEnvironment("KYTY_TARGET_BLOCKS");
	const bool        prefers_own = own.prefersDedicatedAllocation &&
	                         !(targets_in_blocks && target_blocks && physical_device_properties.vendorID == NvidiaId);
	const bool in_block = !texture && size <= MemoryBlockSize / 2 && !prefers_own &&
	                      !own.requiresDedicatedAllocation;
	if (!texture && !in_block && alloc_info.flags != 0) {
		WaitForRoom(size);
	}

	VmaAllocationInfo allocated {};
	vk::Image::CType native_image = VK_NULL_HANDLE;
	const auto       create       = [&] {
		return vmaCreateImage(allocator, static_cast<const vk::ImageCreateInfo::NativeType*>(image_info),
		                      &alloc_info, &native_image, &image.allocation, &allocated);
	};
	auto result = Allocate([&] {
		if (vk::Image plain = nullptr;
		    in_block && device.createImage(&image_info, nullptr, &plain) == vk::Result::eSuccess) {
			if (AllocateInBlock(static_cast<VkMemoryRequirements>(requirements.memoryRequirements),
			                    image.allocation, allocated) == VK_SUCCESS) [[likely]] {
				RequireVulkanSuccess(device.bindImageMemory(plain, allocated.deviceMemory, allocated.offset),
				                     "bind an image in a block");
				native_image = plain;
				return VK_SUCCESS;
			}
			image.allocation = nullptr;
			device.destroyImage(plain, nullptr);
		}
		if (share) {
			uint32_t   type  = 0;
			const auto found = vmaFindMemoryTypeIndexForImageInfo(
			    allocator, static_cast<const vk::ImageCreateInfo::NativeType*>(image_info), &alloc_info, &type);
			if (found != VK_SUCCESS || (alloc_info.pool = GetTexturePool(type)) == nullptr) {
				return found != VK_SUCCESS ? found : VK_ERROR_OUT_OF_DEVICE_MEMORY;
			}
		}
		return create();
	});
	if (share && result != vk::Result::eSuccess) [[unlikely]] {
		// No room for a whole block, but maybe for the image, or in another type of memory.
		alloc_info.pool  = nullptr;
		alloc_info.flags = DedicatedFlag(size);
		result           = static_cast<vk::Result>(create());
	}
	image.image = native_image;
	if (result != vk::Result::eSuccess) {
		LogMemoryBudget();
		return false;
	}
	DescribeImage(image_info, allocated, texture, image);
	return true;
}

bool GraphicContext::OverlaysLevels() const {
	static const bool enabled = !DisabledByEnvironment("KYTY_OVERLAID_LEVELS");
	// Only its drivers are known to leave a level alone that no command names, whatever happens to the
	// rest of the image.
	return enabled && overlaid_levels && physical_device_properties.vendorID == NvidiaId &&
	       ready_transfer_queue != nullptr;
}

bool GraphicContext::OverlaysLevels(vk::Format format, vk::Extent3D extent, uint32_t levels) const {
	return OverlaysLevels() && std::ranges::none_of(m_levels, [&](const auto& kind) {
		return kind.second == 0 && kind.first[0] == static_cast<uint32_t>(format) &&
		       kind.first[1] == extent.width && kind.first[2] == extent.height && kind.first[3] == levels;
	});
}

VmaPool GraphicContext::GetTexturePool(uint32_t type) {
	auto& pool = m_texture_pools[type];
	if (pool == nullptr) [[unlikely]] {
		VmaPoolCreateInfo info {};
		info.memoryTypeIndex = type;
		info.blockSize       = MemoryBlockSize;
		// In the first run of a game nothing is made ahead, and VMA gives back every second block that gets
		// empty beyond these. Later runs begin with those of the last one.
		info.minBlockCount = !m_levels_path.empty() && MakesBlocksAhead() ? 4 : 0;
		VmaPool created    = nullptr;
		VmaPool other      = nullptr;
		auto    result     = vmaCreatePool(allocator, &info, &created);
		if (result != VK_SUCCESS && info.minBlockCount != 0) {
			info.minBlockCount = 0;
			result             = vmaCreatePool(allocator, &info, &created);
		}
		if (result == VK_SUCCESS && !pool.compare_exchange_strong(other, created)) {
			vmaDestroyPool(allocator, created); // The thread that measures was faster.
		}
	}
	return pool;
}

VkResult GraphicContext::AllocateInBlock(const VkMemoryRequirements& requirements,
                                         VmaAllocation& allocation, VmaAllocationInfo& allocated) {
	static const bool       enabled = !DisabledByEnvironment("KYTY_KEEP_BLOCKS");
	VmaAllocationCreateInfo info {};
	info.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
	uint32_t type      = 0;
	if (!enabled || requirements.size > MemoryBlockSize / 2 ||
	    vmaFindMemoryTypeIndex(allocator, requirements.memoryTypeBits, &info, &type) != VK_SUCCESS) {
		return VK_ERROR_FEATURE_NOT_PRESENT;
	}
	{
		std::scoped_lock lock(m_blocks_mutex);
		for (const auto& [pool, pool_type]: m_blocks) { // In order, so that the last ones get empty.
			info.pool = pool;
			if (pool_type == type && vmaAllocateMemory(allocator, &requirements, &info, &allocation,
			                                           &allocated) == VK_SUCCESS) {
				return VK_SUCCESS;
			}
		}
	}
	WaitForRoom(MemoryBlockSize); // Without the lock, as the thread that frees takes it too.
	VmaPoolCreateInfo pool_info {};
	pool_info.memoryTypeIndex = type;
	pool_info.blockSize       = MemoryBlockSize;
	pool_info.minBlockCount   = 1;
	pool_info.maxBlockCount   = 1;
	info.pool                 = nullptr;
	if (const auto result = vmaCreatePool(allocator, &pool_info, &info.pool); result != VK_SUCCESS) {
		return result;
	}
	const auto result = vmaAllocateMemory(allocator, &requirements, &info, &allocation, &allocated);
	std::scoped_lock lock(m_blocks_mutex);
	m_blocks.emplace_back(info.pool, type);
	return result;
}

bool GraphicContext::CreateBufferInBlock(const vk::BufferCreateInfo& info, VkBuffer& buffer,
                                         VmaAllocation& allocation, VmaAllocationInfo& allocated) {
	vk::Buffer native = nullptr;
	if (info.size > MemoryBlockSize / 2 ||
	    device.createBuffer(&info, nullptr, &native) != vk::Result::eSuccess) {
		return false;
	}
	const auto requirements = static_cast<VkMemoryRequirements>(device.getBufferMemoryRequirements(native));
	if (AllocateInBlock(requirements, allocation, allocated) != VK_SUCCESS) [[unlikely]] {
		allocation = nullptr;
		device.destroyBuffer(native, nullptr);
		return false;
	}
	RequireVulkanSuccess(device.bindBufferMemory(native, allocated.deviceMemory, allocated.offset),
	                     "bind a buffer in a block");
	buffer = native;
	return true;
}

void GraphicContext::TrimBlocks() {
	// One at a time: many of those made ahead can be empty when the card gets full, and it stands still while
	// Windows takes them back.
	constexpr auto Pause = std::chrono::milliseconds(250);
	const auto     now   = std::chrono::steady_clock::now();
	if (now - m_last_trim < Pause) {
		return;
	}
	const bool   full      = IsCardFull();
	const size_t max_empty = full ? 1 : 3;
	size_t       empty     = 0;
	VmaPool      unused    = nullptr;
	{
		std::scoped_lock lock(m_blocks_mutex);
		const auto       found = std::ranges::find_if(m_blocks, [&](const auto& block) {
			VmaStatistics statistics {};
			vmaGetPoolStatistics(allocator, block.first, &statistics);
			return statistics.allocationCount == 0 && ++empty > max_empty;
		});
		if (found == m_blocks.end() || (!full && m_blocks.size() <= m_first_blocks)) {
			return;
		}
		unused = found->first;
		m_blocks.erase(found);
	}
	vmaDestroyPool(allocator, unused);
	m_last_trim = now;
}

std::pair<uint64_t, uint64_t> GraphicContext::GetBlocks() {
	uint64_t         used = 0, blocks = 0;
	std::scoped_lock lock(m_blocks_mutex);
	for (const auto& [pool, type]: m_blocks) {
		VmaStatistics statistics {};
		vmaGetPoolStatistics(allocator, pool, &statistics);
		used += statistics.allocationBytes;
		blocks += statistics.blockBytes;
	}
	return {used, blocks};
}

std::pair<uint64_t, uint64_t> GraphicContext::GetTextureBlocks() const {
	uint64_t used = 0, blocks = 0;
	for (const auto& pool: m_texture_pools) {
		if (pool != nullptr) {
			VmaStatistics statistics {};
			vmaGetPoolStatistics(allocator, pool.load(), &statistics);
			used += statistics.allocationBytes;
			blocks += statistics.blockBytes;
		}
	}
	return {used, blocks};
}

static vk::ImageCreateInfo DescribeKind(const GraphicContext::LevelKind& kind) {
	const auto [format, width, height, levels, usage, flags, first_level] = kind;
	return {.flags       = static_cast<vk::ImageCreateFlags>(flags),
	        .imageType   = vk::ImageType::e2D,
	        .format      = static_cast<vk::Format>(format),
	        .extent      = {width, height, 1},
	        .mipLevels   = levels,
	        .arrayLayers = 1,
	        .samples     = vk::SampleCountFlagBits::e1,
	        .tiling      = vk::ImageTiling::eOptimal,
	        .usage       = static_cast<vk::ImageUsageFlags>(usage)};
}

// Copies from tightly packed blocks to the levels that have memory, and their bytes.
static std::pair<std::vector<vk::BufferImageCopy>, uint64_t> CopiesToLevels(const vk::ImageCreateInfo& info,
                                                                            uint32_t first_level) {
	std::vector<vk::BufferImageCopy> copies;
	uint64_t                         bytes = 0;
	const auto                       block = vk::blockExtent(info.format);
	for (uint32_t level = first_level; level < info.mipLevels; level++) {
		const vk::Extent3D extent {std::max(info.extent.width >> level, 1u),
		                           std::max(info.extent.height >> level, 1u), 1u};
		copies.push_back({.bufferOffset     = bytes,
		                  .imageSubresource = {vk::ImageAspectFlagBits::eColor, level, 0, 1},
		                  .imageExtent      = extent});
		bytes += static_cast<uint64_t>((extent.width + block[0] - 1u) / block[0]) *
		         ((extent.height + block[1] - 1u) / block[1]) * vk::blockSize(info.format);
	}
	return {std::move(copies), bytes};
}

// Whether the levels, of `bytes` bytes, can begin there. Taken places at the start of a block can end one
// byte before `begin`, so there is room for two.
static bool LevelsFit(const vk::MemoryRequirements& requirements, uint64_t begin, uint64_t bytes) {
	return begin != 0 && begin < requirements.size && begin % requirements.alignment == 0 &&
	       requirements.size - begin >= bytes &&
	       begin + 2 * (requirements.size - begin) <= GraphicContext::MemoryBlockSize;
}

void GraphicContext::MeasureLevels(std::span<const LevelKind> kinds, Levels& levels) {
	// One after the other, an image of each kind has the same memory here, enough for all its levels, with a
	// buffer over it. Whatever is not zero there after the levels were filled is theirs.
	struct Measured {
		LevelKind                        kind;
		vk::Image                        image;
		vk::MemoryRequirements           requirements;
		std::vector<vk::BufferImageCopy> copies;
		uint64_t                         bytes = 0;
	};
	const auto            start = std::chrono::steady_clock::now();
	std::vector<Measured> images;
	uint64_t              all = 0, filled = 0;
	VkMemoryRequirements  needed {.size = 0, .alignment = 16, .memoryTypeBits = ~0u};
	for (const auto& kind: kinds) {
		const auto info   = DescribeKind(kind);
		vk::Image  native = nullptr;
		if (device.createImage(&info, nullptr, &native) != vk::Result::eSuccess) {
			levels[kind] = 0;
			continue;
		}
		const auto requirements = device.getImageMemoryRequirements(native);
		if (requirements.size > MemoryBlockSize) {
			device.destroyImage(native, nullptr);
			levels[kind] = 0;
			continue;
		}
		auto [copies, bytes] = CopiesToLevels(info, kind[6]);
		needed.size          = std::max<uint64_t>(needed.size, requirements.size);
		needed.alignment     = std::max<uint64_t>(needed.alignment, requirements.alignment);
		needed.memoryTypeBits &= requirements.memoryTypeBits;
		all += requirements.size;
		filled = std::max(filled, bytes);
		images.push_back({kind, native, requirements, std::move(copies), bytes});
	}
	if (images.empty()) {
		return;
	}
	vk::BufferCreateInfo buffer_info {.size  = needed.size,
	                                  .usage = vk::BufferUsageFlagBits::eTransferSrc |
	                                           vk::BufferUsageFlagBits::eTransferDst};
	vk::Buffer           over = nullptr;
	RequireVulkanSuccess(device.createBuffer(&buffer_info, nullptr, &over), "create a buffer over an image");
	const auto over_requirements = device.getBufferMemoryRequirements(over);
	needed.size      = std::max<uint64_t>(needed.size, over_requirements.size);
	needed.alignment = std::max<uint64_t>(needed.alignment, over_requirements.alignment);
	VmaAllocationCreateInfo memory_info {};
	memory_info.preferredFlags = m_texture_device_bytes >= m_texture_device_limit
	                                 ? 0
	                                 : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
	uint32_t   type = 0;
	const bool found =
	    vmaFindMemoryTypeIndex(allocator, needed.memoryTypeBits, &memory_info, &type) == VK_SUCCESS;
	needed.memoryTypeBits &= over_requirements.memoryTypeBits;
	if (found && (needed.memoryTypeBits >> type & 1u) != 0) {
		memory_info.pool = GetTexturePool(type); // So Windows is not asked for memory.
	} else {
		memory_info.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT; // Blocks of that type would stay unused.
	}
	// The host's side: what fills the levels, then what comes back of as many images as fit.
	constexpr uint64_t      MaxReadBytes = 64ull << 20u;
	const uint64_t          source       = Common::AlignUp(filled, 16);
	const uint64_t          host_size    = source + std::min(all, MaxReadBytes);
	if (m_measure_size < host_size) {
		FreeMeasureBuffer();
		constexpr uint64_t      Usual = 32ull << 20u; // For a texture of 4096 x 4096 with 16 bytes per block.
		VmaAllocationCreateInfo host_info {};
		host_info.usage = VMA_MEMORY_USAGE_AUTO;
		host_info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT |
		                  VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
		buffer_info.size          = std::max(host_size, Usual);
		vk::Buffer::CType created = VK_NULL_HANDLE;
		if (vmaCreateBuffer(allocator, static_cast<const vk::BufferCreateInfo::NativeType*>(buffer_info),
		                    &host_info, &created, &m_measure_memory, &m_measure_info) == VK_SUCCESS) {
			m_measure_buffer = created;
			m_measure_size   = buffer_info.size;
		}
	}
	const auto        host   = m_measure_buffer;
	const auto&       mapped = m_measure_info;
	VmaAllocation     memory = nullptr;
	VmaAllocationInfo allocated {};
	if (needed.memoryTypeBits != 0 && m_measure_size >= host_size &&
	    vmaAllocateMemory(allocator, &needed, &memory_info, &memory, &allocated) == VK_SUCCESS) {
		RequireVulkanSuccess(device.bindBufferMemory(over, allocated.deviceMemory, allocated.offset),
		                     "bind a buffer over an image");
		std::memset(mapped.pMappedData, 0xff, source);
		RequireVulkanSuccess(static_cast<vk::Result>(vmaFlushAllocation(allocator, m_measure_memory, 0, source)),
		                     "flush an image to measure");
		const vk::CommandPoolCreateInfo pool_info {.flags = vk::CommandPoolCreateFlagBits::eTransient,
		                                           .queueFamilyIndex = transfer_queue_family};
		vk::CommandPool                 pool = nullptr;
		RequireVulkanSuccess(device.createCommandPool(&pool_info, nullptr, &pool), "create a command pool");
		const vk::CommandBufferAllocateInfo command_info {.commandPool        = pool,
		                                                  .level              = vk::CommandBufferLevel::ePrimary,
		                                                  .commandBufferCount = 1};
		vk::CommandBuffer                   command = nullptr;
		RequireVulkanSuccess(device.allocateCommandBuffers(&command_info, &command), "allocate a command buffer");
		vk::Fence                 fence = nullptr;
		const vk::FenceCreateInfo fence_info {};
		RequireVulkanSuccess(device.createFence(&fence_info, nullptr, &fence), "create a fence");
		for (size_t first = 0, last = 0; first < images.size(); first = last) {
			const vk::CommandBufferBeginInfo begin_info {
			    .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit};
			RequireVulkanSuccess(command.begin(&begin_info), "begin to measure images");
			constexpr auto          transfer = vk::PipelineStageFlagBits::eTransfer;
			const vk::MemoryBarrier written {.srcAccessMask = vk::AccessFlagBits::eTransferWrite,
			                                 .dstAccessMask = vk::AccessFlagBits::eTransferRead |
			                                                  vk::AccessFlagBits::eTransferWrite};
			uint64_t                read = source;
			for (; last < images.size() && read + images[last].requirements.size <= m_measure_size; last++) {
				const auto& image = images[last];
				RequireVulkanSuccess(
				    device.bindImageMemory(image.image, allocated.deviceMemory, allocated.offset),
				    "bind an image to measure");
				const vk::ImageMemoryBarrier to_fill {
				    .srcAccessMask       = vk::AccessFlagBits::eTransferWrite,
				    .dstAccessMask       = vk::AccessFlagBits::eTransferWrite,
				    .oldLayout           = vk::ImageLayout::eUndefined,
				    .newLayout           = vk::ImageLayout::eTransferDstOptimal,
				    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
				    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
				    .image               = image.image,
				    .subresourceRange    = {vk::ImageAspectFlagBits::eColor, 0, image.kind[3], 0, 1}};
				command.pipelineBarrier(transfer, transfer, {}, 1, &written, 0, nullptr, 0, nullptr);
				command.fillBuffer(over, 0, image.requirements.size, 0);
				command.pipelineBarrier(transfer, transfer, {}, 1, &written, 0, nullptr, 1, &to_fill);
				command.copyBufferToImage(host, image.image, vk::ImageLayout::eTransferDstOptimal,
				                          static_cast<uint32_t>(image.copies.size()), image.copies.data());
				command.pipelineBarrier(transfer, transfer, {}, 1, &written, 0, nullptr, 0, nullptr);
				const vk::BufferCopy whole {.dstOffset = read, .size = image.requirements.size};
				command.copyBuffer(over, host, 1, &whole);
				read += image.requirements.size;
			}
			const vk::MemoryBarrier to_host {.srcAccessMask = vk::AccessFlagBits::eTransferWrite,
			                                 .dstAccessMask = vk::AccessFlagBits::eHostRead};
			command.pipelineBarrier(transfer, vk::PipelineStageFlagBits::eHost, {}, 1, &to_host, 0, nullptr, 0,
			                        nullptr);
			RequireVulkanSuccess(command.end(), "end measuring images");
			const vk::SubmitInfo submit {.commandBufferCount = 1, .pCommandBuffers = &command};
			{
				Common::LockGuard lock(ready_transfer_queue_mutex);
				RequireVulkanSuccess(ready_transfer_queue.submit(1, &submit, fence), "measure images");
			}
			RequireVulkanSuccess(device.waitForFences(1, &fence, VK_TRUE, UINT64_MAX), "wait for measured images");
			RequireVulkanSuccess(device.resetFences(1, &fence), "reset a fence");
			RequireVulkanSuccess(
			    static_cast<vk::Result>(vmaInvalidateAllocation(allocator, m_measure_memory, 0, VK_WHOLE_SIZE)),
			    "read measured images");
			const auto* bytes = static_cast<const uint8_t*>(mapped.pMappedData) + source;
			for (size_t i = first; i < last; i++) {
				const auto&     image = images[i];
				const std::span words {reinterpret_cast<const uint64_t*>(bytes),
				                       static_cast<size_t>(image.requirements.size / sizeof(uint64_t))};
				const auto      used  = std::ranges::find_if(words, [](uint64_t word) { return word != 0; });
				const uint64_t  begin = static_cast<uint64_t>(used - words.begin()) * sizeof(uint64_t);
				levels[image.kind]    = LevelsFit(image.requirements, begin, image.bytes) ? begin : 0;
				bytes += image.requirements.size;
			}
			RequireVulkanSuccess(device.resetCommandPool(pool, vk::CommandPoolResetFlags {}),
			                     "reset a command pool");
		}
		device.destroyFence(fence, nullptr);
		device.destroyCommandPool(pool, nullptr);
	}
	for (const auto& image: images) {
		device.destroyImage(image.image, nullptr);
	}
	device.destroyBuffer(over, nullptr);
	vmaFreeMemory(allocator, memory);
	if (kinds.size() > 1) {
		FreeMeasureBuffer(); // The large one of the start. That of a kind met in play stays for the next.
	}
	measured_kinds += static_cast<uint32_t>(kinds.size());
	measured_ns += static_cast<uint64_t>(
	    std::chrono::nanoseconds(std::chrono::steady_clock::now() - start).count());
}

void GraphicContext::FreeMeasureBuffer() {
	vmaDestroyBuffer(allocator, m_measure_buffer, m_measure_memory);
	m_measure_buffer = nullptr;
	m_measure_memory = nullptr;
	m_measure_size   = 0;
}

std::optional<uint64_t> GraphicContext::FindLevels(const vk::ImageCreateInfo& info, uint32_t first_level) {
	const LevelKind kind {static_cast<uint32_t>(info.format), info.extent.width, info.extent.height,
	                      info.mipLevels, static_cast<uint32_t>(info.usage), static_cast<uint32_t>(info.flags),
	                      first_level};
	if (const auto known = m_levels.find(kind); known != m_levels.end()) [[likely]] {
		return known->second;
	}
	if (!m_measuring.valid()) {
		// In a running game this can take seconds, as the card is busy.
		m_measuring = std::async(std::launch::async, [this, kind, levels = m_levels]() mutable {
			MeasureLevels({&kind, 1}, levels);
			WriteLevels(levels, m_last_blocks);
			return std::move(levels);
		});
	}
	if (!m_levels_path.empty() &&
	    m_measuring.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
		return {};
	}
	m_levels         = m_measuring.get();
	const auto known = m_levels.find(kind);
	return known != m_levels.end() ? std::optional(known->second) : std::nullopt;
}

// The file: a checksum of the rest, the version, the device with its driver, the shared blocks of the last run
// (see LastBlocks), then every kind and where its levels begin.
constexpr size_t LevelsHeader = 14;
constexpr size_t LevelsRecord = std::tuple_size_v<GraphicContext::LevelKind> + 1;

static std::array<uint32_t, LevelsHeader> DescribeDevice(const vk::PhysicalDeviceProperties& properties) {
	constexpr uint32_t                 Version = 1;
	std::array<uint32_t, LevelsHeader> words {0, 0, Version, properties.vendorID, properties.deviceID,
	                                          properties.driverVersion};
	std::memcpy(&words[6], properties.pipelineCacheUUID.data(), VK_UUID_SIZE);
	return words;
}

static uint64_t LevelsChecksum(std::span<const uint32_t> words) {
	return XXH3_64bits(words.data() + 2, words.size_bytes() - sizeof(uint64_t));
}

bool GraphicContext::ReadLevels(Levels& levels, LastBlocks& blocks) const {
	std::ifstream     file(m_levels_path, std::ios::binary);
	const std::string bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
	std::vector<uint32_t> words(bytes.size() / sizeof(uint32_t));
	if (bytes.size() % sizeof(uint32_t) != 0 || words.size() < LevelsHeader ||
	    (words.size() - LevelsHeader) % LevelsRecord != 0) {
		return false;
	}
	std::memcpy(words.data(), bytes.data(), bytes.size());
	uint64_t checksum = 0;
	std::memcpy(&checksum, words.data(), sizeof(checksum));
	const auto expected = DescribeDevice(physical_device_properties);
	if (checksum != LevelsChecksum(words) ||
	    !std::equal(expected.begin() + 2, expected.begin() + 10, words.begin() + 2)) {
		return false;
	}
	blocks = {words[10], words[11], words[12], words[13]};
	if (blocks.texture_type >= physical_device_memory_properties.memoryTypeCount ||
	    blocks.other_type >= physical_device_memory_properties.memoryTypeCount) {
		return false;
	}
	// A wrong place would destroy other textures, so each has to suit what the driver says about its kind.
	const auto max_size = physical_device_properties.limits.maxImageDimension2D;
	for (size_t i = LevelsHeader; i < words.size(); i += LevelsRecord) {
		LevelKind kind {};
		std::copy_n(&words[i], kind.size(), kind.begin());
		const auto info  = DescribeKind(kind);
		const auto begin = words[i + kind.size()];
		if (info.extent.width - 1u >= max_size || info.extent.height - 1u >= max_size ||
		    info.mipLevels > 16 || kind[6] >= info.mipLevels ||
		    GetImageFormatProperties(info.format, info.imageType, info.tiling, info.usage, info.flags,
		                             nullptr) != vk::Result::eSuccess) {
			return false;
		}
		const vk::DeviceImageMemoryRequirements query {.pCreateInfo = &info};
		if (begin != 0 && !LevelsFit(device.getImageMemoryRequirements(query).memoryRequirements, begin,
		                             CopiesToLevels(info, kind[6]).second)) {
			return false;
		}
		levels.emplace(kind, begin);
	}
	return true;
}

void GraphicContext::WriteLevels(const Levels& levels, const LastBlocks& blocks) const {
	if (m_levels_path.empty()) {
		return;
	}
	const auto            header = DescribeDevice(physical_device_properties);
	std::vector<uint32_t> words(header.begin(), header.end());
	words[10] = blocks.texture_type;
	words[11] = blocks.textures;
	words[12] = blocks.other_type;
	words[13] = blocks.others;
	for (const auto& [kind, begin]: levels) {
		words.insert(words.end(), kind.begin(), kind.end());
		words.push_back(static_cast<uint32_t>(begin));
	}
	const auto checksum = LevelsChecksum(words);
	std::memcpy(words.data(), &checksum, sizeof(checksum));
	auto temporary = m_levels_path;
	temporary += ".tmp";
	std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
	file.write(reinterpret_cast<const char*>(words.data()),
	           static_cast<std::streamsize>(words.size() * sizeof(uint32_t)));
	file.close();
	std::error_code error;
	if (file) {
		std::filesystem::rename(temporary, m_levels_path, error);
	}
	if (!file || error) {
		LOGF("Could not write the places of texture levels\n");
	}
}

void GraphicContext::PrepareTextures(const std::filesystem::path& path, std::span<const LevelKind> usual) {
	EXIT_IF(allocator == nullptr);
	if (m_measuring.valid()) {
		m_measuring.wait();
		m_measuring = {};
	}
	const auto start = std::chrono::steady_clock::now();
	m_levels_path    = path;
	m_levels.clear();
	m_last_blocks = {};
	if (!path.empty() && !ReadLevels(m_levels, m_last_blocks)) {
		m_levels.clear();
		m_last_blocks = {};
	}
	const auto read = m_levels.size();
	ReserveBlocks(m_last_blocks); // First, as the images to measure take their memory from them.
	const auto             reserved = std::chrono::steady_clock::now();
	std::vector<LevelKind> missing;
	std::ranges::copy_if(usual, std::back_inserter(missing),
	                     [this](const auto& kind) { return !m_levels.contains(kind); });
	if (OverlaysLevels() && !missing.empty()) {
		MeasureLevels(missing, m_levels);
		WriteLevels(m_levels, m_last_blocks);
	}
	const auto ms = [](auto time) { return std::chrono::duration<double, std::milli>(time).count(); };
	Log::WriteToConsoleAndLog(
	    fmt::format("Large textures: the places of levels of {} kinds were known, {} were found in {:.1f} ms; "
	                "{} blocks of memory for textures and {} for others at the last end, reading that and "
	                "allocating them ahead took {:.1f} ms\n",
	                read, m_levels.size() - read, ms(std::chrono::steady_clock::now() - reserved),
	                m_last_blocks.textures, m_last_blocks.others, ms(reserved - start)));
}

// Of the free bytes of the card, a third is for other programs, the driver, and what needs memory of its own.
constexpr GraphicContext::LastBlocks GraphicContext::CapBlocks(LastBlocks last, uint64_t card, uint64_t host) {
	const uint64_t most = card / 3 * 2 / MemoryBlockSize;
	const uint64_t all  = uint64_t {last.textures} + last.others;
	if (all > most) {
		last.textures = static_cast<uint32_t>(last.textures * most / all);
		last.others   = static_cast<uint32_t>(last.others * most / all);
	}
	last.textures = static_cast<uint32_t>(std::min<uint64_t>(last.textures, host / MemoryBlockSize));
	return last;
}
static_assert(GraphicContext::CapBlocks({0, 33, 1, 45}, 12ull << 30u, UINT64_MAX) ==
              GraphicContext::LastBlocks {0, 33, 1, 45});
static_assert(GraphicContext::CapBlocks({0, 33, 1, 45}, 3840ull << 20u, UINT64_MAX) ==
              GraphicContext::LastBlocks {0, 16, 1, 23});
static_assert(GraphicContext::CapBlocks({0, 33, 1, 45}, 12ull << 30u, 1ull << 30u) ==
              GraphicContext::LastBlocks {0, 16, 1, 45});
static_assert(GraphicContext::CapBlocks({0, UINT32_MAX, 1, UINT32_MAX}, 192ull << 20u, 0) ==
              GraphicContext::LastBlocks {0, 0, 1, 1});
static_assert(GraphicContext::CapBlocks({}, 0, 0) == GraphicContext::LastBlocks {});

void GraphicContext::ReserveBlocks(LastBlocks last) {
	if (!MakesBlocksAhead() || !CanReportMemoryUsage() || (last.textures == 0 && last.others == 0)) {
		return;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	uint64_t size = 0, room = 0;
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
		if ((properties.flags & vk::MemoryHeapFlagBits::eDeviceLocal) && properties.size > size) {
			size = properties.size;
			room = budgets[heap].budget - std::min(budgets[heap].budget, budgets[heap].usage);
		}
	}
	// The driver keeps textures in system memory on the card while it can, but they may end up in RAM, where
	// the game and the emulator need far more than is in use now.
	uint64_t host = UINT64_MAX;
	if (!IsDeviceLocal(last.texture_type)) {
		const auto& budget = budgets[physical_device_memory_properties.memoryTypes[last.texture_type].heapIndex];
		host = std::min<uint64_t>((budget.budget - std::min(budget.budget, budget.usage)) / 2,
		                          Common::FreeMemoryBytes() / 4);
	}
	last = CapBlocks(last, room, host);
	VmaPoolCreateInfo info {};
	info.blockSize = MemoryBlockSize;
	if (last.textures != 0 && m_texture_pools[last.texture_type] == nullptr) {
		info.memoryTypeIndex = last.texture_type;
		info.minBlockCount   = last.textures;
		VmaPool pool         = nullptr;
		if (vmaCreatePool(allocator, &info, &pool) == VK_SUCCESS) {
			m_texture_pools[last.texture_type] = pool;
		}
	}
	if (!IsDeviceLocal(last.other_type)) {
		return;
	}
	std::scoped_lock lock(m_blocks_mutex);
	info.memoryTypeIndex = last.other_type;
	info.minBlockCount   = 1;
	info.maxBlockCount   = 1;
	while (m_blocks.size() < last.others) {
		VmaPool pool = nullptr;
		if (vmaCreatePool(allocator, &info, &pool) != VK_SUCCESS) {
			break;
		}
		m_blocks.emplace_back(pool, last.other_type);
	}
	m_first_blocks = m_blocks.size();
}

void GraphicContext::SaveTextures() {
	if (m_levels_path.empty()) {
		return;
	}
	if (m_measuring.valid()) {
		m_levels = m_measuring.get();
	}
	LastBlocks last {};
	for (uint32_t type = 0; type < m_texture_pools.size(); type++) {
		if (const auto pool = m_texture_pools[type].load(); pool != nullptr) {
			VmaStatistics statistics {};
			vmaGetPoolStatistics(allocator, pool, &statistics);
			// Without those that stayed empty, or the number could only grow. An eighth is lost between textures.
			const auto used = std::min<uint64_t>(
			    statistics.blockCount, statistics.allocationBytes / 8 * 9 / MemoryBlockSize + 1);
			if (used > last.textures) {
				last.texture_type = type;
				last.textures     = static_cast<uint32_t>(used);
			}
		}
	}
	{
		std::scoped_lock lock(m_blocks_mutex);
		for (const auto& [pool, type]: m_blocks) {
			VmaStatistics statistics {};
			vmaGetPoolStatistics(allocator, pool, &statistics);
			last.others += statistics.allocationCount != 0 ? 1 : 0;
			last.other_type = type;
		}
	}
	WriteLevels(m_levels, last);
}

bool GraphicContext::CreateOverlaidImage(const vk::ImageCreateInfo& info, uint32_t first_level,
                                         uint64_t begin, VulkanImage& image) {
	vk::Image native = nullptr;
	if (device.createImage(&info, nullptr, &native) != vk::Result::eSuccess) {
		return false;
	}
	auto requirements = static_cast<VkMemoryRequirements>(device.getImageMemoryRequirements(native));
	requirements.size -= begin;
	VmaAllocationCreateInfo alloc_info {};
	alloc_info.preferredFlags = m_texture_device_bytes >= m_texture_device_limit
	                                ? 0
	                                : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
	uint32_t          type = 0;
	VmaAllocationInfo allocated {};
	const auto        allocate = [&] {
		auto result = vmaFindMemoryTypeIndex(allocator, requirements.memoryTypeBits, &alloc_info, &type);
		if (result != VK_SUCCESS) {
			return result;
		}
		auto pool_alloc = alloc_info;
		pool_alloc.pool = GetTexturePool(type);
		if (pool_alloc.pool == nullptr) {
			return VK_ERROR_OUT_OF_DEVICE_MEMORY;
		}
		// The other levels lie before the place, so what is too near the start of a block does not do. It
		// stays taken until one that does is found.
		std::vector<VmaAllocation> early;
		while ((result = vmaAllocateMemory(allocator, &requirements, &pool_alloc, &image.allocation,
		                                   &allocated)) == VK_SUCCESS &&
		       allocated.offset < begin) {
			early.push_back(image.allocation);
		}
		for (const auto allocation: early) {
			vmaFreeMemory(allocator, allocation);
		}
		return result;
	};
	if (Allocate(allocate) != vk::Result::eSuccess) {
		image.allocation = nullptr;
		device.destroyImage(native, nullptr);
		return false;
	}
	RequireVulkanSuccess(
	    device.bindImageMemory(native, allocated.deviceMemory, allocated.offset - begin),
	    "bind texture memory");
	image.image = native;
	DescribeImage(info, allocated, true, image);
	image.first_level = first_level;
	overlaid_images++;
	return true;
}

bool GraphicContext::CreateImageFromLevel(vk::ImageCreateInfo info, uint32_t first_level,
                                          VulkanImage& image) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(allocator == nullptr || image.image != nullptr || image.allocation != nullptr);
	if (OverlaysLevels() && info.arrayLayers == 1 && info.samples == vk::SampleCountFlagBits::e1 &&
	    first_level < info.mipLevels) [[likely]] {
		const auto begin = FindLevels(info, first_level);
		if (!begin) {
			return false; // Not known yet. Until then, images of this kind get all levels.
		}
		if (*begin != 0 && CreateOverlaidImage(info, first_level, *begin, image)) [[likely]] {
			return true;
		}
	}
	info.flags |=
	    vk::ImageCreateFlagBits::eSparseBinding | vk::ImageCreateFlagBits::eSparseResidency;
	if (info.arrayLayers != 1 || first_level >= info.mipLevels ||
	    GetImageFormatProperties(info.format, info.imageType, info.tiling, info.usage, info.flags,
	                             nullptr) != vk::Result::eSuccess) {
		return false;
	}
	// NVIDIA's driver already sleeps while it creates the image, for 10 ms and more in a running game.
	const Common::LongFrames::Scope binding(Common::LongFrames::Part::SparseBind);
	vk::Image native = nullptr;
	if (device.createImage(&info, nullptr, &native) != vk::Result::eSuccess) {
		return false;
	}
	const auto fail = [&] {
		device.destroyImage(native, nullptr);
		return false;
	};
	auto       requirements = static_cast<VkMemoryRequirements>(device.getImageMemoryRequirements(native));
	const auto sparse       = device.getImageSparseMemoryRequirements(native);
	if (sparse.size() != 1 || first_level > sparse.front().imageMipTailFirstLod) {
		return fail(); // The skipped levels share the tail's memory.
	}
	const auto& layout  = sparse.front();
	const auto  page    = layout.formatProperties.imageGranularity;
	const auto  tail    = std::min(layout.imageMipTailFirstLod, info.mipLevels);
	uint64_t    size    = 0;
	std::array<vk::SparseImageMemoryBind, 16> levels {};
	EXIT_IF(info.mipLevels > levels.size());
	for (uint32_t level = first_level; level < tail; level++) {
		const vk::Extent3D extent {std::max(info.extent.width >> level, 1u),
		                           std::max(info.extent.height >> level, 1u), 1u};
		levels[level] = {.subresource  = {vk::ImageAspectFlagBits::eColor, level, 0},
		                 .extent       = extent,
		                 .memoryOffset = size};
		size += requirements.alignment * ((extent.width + page.width - 1u) / page.width) *
		        ((extent.height + page.height - 1u) / page.height);
	}
	vk::SparseMemoryBind tail_bind {
	    .resourceOffset = layout.imageMipTailOffset, .size = layout.imageMipTailSize, .memoryOffset = size};
	const bool has_tail = tail < info.mipLevels;
	size += has_tail ? layout.imageMipTailSize : 0;
	requirements.size = size;

	VmaAllocationCreateInfo alloc_info {};
	alloc_info.flags          = DedicatedFlag(size);
	alloc_info.preferredFlags = m_texture_device_bytes >= m_texture_device_limit
	                                ? 0
	                                : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
	VmaAllocationInfo allocated {};
	if (Allocate([&] {
		    return vmaAllocateMemory(allocator, &requirements, &alloc_info, &image.allocation,
		                             &allocated);
	    }) != vk::Result::eSuccess) {
		image.allocation = nullptr;
		return fail();
	}
	for (auto& bind: levels) {
		bind.memory = allocated.deviceMemory;
		bind.memoryOffset += allocated.offset;
	}
	tail_bind.memory = allocated.deviceMemory;
	tail_bind.memoryOffset += allocated.offset;
	const vk::SparseImageMemoryBindInfo level_binds {
	    .image = native, .bindCount = tail - std::min(first_level, tail), .pBinds = &levels[first_level]};
	const vk::SparseImageOpaqueMemoryBindInfo tail_binds {
	    .image = native, .bindCount = 1, .pBinds = &tail_bind};
	vk::BindSparseInfo bind_info {.imageOpaqueBindCount = has_tail ? 1u : 0u,
	                              .pImageOpaqueBinds    = &tail_binds,
	                              .imageBindCount       = level_binds.bindCount != 0 ? 1u : 0u,
	                              .pImageBinds          = &level_binds};
	const bool ready = ready_transfer_queue != nullptr; // Its copies never wait for the GPU.
	if (!ready) {
		CommandRecorder::SyncQueue();
	}
	{
		Common::LockGuard lock(ready ? ready_transfer_queue_mutex : queue_mutex);
		if (texture_bind_semaphore == nullptr) [[unlikely]] {
			texture_bind_semaphore = CreateTimeline(device);
		}
		// Binds of one queue may finish in any order, and the semaphore must only count up.
		const uint64_t before = texture_binds.load(std::memory_order_relaxed);
		image.bind            = before + 1u;
		const vk::TimelineSemaphoreSubmitInfo timeline {.waitSemaphoreValueCount   = 1,
		                                                .pWaitSemaphoreValues      = &before,
		                                                .signalSemaphoreValueCount = 1,
		                                                .pSignalSemaphoreValues    = &image.bind};
		bind_info.pNext                = &timeline;
		bind_info.waitSemaphoreCount   = 1;
		bind_info.pWaitSemaphores      = &texture_bind_semaphore;
		bind_info.signalSemaphoreCount = 1;
		bind_info.pSignalSemaphores    = &texture_bind_semaphore;
		RequireVulkanSuccess((ready ? ready_transfer_queue : queue).bindSparse(1, &bind_info, nullptr),
		                     "bind texture memory");
		texture_binds.store(image.bind, std::memory_order_release);
	}

	image.image = native;
	DescribeImage(info, allocated, true, image);
	image.first_level = first_level;
	return true;
}

void GraphicContext::DescribeImage(const vk::ImageCreateInfo& image_info,
                                   const VmaAllocationInfo& allocated, bool texture,
                                   VulkanImage& image) {
	if (texture && IsDeviceLocal(allocated.memoryType)) {
		image.texture_device_bytes = allocated.size;
		m_texture_device_bytes += allocated.size;
	}
	VmaAllocationInfo2 details {};
	vmaGetAllocationInfo2(allocator, image.allocation, &details);
	image.own_memory = details.dedicatedMemory;
	image.format     = image_info.format;
	image.image_type = image_info.imageType;
	image.extent     = image_info.extent;
	image.layers     = image_info.arrayLayers;
	image.mip_levels = image_info.mipLevels;
	image.samples    = static_cast<uint32_t>(image_info.samples);
	image.usage      = image_info.usage;
	image.flags      = image_info.flags;
	image.state      = {.layout = image_info.initialLayout};
	image.subresource_states.clear();
}

void GraphicContext::DeleteImage(VulkanImage& image) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(allocator == nullptr || image.image == nullptr || image.allocation == nullptr);

	CommandRecorder::DrainBeforeDestroy();
	Free({.image = image.image, .allocation = image.allocation, .bind = std::exchange(image.bind, 0)});
	m_texture_device_bytes -= std::exchange(image.texture_device_bytes, 0);
	image.image       = nullptr;
	image.allocation  = nullptr;
	image.first_level = 0;
}

void GraphicContext::DeleteBuffer(vk::Buffer buffer, VmaAllocation allocation) {
	EXIT_IF(allocator == nullptr || buffer == nullptr);

	CommandRecorder::DrainBeforeDestroy();
	Free({.buffer = buffer, .allocation = allocation});
}

void GraphicContext::DeleteViews(std::vector<vk::ImageView> views) {
	EXIT_IF(allocator == nullptr);

	CommandRecorder::DrainBeforeDestroy();
	Free({.views = std::move(views)});
}

void GraphicContext::Free(Freed freed) {
	// What is left to free still takes room on the card, and one frame can delete a whole scene.
	constexpr uint64_t MaxFreeingBytes = 128ull << 20u;
	if (freed.allocation != nullptr) [[likely]] {
		VmaAllocationInfo2 info {};
		vmaGetAllocationInfo2(allocator, freed.allocation, &info);
		freed.size = info.allocationInfo.size;
		// Shared blocks may stay. Of system memory, GetCacheMemoryUsage already leaves out what the
		// driver charges to the card.
		freed.device =
		    info.dedicatedMemory && IsDeviceLocal(info.allocationInfo.memoryType) ? freed.size : 0;
	}
	{
		const Common::LongFrames::Scope waiting(Common::LongFrames::Part::VideoMemory);
		std::unique_lock lock(m_free_mutex);
		if (!m_free_thread.joinable()) [[unlikely]] {
			m_free_thread = std::jthread([this](const std::stop_token& stop) { FreeThread(stop); });
		}
		m_free_done.wait(lock, [&] {
			return freed.size == 0 || m_freeing_bytes == 0 ||
			       m_freeing_bytes + freed.size <= MaxFreeingBytes;
		});
		m_freeing_bytes += freed.size;
		m_freeing_device_bytes += freed.device;
		m_to_free.push(std::move(freed));
	}
	m_free_added.notify_one();
	static const bool ahead = !DisabledByEnvironment("KYTY_FREE_THREAD");
	if (!ahead) [[unlikely]] {
		WaitForFrees();
	}
}

void GraphicContext::WaitForFrees() {
	std::unique_lock lock(m_free_mutex);
	m_free_done.wait(lock, [this] { return m_to_free.empty(); });
}

void GraphicContext::WaitForRoom(uint64_t size) {
	if (m_freeing_device_bytes == 0 || !IsOverBudget(static_cast<int64_t>(size))) [[likely]] {
		return;
	}
	const Common::LongFrames::Scope waiting(Common::LongFrames::Part::VideoMemory);
	std::unique_lock lock(m_free_mutex);
	m_free_done.wait(lock, [this] { return m_freeing_device_bytes == 0; });
}

void GraphicContext::FreeThread(const std::stop_token& stop) {
	KYTY_PROFILER_THREAD("Thread_Free");
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	// The GPU thread can wait for it, for a lock of the allocator or for room.
	(void)Common::Thread::SetCurrentPriorityHighest();
#endif
	Common::LongFrames::Watch(Common::LongFrames::Who::Free);
	const CommandRecorder::FinishedWork finished; // Who deleted it waited for the recorder.
	std::unique_lock lock(m_free_mutex);
	// Once stopped, what is left is still freed.
	while (m_free_added.wait(lock, stop, [this] { return !m_to_free.empty(); })) {
		const auto freed = std::move(m_to_free.front());
		lock.unlock();
		const auto start = std::chrono::steady_clock::now();
		{
			const Common::LongFrames::Scope freeing(Common::LongFrames::Part::Free);
			for (const auto view: freed.views) {
				device.destroyImageView(view, nullptr);
			}
			if (freed.bind != 0) {
				// No submission may have waited for it yet.
				const vk::SemaphoreWaitInfo wait {.semaphoreCount = 1,
				                                  .pSemaphores    = &texture_bind_semaphore,
				                                  .pValues        = &freed.bind};
				RequireVulkanSuccess(device.waitSemaphores(&wait, UINT64_MAX), "wait for texture memory");
			}
			if (freed.image != nullptr) {
				vmaDestroyImage(allocator, freed.image, freed.allocation);
			} else if (freed.buffer != nullptr) {
				vmaDestroyBuffer(allocator, freed.buffer, freed.allocation);
			}
		}
		lock.lock();
		if (m_to_free.size() == 1) {
			lock.unlock();
			TrimBlocks();
			lock.lock();
		}
		m_to_free.pop();
		m_freeing_bytes -= freed.size;
		m_freeing_device_bytes -= freed.device;
		m_free_done.notify_all();
		// The driver holds a lock while it frees memory, and this thread would take it again before one that
		// sleeps on it wakes up: the GPU thread waited for several frees in a row, 10 ms and more each.
		if (!m_to_free.empty() && std::chrono::steady_clock::now() - start > std::chrono::milliseconds(1)) {
			lock.unlock();
			Common::Thread::SleepMicro(200);
			lock.lock();
		}
	}
}

} // namespace Libs::Graphics
