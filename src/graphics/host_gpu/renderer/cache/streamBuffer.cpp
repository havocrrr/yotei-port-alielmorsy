#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/perfDiag.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/host_gpu/dispatchFast.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"

#include <atomic>
#include <bit>
#include <cstring>
#include <fmt/format.h>
#include <numeric>
#include <string_view>
#include <vk_mem_alloc.h>

namespace Libs::Graphics {

namespace {

constexpr size_t WATCHES_INITIAL_RESERVE = 0x4000;
constexpr size_t WATCHES_RESERVE_CHUNK   = 0x1000;

constexpr vk::AccessFlags MEMORY_ACCESS =
    vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;

[[nodiscard]] VmaAllocationCreateFlags AllocationFlags(MemoryUsage usage) {
	switch (usage) {
		case MemoryUsage::Upload:
		case MemoryUsage::Stream:
			return VMA_ALLOCATION_CREATE_MAPPED_BIT |
			       VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
		case MemoryUsage::Download:
			return VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
		case MemoryUsage::DeviceLocal: return {};
	}
	return {};
}

[[nodiscard]] VmaMemoryUsage AllocationUsage(MemoryUsage usage) {
	switch (usage) {
		case MemoryUsage::DeviceLocal:
		case MemoryUsage::Stream: return VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
		case MemoryUsage::Upload:
		case MemoryUsage::Download: return VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
	}
	return VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
}

[[nodiscard]] bool AlignUp(uint64_t value, uint64_t alignment, uint64_t& result) {
	if (alignment == 0) {
		result = value;
		return true;
	}
	const auto aligned = Common::AlignUp(value, alignment);
	if (aligned < value) {
		return false;
	}
	result = aligned;
	return true;
}

void FillBufferCreateInfo(vk::BufferCreateInfo& buffer_info, const GraphicContext& graphics,
                          MemoryUsage usage, vk::BufferUsageFlags flags, uint64_t size,
                          uint32_t (&families)[3]) {
	buffer_info.size  = size;
	buffer_info.usage = flags;
	families[0]       = graphics.queue_family;
	uint32_t family_count = 1;
	// Readbacks copy game buffers into download memory on the transfer queue.
	if (graphics.transfer_queue != nullptr &&
	    (usage == MemoryUsage::DeviceLocal || usage == MemoryUsage::Download)) {
		families[family_count++] = graphics.transfer_queue_family;
	}
	// Uploads are copied on the graphics queue only.
	if (graphics.async_compute && usage != MemoryUsage::Upload) {
		families[family_count++] = graphics.compute_queue_family;
	}
	if (family_count > 1) {
		buffer_info.sharingMode           = vk::SharingMode::eConcurrent;
		buffer_info.queueFamilyIndexCount = family_count;
		buffer_info.pQueueFamilyIndices   = families;
	}
}

} // namespace

Buffer::Buffer(GraphicContext& graphics, CommandScheduler& scheduler, MemoryUsage usage,
               uint64_t cpu_address, vk::BufferUsageFlags flags, uint64_t size)
    : m_graphics(&graphics), m_scheduler(&scheduler), m_usage(usage), m_cpu_address(cpu_address),
      m_size(size) {
	KYTY_PROFILER_FUNCTION();
	InitNormal(flags);
}

Buffer::Buffer(GraphicContext& graphics, CommandScheduler& scheduler, uint64_t cpu_address,
               vk::BufferUsageFlags flags, uint64_t size, void* host_pointer)
    : m_graphics(&graphics), m_scheduler(&scheduler), m_usage(MemoryUsage::DeviceLocal),
      m_cpu_address(cpu_address), m_size(size) {
	KYTY_PROFILER_FUNCTION();
	if (!TryInitHostImported(flags, host_pointer)) {
		InitNormal(flags);
	}
}

void Buffer::InitNormal(vk::BufferUsageFlags flags) {
	auto& graphics = *m_graphics;
	EXIT_IF(graphics.allocator == nullptr || m_size == 0);

	vk::BufferCreateInfo buffer_info {};
	uint32_t             families[3] {};
	FillBufferCreateInfo(buffer_info, graphics, m_usage, flags, m_size, families);

	const bool with_bda = bool(flags & vk::BufferUsageFlagBits::eShaderDeviceAddress);
	VmaAllocationCreateInfo allocation_info {};
	// Device-local buffers must not fall back to system memory while the budget is exceeded.
	allocation_info.flags =
	    AllocationFlags(m_usage) |
	    (m_usage == MemoryUsage::DeviceLocal ? 0 : VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT);
	allocation_info.usage = AllocationUsage(m_usage);
	allocation_info.preferredFlags = m_usage == MemoryUsage::DeviceLocal
	                                     ? VkMemoryPropertyFlags {}
	                                     : VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

	VmaAllocationInfo allocation_result {};
	VkBuffer          native_buffer = VK_NULL_HANDLE;
	if (m_usage == MemoryUsage::DeviceLocal && m_size > GraphicContext::MemoryBlockSize / 2) {
		graphics.WaitForRoom(m_size);
	}
	const auto result = graphics.Allocate([&] {
		if (m_usage == MemoryUsage::DeviceLocal &&
		    graphics.CreateBufferInBlock(buffer_info, native_buffer, m_allocation, allocation_result)) {
			return VK_SUCCESS;
		}
		return vmaCreateBuffer(graphics.allocator, static_cast<const VkBufferCreateInfo*>(buffer_info),
		                       &allocation_info, &native_buffer, &m_allocation, &allocation_result);
	});
	if (result != vk::Result::eSuccess) {
		graphics.LogMemoryBudget();
	}
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);

	m_buffer = native_buffer;
	if (with_bda) {
		vk::BufferDeviceAddressInfo address_info {};
		address_info.buffer = m_buffer;
		m_device_address    = graphics.device.getBufferAddress(address_info);
		EXIT_IF(m_device_address == 0);
	}

	VkMemoryPropertyFlags properties = 0;
	vmaGetAllocationMemoryProperties(graphics.allocator, m_allocation, &properties);
	m_coherent = (properties & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
	if (allocation_result.pMappedData != nullptr) {
		m_mapped = {static_cast<uint8_t*>(allocation_result.pMappedData),
		            static_cast<size_t>(m_size)};
	}
}

bool Buffer::TryInitHostImported(vk::BufferUsageFlags flags, void* host_pointer) {
	auto&      graphics = *m_graphics;
	const auto fail     = [&](std::string_view reason) {
		if (m_buffer != nullptr) {
			graphics.device.destroyBuffer(m_buffer, nullptr);
			m_buffer = nullptr;
		}
		if (m_imported_memory != nullptr) {
			graphics.device.freeMemory(m_imported_memory, nullptr);
			m_imported_memory = nullptr;
		}
		m_device_address = 0;
		static std::atomic<bool> logged {false};
		if (!logged.exchange(true, std::memory_order_relaxed)) {
			Log::WriteToConsoleAndLog(fmt::format(
			    "KYTY_IN_PLACE: host memory import failed ({}), falling back to normal buffers\n",
			    reason));
		}
	};
	if (host_pointer == nullptr || m_size == 0 ||
	    VULKAN_HPP_DEFAULT_DISPATCHER.vkGetMemoryHostPointerPropertiesEXT == nullptr) {
		fail("VK_EXT_external_memory_host unavailable");
		return false;
	}
	vk::PhysicalDeviceExternalMemoryHostPropertiesEXT host_props {};
	vk::PhysicalDeviceProperties2                     props2 {};
	props2.pNext = &host_props;
	graphics.physical_device.getProperties2(&props2);
	const auto align = host_props.minImportedHostPointerAlignment;
	if (align == 0 || (reinterpret_cast<uintptr_t>(host_pointer) % align) != 0 ||
	    (m_size % align) != 0) {
		fail("host pointer or size misaligned");
		return false;
	}

	vk::ExternalMemoryBufferCreateInfo external_info {};
	external_info.handleTypes = vk::ExternalMemoryHandleTypeFlagBits::eHostAllocationEXT;
	vk::BufferCreateInfo buffer_info {};
	uint32_t             families[3] {};
	FillBufferCreateInfo(buffer_info, graphics, MemoryUsage::DeviceLocal, flags, m_size, families);
	buffer_info.pNext = &external_info;
	if (const auto res = graphics.device.createBuffer(&buffer_info, nullptr, &m_buffer);
	    res != vk::Result::eSuccess) {
		fail(fmt::format("createBuffer: {}", vk::to_string(res)));
		return false;
	}

	const auto req = graphics.device.getBufferMemoryRequirements(m_buffer);
	if (req.size > m_size ||
	    (req.alignment != 0 && (reinterpret_cast<uintptr_t>(host_pointer) % req.alignment) != 0)) {
		fail("buffer requirements exceed host span");
		return false;
	}

	vk::MemoryHostPointerPropertiesEXT ptr_props {};
	if (const auto res = graphics.device.getMemoryHostPointerPropertiesEXT(
	        vk::ExternalMemoryHandleTypeFlagBits::eHostAllocationEXT, host_pointer, &ptr_props);
	    res != vk::Result::eSuccess) {
		fail(fmt::format("getMemoryHostPointerPropertiesEXT: {}", vk::to_string(res)));
		return false;
	}
	const uint32_t compatible = req.memoryTypeBits & ptr_props.memoryTypeBits;
	if (compatible == 0) {
		fail("no compatible host memory type");
		return false;
	}
	const auto& mem_props = graphics.physical_device_memory_properties;
	const auto  find_type = [&](vk::MemoryPropertyFlags want) -> uint32_t {
		for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
			if ((compatible & (1u << i)) != 0 &&
			    (mem_props.memoryTypes[i].propertyFlags & want) == want) {
				return i;
			}
		}
		return UINT32_MAX;
	};
	uint32_t memory_type = find_type(vk::MemoryPropertyFlagBits::eHostVisible |
	                                 vk::MemoryPropertyFlagBits::eHostCoherent |
	                                 vk::MemoryPropertyFlagBits::eHostCached);
	if (memory_type == UINT32_MAX) {
		memory_type = find_type(vk::MemoryPropertyFlagBits::eHostCoherent);
	}
	if (memory_type == UINT32_MAX) {
		memory_type = static_cast<uint32_t>(std::countr_zero(compatible));
	}

	const bool                  with_bda = bool(flags & vk::BufferUsageFlagBits::eShaderDeviceAddress);
	vk::MemoryAllocateFlagsInfo alloc_flags {};
	alloc_flags.flags = vk::MemoryAllocateFlagBits::eDeviceAddress;

	vk::ImportMemoryHostPointerInfoEXT import_info {};
	import_info.pNext        = with_bda ? &alloc_flags : nullptr;
	import_info.handleType   = vk::ExternalMemoryHandleTypeFlagBits::eHostAllocationEXT;
	import_info.pHostPointer = host_pointer;

	vk::MemoryAllocateInfo alloc_info {};
	alloc_info.pNext           = &import_info;
	alloc_info.allocationSize  = m_size;
	alloc_info.memoryTypeIndex = memory_type;

	if (const auto res = graphics.device.allocateMemory(&alloc_info, nullptr, &m_imported_memory);
	    res != vk::Result::eSuccess) {
		fail(fmt::format("allocateMemory: {}", vk::to_string(res)));
		return false;
	}
	if (const auto res = graphics.device.bindBufferMemory(m_buffer, m_imported_memory, 0);
	    res != vk::Result::eSuccess) {
		fail(fmt::format("bindBufferMemory: {}", vk::to_string(res)));
		return false;
	}
	if (with_bda) {
		vk::BufferDeviceAddressInfo address_info {};
		address_info.buffer = m_buffer;
		m_device_address    = graphics.device.getBufferAddress(address_info);
		if (m_device_address == 0) {
			fail("getBufferAddress returned 0");
			return false;
		}
	}
	m_coherent = bool(mem_props.memoryTypes[memory_type].propertyFlags &
	                  vk::MemoryPropertyFlagBits::eHostCoherent);
	in_place = true;
	return true;
}

Buffer::Buffer(GraphicContext& graphics, CommandScheduler& scheduler, vk::BufferUsageFlags flags,
               uint64_t size)
    : m_graphics(&graphics), m_scheduler(&scheduler), m_size(size) {
	vk::BufferCreateInfo buffer_info {};
	buffer_info.flags =
	    vk::BufferCreateFlagBits::eSparseBinding | vk::BufferCreateFlagBits::eSparseResidency;
	buffer_info.size  = size;
	buffer_info.usage = flags;
	const uint32_t families[] {graphics.queue_family, graphics.compute_queue_family};
	if (graphics.async_compute) {
		buffer_info.sharingMode           = vk::SharingMode::eConcurrent;
		buffer_info.queueFamilyIndexCount = 2;
		buffer_info.pQueueFamilyIndices   = families;
	}
	const auto result = graphics.device.createBuffer(&buffer_info, nullptr, &m_buffer);
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);
}

Buffer::~Buffer() {
	if (m_imported_memory != nullptr) {
		CommandRecorder::DrainBeforeDestroy();
		if (m_buffer != nullptr) {
			m_graphics->device.destroyBuffer(m_buffer, nullptr);
		}
		m_graphics->device.freeMemory(m_imported_memory, nullptr);
	} else if (m_buffer != nullptr) {
		m_graphics->DeleteBuffer(m_buffer, m_allocation);
	}
}

void Buffer::Flush(uint64_t offset, uint64_t size) {
	EXIT_IF(m_mapped.empty() || offset > Size() || size > Size() - offset);
	if (!IsCoherent() && size != 0) {
		const auto result =
		    vmaFlushAllocation(m_graphics->allocator, m_allocation, offset, size);
		EXIT_NOT_IMPLEMENTED(static_cast<vk::Result>(result) != vk::Result::eSuccess);
	}
}

void Buffer::Invalidate(uint64_t offset, uint64_t size) {
	EXIT_IF(m_usage != MemoryUsage::Download || offset > Size() || size > Size() - offset);
	if (!IsCoherent() && size != 0) {
		const auto result =
		    vmaInvalidateAllocation(m_graphics->allocator, m_allocation, offset, size);
		EXIT_NOT_IMPLEMENTED(static_cast<vk::Result>(result) != vk::Result::eSuccess);
	}
}

vk::BufferMemoryBarrier Buffer::Barrier(uint64_t offset, uint64_t size, vk::AccessFlags source,
                                        vk::AccessFlags destination) const {
	if (Handle() == nullptr || size == 0 || offset > Size() || size > Size() - offset) {
		EXIT("Buffer: invalid DMA barrier, handle=%p offset=0x%016" PRIx64 " size=0x%016" PRIx64
		     " capacity=0x%016" PRIx64 "\n",
		     static_cast<const void*>(Handle()), offset, size, Size());
	}
	vk::BufferMemoryBarrier barrier {};
	barrier.srcAccessMask       = source;
	barrier.dstAccessMask       = destination;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.buffer              = Handle();
	barrier.offset              = offset;
	barrier.size                = size;
	return barrier;
}

void Buffer::CopyFrom(CommandBuffer& command, const Buffer& source, uint64_t source_offset,
                      uint64_t destination_offset, uint64_t size) {
	if (size == 0 || source_offset > source.Size() || size > source.Size() - source_offset ||
	    destination_offset > Size() || size > Size() - destination_offset) {
		EXIT("Buffer: invalid copy range\n");
	}
	if (source.Handle() == Handle() && source_offset < destination_offset + size &&
	    destination_offset < source_offset + size) {
		EXIT("Buffer: overlapping self-copy\n");
	}
	command.EndRendering();
	const auto native = g_one_barrier ? command.SyncAll(PerfDiag::ComputeBarrier::Command, true)
	                                  : command.Handle();
	if (!g_one_barrier) [[unlikely]] {
		const vk::BufferMemoryBarrier before[] = {
		    source.Barrier(source_offset, size, vk::AccessFlagBits::eMemoryWrite,
		                   vk::AccessFlagBits::eTransferRead),
		    Barrier(destination_offset, size, MEMORY_ACCESS, vk::AccessFlagBits::eTransferWrite),
		};
		native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
		                       vk::PipelineStageFlagBits::eTransfer,
		                       vk::DependencyFlagBits::eByRegion, 0, nullptr, 2, before, 0, nullptr);
	}
	const vk::BufferCopy copy {source_offset, destination_offset, size};
	GpuTimer::Note(GpuTimer::BufferCopy);
	native.copyBuffer(source.Handle(), Handle(), 1, &copy);
	const vk::BufferMemoryBarrier after[] = {
	    source.Barrier(source_offset, size, vk::AccessFlagBits::eTransferRead, MEMORY_ACCESS),
	    Barrier(destination_offset, size, vk::AccessFlagBits::eTransferWrite, MEMORY_ACCESS),
	};
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands,
	                       vk::DependencyFlagBits::eByRegion, 0, nullptr, 2, after, 0, nullptr);
}

void Buffer::Fill(uint64_t offset, uint64_t size, uint32_t value) {
	if (((offset | size) & 3u) != 0) {
		EXIT("Buffer: fill range must be dword aligned\n");
	}
	auto& command = Scheduler().Current();
	command.EndRendering();
	const auto native = g_one_barrier ? command.SyncAll(PerfDiag::ComputeBarrier::Command, true)
	                                  : command.Handle();
	if (!g_one_barrier) [[unlikely]] {
		const auto before = Barrier(offset, size, MEMORY_ACCESS, vk::AccessFlagBits::eTransferWrite);
		native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
		                       vk::PipelineStageFlagBits::eTransfer,
		                       vk::DependencyFlagBits::eByRegion, 0, nullptr, 1, &before, 0, nullptr);
	}
	GpuTimer::Note(GpuTimer::BufferCopy);
	native.fillBuffer(Handle(), offset, size, value);
	const auto after = Barrier(offset, size, vk::AccessFlagBits::eTransferWrite, MEMORY_ACCESS);
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands,
	                       vk::DependencyFlagBits::eByRegion, 0, nullptr, 1, &after, 0, nullptr);
}

StreamBuffer::StreamBuffer(GraphicContext& graphics, CommandScheduler& scheduler, MemoryUsage usage,
                           uint64_t size)
    : Buffer(graphics, scheduler, usage, 0,
             AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress, size),
      m_current_watches(WATCHES_INITIAL_RESERVE), m_previous_watches(WATCHES_INITIAL_RESERVE) {}

bool StreamBuffer::NormalizeReservation(bool coherent, uint64_t atom, uint64_t& size,
                                        uint64_t& alignment) {
	if (coherent) {
		return true;
	}
	if (!AlignUp(size, atom, size)) {
		return false;
	}
	const auto divisor = std::gcd(alignment, atom);
	if (alignment != 0 && alignment / divisor > UINT64_MAX / atom) {
		return false;
	}
	alignment = alignment == 0 ? atom : alignment / divisor * atom;
	return true;
}

std::pair<uint8_t*, uint64_t> StreamBuffer::Map(uint64_t size, uint64_t alignment,
                                                bool allow_wait) {
	if (Mapped().empty()) {
		return {nullptr, 0};
	}
	uint64_t   mapped_size = size;
	const auto atom        = Graphics().physical_device_properties.limits.nonCoherentAtomSize;
	if (!NormalizeReservation(IsCoherent(), atom, mapped_size, alignment)) {
		return {nullptr, 0};
	}
	if (mapped_size > Size()) {
		return {nullptr, 0};
	}

	uint64_t aligned_offset = 0;
	if (!AlignUp(m_offset, alignment, aligned_offset)) {
		return {nullptr, 0};
	}

	const bool wrap = aligned_offset > Size() - mapped_size;
	if (wrap) {
		aligned_offset = 0;
	}

	auto wait_cursor = wrap ? size_t {0} : m_wait_cursor;
	auto wait_bound  = wrap ? uint64_t {0} : m_wait_bound;
	auto invalidation_mark =
	    wrap ? std::optional<size_t> {m_current_watch_cursor} : m_invalidation_mark;
	auto& pending_watches = wrap ? m_current_watches : m_previous_watches;
	if (!WaitPendingOperations(pending_watches, invalidation_mark, aligned_offset + mapped_size,
	                           allow_wait, wait_cursor, wait_bound)) {
		return {nullptr, 0};
	}

	if (wrap) {
		m_invalidation_mark    = invalidation_mark;
		m_current_watch_cursor = 0;
		std::swap(m_previous_watches, m_current_watches);
		m_lap_start += Size();
	}
	m_wait_cursor = wait_cursor;
	m_wait_bound  = wait_bound;
	m_offset      = aligned_offset;
	m_mapped_size = mapped_size;
	return {Mapped().data() + m_offset, m_offset};
}

void StreamBuffer::Commit() {
	if (Usage() != MemoryUsage::Download && m_mapped_size != 0) {
		Flush(m_offset, m_mapped_size);
	}

	m_offset += m_mapped_size;
	const auto tick = Scheduler().CurrentTick();
	if (m_current_watch_cursor != 0 && m_current_watches[m_current_watch_cursor - 1].tick == tick) {
		m_current_watches[m_current_watch_cursor - 1].upper_bound = m_offset;
		return;
	}
	if (m_current_watch_cursor + 1 >= m_current_watches.size()) {
		m_current_watches.resize(m_current_watches.size() + WATCHES_RESERVE_CHUNK);
	}
	auto& watch       = m_current_watches[m_current_watch_cursor++];
	watch.upper_bound = m_offset;
	watch.tick        = tick;
}

StreamBuffer::Download StreamBuffer::MapDownload(uint64_t size, uint64_t alignment) {
	if (const auto [mapped, offset] = Map(size, alignment); mapped != nullptr) {
		Commit();
		return {this, mapped, offset, nullptr};
	}
	auto owner = std::make_unique<Buffer>(Graphics(), Scheduler(), Usage(), 0, AllFlags, size);
	return {owner.get(), owner->Mapped().data(), 0, std::move(owner)};
}

uint64_t StreamBuffer::Copy(const void* source, uint64_t size, uint64_t alignment) {
	EXIT_IF(source == nullptr);
	const auto [data, offset] = Map(size, alignment);
	EXIT_IF(data == nullptr);
	std::memcpy(data, source, static_cast<size_t>(size));
	Commit();
	return offset;
}

bool StreamBuffer::WaitPendingOperations(const std::vector<Watch>& watches,
                                         std::optional<size_t>     invalidation_mark,
                                         uint64_t requested_upper_bound, bool allow_wait,
                                         size_t& wait_cursor, uint64_t& wait_bound) {
	if (!invalidation_mark.has_value()) {
		return true;
	}
	while (requested_upper_bound > wait_bound && wait_cursor < *invalidation_mark) {
		const auto& watch = watches[wait_cursor];
		if (!Scheduler().IsFree(watch.tick) && !allow_wait) {
			return false;
		}
		{
			PerfDiag::ScopedWaitReason scope(PerfDiag::WaitReason::StreamWrap);
			Scheduler().Wait(watch.tick);
		}
		if (Usage() == MemoryUsage::Download) {
			Scheduler().WaitPriorityOperations(watch.tick);
		}
		wait_bound = watch.upper_bound;
		++wait_cursor;
	}
	return true;
}

} // namespace Libs::Graphics
