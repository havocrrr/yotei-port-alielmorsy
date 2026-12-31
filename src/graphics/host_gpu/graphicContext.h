#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICCONTEXT_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICCONTEXT_H_

#include "common/abi.h"
#include "common/common.h"
#include "common/longFrames.h"
#include "common/threads.h"
#include "graphics/host_gpu/vulkanCommon.h" // IWYU pragma: export

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <future>
#include <map>
#include <mutex>
#include <optional>
#include <queue>
#include <span>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>
#include <vk_mem_alloc.h>

namespace Libs::Graphics {

struct VulkanImage;

inline constexpr uint32_t VULKAN_TARGET_API_VERSION = VK_API_VERSION_1_3;

struct GraphicContext {
	vk::Instance                       instance                              = nullptr;
	vk::DebugUtilsMessengerEXT         debug_messenger                       = nullptr;
	vk::PhysicalDevice                 physical_device                       = nullptr;
	vk::PhysicalDeviceProperties       physical_device_properties            = {};
	vk::PhysicalDeviceMemoryProperties physical_device_memory_properties     = {};
	vk::Device                         device                                = nullptr;
	VmaAllocator                       allocator                             = nullptr;
	bool                               memory_budget_ext_enabled             = false;
	bool                               memory_priority_enabled               = false;
	bool                               compute_subgroup_size_control_enabled = false;
	bool                               shader_image_int64_atomics_enabled    = false;
	bool                               attachment_feedback_loop_enabled      = false;
	bool                               depth_bias_control_enabled            = false; // With exact force-UNORM.
	// A pipeline may name color targets that a draw does not bind.
	bool                               unused_attachments_enabled            = false;
	bool                               pipeline_cache_control_enabled        = false;
	bool                               provoking_vertex_last_enabled         = false;
	bool                               maintenance8_enabled                  = false;
	bool                               robust_buffer_access_enabled          = false;
	bool                               native_f16_enabled                    = false;
	bool                               vulkan_memory_model_enabled           = false;
	bool                               ray_query_enabled                     = false;
	bool                               r8_srgb_views                         = false;
	bool                               r8g8_srgb_views                       = false;
	bool                               r4g4b4a4_render_targets               = false;
	bool                               conditional_rendering_enabled         = false;
	bool                               sampler_filter_minmax_enabled         = false;
	bool                               draw_indirect_count_enabled           = false;
	bool                               occlusion_queries_enabled             = false;
	bool                               occlusion_query_precise_enabled       = false;
	bool                               low_latency2_enabled                  = false;
	bool                               supports_block_texel_view              = false;
	bool                                      mesh_shader_enabled                   = false;
	vk::PhysicalDeviceMeshShaderPropertiesEXT mesh_shader_properties                = {};
	uint32_t                           subgroup_size                         = 0;
	uint32_t                           min_subgroup_size                     = 0;
	uint32_t                           max_subgroup_size                     = 0;
	uint32_t                           max_push_descriptors                  = 0;
	uint32_t                           device_clock_period_ps                = 0;
	vk::DescriptorSetLayout            image_heap_layout                     = nullptr;
	Common::Mutex                      queue_mutex;
	uint32_t                           queue_family = static_cast<uint32_t>(-1);
	vk::Queue                          queue        = nullptr;
	// Dedicated async compute family/queue when available; falls back to `queue` otherwise.
	uint32_t                           compute_queue_family        = static_cast<uint32_t>(-1);
	vk::Queue                          compute_queue               = nullptr;
	Common::Mutex                      compute_queue_mutex;
	bool                               has_dedicated_compute_queue = false;
	// Whether the renderer submits to it, see KYTY_ASYNC_COMPUTE.
	bool                               async_compute               = false;
	// A copy-only family's queue for buffer readbacks, or null.
	uint32_t                           transfer_queue_family = static_cast<uint32_t>(-1);
	vk::Queue                          transfer_queue        = nullptr;
	// The family's second queue, or null. A queue runs its submissions in order, so copies of
	// finished writes go here, past those that wait for the GPU.
	vk::Queue                          ready_transfer_queue  = nullptr;
	Common::Mutex                      transfer_queue_mutex;       // Protects transfer_queue.
	Common::Mutex                      ready_transfer_queue_mutex; // Protects ready_transfer_queue.

	[[nodiscard]] Common::Mutex& ComputeQueueMutex() noexcept {
		return has_dedicated_compute_queue ? compute_queue_mutex : queue_mutex;
	}
	// Partially resident buffers whose unbound ranges read zero, bound on `queue`.
	bool                               sparse_buffers_enabled = false;
	// Finest levels of large compressed textures that get no memory. 0 without sparse images.
	uint32_t                           skipped_texture_levels = 0;
	// Whether block-compressed textures share blocks of memory. With memory of its own for each, Windows
	// changes the card's address space all the time as they come and go, and the card's work and the
	// driver wait for each other then. KYTY_TEXTURE_BLOCKS=0 turns it off, and this for tests.
	bool                               texture_blocks = true;
	// Whether NVIDIA's render targets and storage images share blocks too, against the driver's wish.
	// KYTY_TARGET_BLOCKS=0 turns it off, and this for tests.
	bool                               target_blocks = true;
	// Whether those levels may lie over the memory of other textures, see CreateOverlaidImage.
	// KYTY_OVERLAID_LEVELS=0 turns it off, and this for tests.
	bool                               overlaid_levels = true;
	std::atomic<uint64_t>              overlaid_images {0}; // Made so far.
	std::atomic<uint64_t>              memories_made {0};   // VkDeviceMemory objects, for whatever.
	std::atomic<uint64_t>              measured_ns {0};     // Spent in MeasureLevels, by any thread.
	std::atomic<uint32_t>              measured_kinds {0};
	// Counts the binds of memory to such textures, and the semaphore signaled with the number of each.
	// The first submission of a scheduler after a bind waits for it, see CommandScheduler::Submit.
	std::atomic<uint64_t>              texture_binds {0};
	vk::Semaphore                      texture_bind_semaphore = nullptr; // Set before the first is counted.

	[[nodiscard]] const vk::PhysicalDeviceProperties& GetPhysicalDeviceProperties() const {
		return physical_device_properties;
	}

	[[nodiscard]] vk::FormatProperties GetFormatProperties(vk::Format format) const {
		std::scoped_lock lock(m_format_properties_mutex);
		auto [it, inserted] = m_format_properties.try_emplace(format);
		if (inserted) {
			physical_device.getFormatProperties(format, &it->second);
		}
		return it->second;
	}

	// Sampled views of format filter linearly, as guest samplers may.
	[[nodiscard]] bool SamplesFiltered(vk::Format format) const {
		constexpr vk::FormatFeatureFlags features =
		    vk::FormatFeatureFlagBits::eSampledImage |
		    vk::FormatFeatureFlagBits::eSampledImageFilterLinear;
		return (GetFormatProperties(format).optimalTilingFeatures & features) == features;
	}

	[[nodiscard]] vk::Result GetImageFormatProperties(vk::Format format, vk::ImageType type,
	                                                  vk::ImageTiling            tiling,
	                                                  vk::ImageUsageFlags        usage,
	                                                  vk::ImageCreateFlags       flags,
	                                                  vk::ImageFormatProperties* properties) const {
		using Key = std::tuple<vk::Format, vk::ImageType, vk::ImageTiling, vk::ImageUsageFlags,
		                       vk::ImageCreateFlags>;
		std::scoped_lock lock(m_image_format_properties_mutex);
		auto [it, inserted] =
		    m_image_format_properties.try_emplace(Key {format, type, tiling, usage, flags});
		if (inserted) {
			it->second.first = physical_device.getImageFormatProperties(format, type, tiling, usage,
			                                                            flags, &it->second.second);
		}
		if (properties != nullptr) {
			*properties = it->second.second;
		}
		return it->second.first;
	}

	[[nodiscard]] bool SupportsComputeWave64() const noexcept {
		return subgroup_size == 64u || compute_subgroup_size_control_enabled;
	}

	[[nodiscard]] vk::DeviceSize StorageMinAlignment() const {
		const auto alignment = physical_device_properties.limits.minStorageBufferOffsetAlignment;
		return alignment != 0 ? alignment : 1;
	}

	[[nodiscard]] bool CreateAllocator();
	void               DestroyAllocator();
	static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL UpscalerInstanceProcAddr(VkInstance instance,
	                                                                         const char* name);
	static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL UpscalerDeviceProcAddr(VkDevice    device,
	                                                                       const char* name);
	void               LogMemoryBudget() const;
	[[nodiscard]] bool CanReportMemoryUsage() const noexcept { return memory_budget_ext_enabled; }
	[[nodiscard]] uint64_t GetDeviceMemoryUsage() const;
	// What the caches compare with their budget: GetDeviceMemoryUsage without the system-memory
	// blocks the driver charges to the card, while system memory has room for them.
	[[nodiscard]] uint64_t GetCacheMemoryUsage() const;
	// Whether the process holds more of the card than Windows grants it, those blocks included.
	[[nodiscard]] bool     IsCardFull() const;
	// Whether copies of finished writes may not wait behind others (KYTY_READY_TRANSFER_QUEUE=0: off).
	[[nodiscard]] static bool     FinishedCopiesFirst();
	[[nodiscard]] static uint32_t TransferQueueCount(vk::PhysicalDevice device, uint32_t family);
	[[nodiscard]] uint64_t GetTotalMemoryBudget() const;
	// Bytes of host-heap blocks the host cannot map. NVIDIA charges them to the device heap.
	[[nodiscard]] uint64_t GetHiddenHostBlocks() const noexcept { return m_hidden_host_blocks; }
	// The first copy-only queue family, or -1. KYTY_TRANSFER_READBACK=0 hides it.
	[[nodiscard]] static uint32_t FindTransferQueueFamily(vk::PhysicalDevice device);
	// Whether `family` can bind sparse buffers whose unbound ranges read zero.
	// KYTY_SPARSE_BDA=0 turns them off.
	[[nodiscard]] static bool SupportsSparseBuffers(vk::PhysicalDevice device, uint32_t family);

	struct HeapUsage {
		uint64_t usage        = 0; // Whole process, as reported by VK_EXT_memory_budget.
		uint64_t budget       = 0;
		uint32_t allocations  = 0;
		uint64_t allocated    = 0; // Bytes in VMA allocations.
		uint64_t blocks       = 0; // Bytes in the VkDeviceMemory blocks holding them.
		bool     device_local = false;
	};
	[[nodiscard]] uint32_t GetHeapUsage(std::span<HeapUsage, VK_MAX_MEMORY_HEAPS> heaps) const;
	// Block-compressed textures beyond their share of device memory go to system memory, so that
	// render targets and buffers, which the GPU reads and writes far more, stay in device memory.
	[[nodiscard]] bool     CreateImage(const vk::ImageCreateInfo& info, VulkanImage& image,
	                                   bool texture = false);
	[[nodiscard]] bool     IsDeviceLocal(uint32_t memory_type) const {
		return static_cast<bool>(physical_device_memory_properties.memoryTypes[memory_type].propertyFlags &
		                         vk::MemoryPropertyFlagBits::eDeviceLocal);
	}
	// A compressed texture whose levels before first_level have no memory: writes to them are
	// dropped, so views must not read them. False if the device cannot do it, or not yet.
	[[nodiscard]] bool     CreateImageFromLevel(vk::ImageCreateInfo info, uint32_t first_level,
	                                            VulkanImage& image);
	// Format, width, height, levels, usage, flags and first level of a large texture.
	using LevelKind = std::array<uint32_t, 7>;
	struct LastBlocks { // Numbers of shared blocks at the end of a run, and their types of memory.
		uint32_t texture_type = 0;
		uint32_t textures     = 0;
		uint32_t other_type   = 0;
		uint32_t others       = 0;

		bool operator==(const LastBlocks&) const = default;
	};
	// As many of them as may be made ahead with that many bytes free on the card, and for textures in system memory.
	[[nodiscard]] static constexpr LastBlocks CapBlocks(LastBlocks last, uint64_t card, uint64_t host);
	// Before the card is busy: reads what earlier runs found out from the file, measures the usual kinds that
	// are missing there, and allocates the blocks that the last run needed (KYTY_FIRST_BLOCKS=0: not). An idle
	// card takes 0.1 s for all that, where one that draws stood still for seconds. Without a file, nothing
	// stays, and CreateImageFromLevel waits for kinds it does not know.
	void PrepareTextures(const std::filesystem::path& path, std::span<const LevelKind> usual);
	// At the end of a run, for the next one. No thread may create textures meanwhile.
	void SaveTextures();
	// Whether CreateImageFromLevel makes plain images, as fast as CreateImage, at all and for a kind.
	[[nodiscard]] bool     OverlaysLevels() const;
	[[nodiscard]] bool     OverlaysLevels(vk::Format format, vk::Extent3D extent, uint32_t levels) const;
	// Memory of the card in blocks that stay, for what takes at most half of one. Whenever memory is
	// allocated or freed, however little, Windows takes several steps of 16 ms, and the card stands still
	// meanwhile. KYTY_KEEP_BLOCKS=0 leaves it to VMA, which gives back every second block that gets empty.
	[[nodiscard]] VkResult AllocateInBlock(const VkMemoryRequirements& requirements,
	                                       VmaAllocation& allocation, VmaAllocationInfo& allocated);
	[[nodiscard]] bool     CreateBufferInBlock(const vk::BufferCreateInfo& info, VkBuffer& buffer,
	                                           VmaAllocation& allocation, VmaAllocationInfo& allocated);
	// Bytes in use of those blocks, and of the blocks.
	[[nodiscard]] std::pair<uint64_t, uint64_t> GetBlocks();
	// Bytes in use of the blocks that hold block-compressed textures, and of the blocks.
	[[nodiscard]] std::pair<uint64_t, uint64_t> GetTextureBlocks() const;
	void                   DeleteImage(VulkanImage& image);
	// Likewise views the GPU is done with, before what is deleted after them. The driver lets nobody
	// destroy one while it frees memory, for tens of milliseconds.
	void                   DeleteViews(std::vector<vk::ImageView> views);
	// Destroys a buffer the GPU is done with, as DeleteImage does. The driver takes long to free memory,
	// so another thread does it, and the caller waits only while too much is left to free.
	// KYTY_FREE_THREAD=0: the caller waits for it every time.
	void                   DeleteBuffer(vk::Buffer buffer, VmaAllocation allocation);
	// Until all that was deleted is freed.
	void                   WaitForFrees();
	// Before `size` bytes of the card are allocated that must not end up in system memory: over its
	// budget Windows moves memory there instead of failing, so what is being freed has to go first.
	void                   WaitForRoom(uint64_t size);
	// The result of `allocate`, which runs again after the frees if it fails.
	template <typename Function>
	[[nodiscard]] vk::Result Allocate(Function&& allocate) {
		auto result = [&] {
			const Common::LongFrames::Scope allocating(Common::LongFrames::Part::VideoMemory);
			return allocate();
		}();
		if (result != VK_SUCCESS) [[unlikely]] {
			const Common::LongFrames::Scope full(Common::LongFrames::Part::VideoMemoryFull);
			WaitForFrees();
			result = allocate();
		}
		return static_cast<vk::Result>(result);
	}
	// Of the shared blocks. What takes more than half of one gets memory of its own.
	static constexpr uint64_t MemoryBlockSize = 64ull << 20u;

	uint32_t screen_width  = 0;
	uint32_t screen_height = 0;

private:
	// Whether the card would be over its budget with `more` bytes.
	[[nodiscard]] bool                     IsOverBudget(int64_t more) const;
	[[nodiscard]] VmaAllocationCreateFlags DedicatedFlag(uint64_t size) const;
	void DescribeImage(const vk::ImageCreateInfo& info, const VmaAllocationInfo& allocated,
	                   bool texture, VulkanImage& image);

	// A plain image of the whole size whose levels before first_level have no memory of their own: they lie
	// over that of other textures in the same block, so nothing may read or write them. The others begin at
	// `begin` in the memory of a whole image, see FindLevels.
	[[nodiscard]] bool CreateOverlaidImage(const vk::ImageCreateInfo& info, uint32_t first_level,
	                                       uint64_t begin, VulkanImage& image);
	[[nodiscard]] VmaPool GetTexturePool(uint32_t type);
	using Levels = std::map<LevelKind, uint64_t>;
	// Where the levels from first_level on begin in the memory of such an image, or 0 if it cannot be one.
	// Nothing while another thread still finds it out.
	[[nodiscard]] std::optional<uint64_t> FindLevels(const vk::ImageCreateInfo& info, uint32_t first_level);
	// Adds the kinds, unless there is no memory for it now.
	void MeasureLevels(std::span<const LevelKind> kinds, Levels& levels);
	// False if there is no file or anything about it is odd.
	[[nodiscard]] bool ReadLevels(Levels& levels, LastBlocks& blocks) const;
	void               WriteLevels(const Levels& levels, const LastBlocks& blocks) const;
	void               ReserveBlocks(LastBlocks last);
	void               FreeMeasureBuffer();

	struct Freed {
		vk::Image     image      = nullptr; // Or a buffer.
		vk::Buffer    buffer     = nullptr;
		VmaAllocation allocation = nullptr;
		uint64_t      bind       = 0; // See VulkanImage::bind.
		uint64_t      size       = 0;
		uint64_t      device     = 0; // Bytes of the card that it surely gives back.
		std::vector<vk::ImageView> views {};
	};
	void TrimBlocks(); // Frees empty ones beyond a few.
	void Free(Freed freed);
	void FreeThread(const std::stop_token& stop);

	uint64_t              m_texture_device_limit = UINT64_MAX;
	std::atomic<uint64_t> m_texture_device_bytes {0};
	std::atomic<uint64_t> m_hidden_host_blocks {0};
	std::atomic<uint32_t> m_device_memories {0}; // Live VkDeviceMemory objects.
	mutable std::mutex                                 m_format_properties_mutex;
	mutable std::map<vk::Format, vk::FormatProperties> m_format_properties;
	mutable std::mutex                                 m_image_format_properties_mutex;
	mutable std::map<std::tuple<vk::Format, vk::ImageType, vk::ImageTiling, vk::ImageUsageFlags,
	                            vk::ImageCreateFlags>,
	                 std::pair<vk::Result, vk::ImageFormatProperties>>
	    m_image_format_properties;

	// GPU thread, as it creates the textures.
	Levels                m_levels;    // See FindLevels.
	std::future<Levels>   m_measuring; // The same with one more.
	std::filesystem::path m_levels_path;
	LastBlocks            m_last_blocks;
	// What MeasureLevels reads back into, one call at a time.
	vk::Buffer            m_measure_buffer = nullptr;
	VmaAllocation         m_measure_memory = nullptr;
	VmaAllocationInfo     m_measure_info {};
	uint64_t              m_measure_size = 0;
	std::array<std::atomic<VmaPool>, VK_MAX_MEMORY_TYPES> m_texture_pools {}; // By memory type.

	mutable std::mutex                        m_blocks_mutex;
	std::vector<std::pair<VmaPool, uint32_t>> m_blocks; // A pool with one block each, and its memory type.
	size_t                                    m_first_blocks = 0; // Made ahead. They stay while there is room.
	std::chrono::steady_clock::time_point     m_last_trim;        // Free thread.

	std::mutex                  m_free_mutex;
	std::condition_variable_any m_free_added;
	std::condition_variable     m_free_done;
	std::queue<Freed>           m_to_free; // The one being freed stays in front.
	uint64_t                    m_freeing_bytes = 0;
	std::atomic<uint64_t>       m_freeing_device_bytes {0}; // Still in the driver's usage.
	std::jthread                m_free_thread; // Last: it ends before what it uses.
};

struct VulkanImageState {
	vk::PipelineStageFlags2 pl_stage    = vk::PipelineStageFlagBits2::eAllCommands;
	vk::AccessFlags2        access_mask = vk::AccessFlagBits2::eNone;
	vk::ImageLayout         layout      = vk::ImageLayout::eUndefined;
	// Last used by a guest dispatch; those are ordered by CommandBuffer::BeginCompute.
	bool by_dispatch = false;
};

struct VulkanImage {
	// A move leaves the handles in its source, so take one with std::exchange(image, {}).
	VulkanImage()                         = default;
	VulkanImage(VulkanImage&&)            = default;
	VulkanImage& operator=(VulkanImage&&) = default;

	vk::Format                    format      = vk::Format::eUndefined;
	vk::ImageType                 image_type  = vk::ImageType::e2D;
	vk::Extent3D                  extent      = {1, 1, 1};
	uint32_t                      layers      = 1;
	uint32_t                      mip_levels  = 1;
	uint32_t                      first_level = 0; // The finest one with memory.
	uint32_t                      samples     = 1;
	vk::ImageUsageFlags           usage       = {};
	vk::ImageCreateFlags          flags       = {};
	vk::Image                     image       = nullptr;
	VulkanImageState              state;
	std::vector<VulkanImageState> subresource_states;
	VmaAllocation                allocation = nullptr;
	bool                         own_memory = false; // Not a part of a shared block.
	uint64_t                     texture_device_bytes = 0; // Counted against the textures' share.
	uint64_t                     bind = 0; // Of its memory, in GraphicContext::texture_binds, or 0.
};



} // namespace Libs::Graphics

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICCONTEXT_H_ */
