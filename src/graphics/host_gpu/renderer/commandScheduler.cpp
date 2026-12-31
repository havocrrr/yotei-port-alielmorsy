#include "graphics/host_gpu/renderer/commandScheduler.h"

#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/guestPause.h"
#include "common/longFrames.h"
#include "graphics/guest_gpu/burnProbe.h"
#include "graphics/guest_gpu/command_processor/guestMarkers.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/dispatchFast.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cardBurn.h"
#include "graphics/host_gpu/renderer/chunkTrace.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/passProbe.h"
#include "graphics/host_gpu/renderer/perfDiag.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/waitLog.h"

#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <format>
#include <functional>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>

namespace Libs::Graphics {

namespace {

[[nodiscard]] bool ReadSchedulerEnvFlag(const char* name) {
	const char* value = std::getenv(name);
	return value != nullptr && value[0] != '\0' && value[0] != '0';
}

[[nodiscard]] bool ReadSchedulerEnvFlagOff(const char* name) {
	const char* value = std::getenv(name);
	return value != nullptr && value[0] == '0';
}

[[nodiscard]] vk::PipelineStageFlags2 ToStageFlags2(vk::PipelineStageFlags stage) {
	return static_cast<vk::PipelineStageFlags2>(
	    static_cast<VkPipelineStageFlags2>(static_cast<VkPipelineStageFlags>(stage)));
}

struct QueuedSubmit {
	GraphicContext*                  graphics;
	void*                            scratch; // CommandScheduler::SubmitScratch*
	SubmitInfo                       submit;
	uint64_t                         tick;
	PageManager*                     pages;
	uint64_t                         closes; // PageManager::Closes() when the commands ended.
	bool                             compute; // On the compute queue.
	// Copies to staging memory that have to be made first, and whether the recording thread submits.
	UploadJobs*                      uploads  = nullptr;
	uint64_t                         upload_jobs = 0;
	bool                             recorded = false;
};
static_assert(std::is_trivially_copyable_v<QueuedSubmit>);

} // namespace

// Also called by the CommandRecorder's thread.
void CommandScheduler::QueueSubmit2(const void* data, const vk::CommandBuffer* buffers,
                                    uint32_t count) {
	const Common::LongFrames::Scope submitting(Common::LongFrames::Part::Submit);
	const auto& work = *static_cast<const QueuedSubmit*>(data);
	auto&       scratch = *static_cast<SubmitScratch*>(work.scratch);
	// Once the GPU is done, completion labels tell the guest of what it wrote.
	work.pages->FinishCloses(work.closes);
	if (work.uploads != nullptr) {
		work.uploads->FinishForSubmit(work.upload_jobs, !work.recorded);
	}

	scratch.cmd_infos.clear();
	scratch.cmd_infos.reserve(count);
	for (uint32_t i = 0; i < count; ++i) {
		if (buffers[i] != nullptr) {
			vk::CommandBufferSubmitInfo cmd_info {};
			cmd_info.commandBuffer = buffers[i];
			scratch.cmd_infos.push_back(cmd_info);
		}
	}

	scratch.wait_infos.clear();
	scratch.wait_infos.reserve(work.submit.num_wait_semaphores);
	for (uint32_t i = 0; i < work.submit.num_wait_semaphores; ++i) {
		vk::SemaphoreSubmitInfo wait_info {};
		wait_info.semaphore = work.submit.wait_semaphores[i];
		wait_info.value     = work.submit.wait_ticks[i];
		wait_info.stageMask = ToStageFlags2(work.submit.wait_stages[i]);
		scratch.wait_infos.push_back(wait_info);
	}

	scratch.signal_infos.clear();
	scratch.signal_infos.reserve(work.submit.num_signal_semaphores);
	for (uint32_t i = 0; i < work.submit.num_signal_semaphores; ++i) {
		vk::SemaphoreSubmitInfo signal_info {};
		signal_info.semaphore = work.submit.signal_semaphores[i];
		signal_info.value     = work.submit.signal_ticks[i];
		signal_info.stageMask = vk::PipelineStageFlagBits2::eAllCommands;
		scratch.signal_infos.push_back(signal_info);
	}

	vk::SubmitInfo2 submit_info {};
	submit_info.waitSemaphoreInfoCount = static_cast<uint32_t>(scratch.wait_infos.size());
	submit_info.pWaitSemaphoreInfos =
	    scratch.wait_infos.empty() ? nullptr : scratch.wait_infos.data();
	submit_info.commandBufferInfoCount = static_cast<uint32_t>(scratch.cmd_infos.size());
	submit_info.pCommandBufferInfos =
	    scratch.cmd_infos.empty() ? nullptr : scratch.cmd_infos.data();
	submit_info.signalSemaphoreInfoCount = static_cast<uint32_t>(scratch.signal_infos.size());
	submit_info.pSignalSemaphoreInfos =
	    scratch.signal_infos.empty() ? nullptr : scratch.signal_infos.data();

	vk::Result result;
	{
		auto&             graphics = *work.graphics;
		Common::LockGuard lock(work.compute ? graphics.ComputeQueueMutex() : graphics.queue_mutex);
		result = (work.compute ? graphics.compute_queue : graphics.queue)
		             .submit2(1, &submit_info, nullptr);
	}
	if (result != vk::Result::eSuccess) {
		EXIT("vkQueueSubmit2 failed: %s, tick=%" PRIu64 ", buffers=%u\n",
		     vk::to_string(result).c_str(), work.tick, count);
	}
}

static thread_local CommandScheduler* g_deferred_callback_scheduler = nullptr;

CommandScheduler::CommandPool::PoolSlot
CommandScheduler::CommandPool::CreateSlot(vk::CommandPoolCreateFlags flags) {
	EXIT_IF(m_queue_family == static_cast<uint32_t>(-1));
	PoolSlot                  slot {};
	vk::CommandPoolCreateInfo create {};
	create.queueFamilyIndex = m_queue_family;
	create.flags            = flags;
	const auto result       = m_graphics.device.createCommandPool(&create, nullptr, &slot.pool);
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess || slot.pool == nullptr);
	GrowSlot(slot);
	return slot;
}

void CommandScheduler::CommandPool::GrowSlot(PoolSlot& slot) {
	const auto first = slot.buffers.size();
	const auto add   = first == 0 ? InitialSlotBuffers : first;
	slot.buffers.resize(first + add);

	vk::CommandBufferAllocateInfo allocate {};
	allocate.commandPool        = slot.pool;
	allocate.level              = vk::CommandBufferLevel::ePrimary;
	allocate.commandBufferCount = static_cast<uint32_t>(add);
	EXIT_IF(m_graphics.device.allocateCommandBuffers(&allocate, slot.buffers.data() + first) !=
	        vk::Result::eSuccess);
}

CommandScheduler::CommandPool::CommandPool(GraphicContext& graphics, MasterSemaphore& master,
                                           uint32_t queue_family, bool use_slots, bool recorded)
    : m_graphics(graphics), m_master(master), m_queue_family(queue_family), m_use_slots(use_slots),
      m_recorded(recorded) {
	EXIT_IF(queue_family == static_cast<uint32_t>(-1));
	if (m_use_slots) {
		m_slots.reserve(InitialSlots);
		for (size_t i = 0; i < InitialSlots; ++i) {
			m_slots.push_back(CreateSlot(vk::CommandPoolCreateFlagBits::eTransient));
		}
		return;
	}
	vk::CommandPoolCreateInfo create {};
	create.queueFamilyIndex = queue_family;
	create.flags            = vk::CommandPoolCreateFlagBits::eTransient |
	                          vk::CommandPoolCreateFlagBits::eResetCommandBuffer;
	const auto result       = graphics.device.createCommandPool(&create, nullptr, &m_pool);
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess || m_pool == nullptr);
}

CommandScheduler::CommandPool::~CommandPool() {
	if (m_use_slots) {
		for (auto& slot: m_slots) {
			if (slot.pool != nullptr) {
				m_graphics.device.destroyCommandPool(slot.pool, nullptr);
			}
		}
		return;
	}
	m_graphics.device.destroyCommandPool(m_pool, nullptr);
}

size_t CommandScheduler::CommandPool::Grow() {
	const auto first = m_ticks.size();
	m_ticks.resize(first + GrowStep);
	m_buffers.resize(first + GrowStep);

	vk::CommandBufferAllocateInfo allocate {};
	allocate.commandPool        = m_pool;
	allocate.level              = vk::CommandBufferLevel::ePrimary;
	allocate.commandBufferCount = static_cast<uint32_t>(GrowStep);
	EXIT_IF(m_graphics.device.allocateCommandBuffers(&allocate, m_buffers.data() + first) !=
	        vk::Result::eSuccess);
	return first;
}

void CommandScheduler::CommandPool::AdvanceFrameSlot(uint64_t submitted_tick) {
	if (!m_use_slots) {
		return;
	}
	auto& current = m_slots[m_active_slot];
	if (current.next == 0) {
		return;
	}
	current.last_tick = std::max(current.last_tick, submitted_tick);

	auto       gpu_tick  = m_master.KnownGpuTick();
	const auto find_free = [this, &gpu_tick]() -> std::optional<size_t> {
		for (size_t offset = 1; offset <= m_slots.size(); ++offset) {
			const size_t candidate = (m_active_slot + offset) % m_slots.size();
			if (m_slots[candidate].last_tick == 0 || gpu_tick >= m_slots[candidate].last_tick) {
				return candidate;
			}
		}
		return std::nullopt;
	};

	auto found = find_free();
	if (!found) {
		m_master.Refresh();
		gpu_tick = m_master.KnownGpuTick();
		found    = find_free();
	}
	if (!found) {
		if (m_slots.size() < MaxSlots) {
			m_slots.push_back(CreateSlot(vk::CommandPoolCreateFlagBits::eTransient));
			found = m_slots.size() - 1;
		} else {
			// All slots are in-flight and at cap: wait for the oldest submitted slot so we
			// never leak pools or deadlock (every slot's last_tick <= submitted_tick).
			size_t   oldest_idx  = 0;
			uint64_t oldest_tick = UINT64_MAX;
			for (size_t i = 0; i < m_slots.size(); ++i) {
				if (m_slots[i].last_tick < oldest_tick) {
					oldest_tick = m_slots[i].last_tick;
					oldest_idx  = i;
				}
			}
			m_master.Wait(oldest_tick);
			found = oldest_idx;
		}
	}

	m_active_slot = *found;
	auto& next    = m_slots[m_active_slot];
	if (next.next > 0) {
		if (m_recorded) {
			CommandRecorder::ResetCommandPool(m_graphics.device, next.pool);
		} else {
			const auto reset_result =
			    m_graphics.device.resetCommandPool(next.pool, vk::CommandPoolResetFlags {});
			EXIT_NOT_IMPLEMENTED(reset_result != vk::Result::eSuccess);
		}
		next.next = 0;
	}
	next.last_tick = 0;
}

void CommandScheduler::CommandPool::MaybeAdvanceSlot(uint64_t submitted_tick) {
	if (m_use_slots && m_slots[m_active_slot].next >= MaxBuffersPerSlot) {
		AdvanceFrameSlot(submitted_tick);
	}
}

vk::CommandBuffer CommandScheduler::CommandPool::Commit() {
	if (m_use_slots) {
		auto& slot = m_slots[m_active_slot];
		if (slot.next >= slot.buffers.size()) {
			GrowSlot(slot);
		}
		slot.last_tick = std::max(slot.last_tick, m_master.CurrentTick());
		return slot.buffers[slot.next++];
	}
	auto       gpu_tick = m_master.KnownGpuTick();
	const auto search   = [this, &gpu_tick](size_t begin, size_t end) -> std::optional<size_t> {
		for (size_t index = begin; index < end; ++index) {
			if (gpu_tick >= m_ticks[index]) {
				m_ticks[index] = m_master.CurrentTick();
				return index;
			}
		}
		return std::nullopt;
	};

	auto found = search(m_hint, m_ticks.size());
	if (!found) {
		m_master.Refresh();
		gpu_tick = m_master.KnownGpuTick();
		found    = search(m_hint, m_ticks.size());
	}
	if (!found) {
		found = search(0, m_hint);
	}
	if (!found) {
		found           = Grow();
		m_ticks[*found] = m_master.CurrentTick();
	}

	m_hint = (*found + 1) % m_ticks.size();
	return m_buffers[*found];
}

bool CommandScheduler::InDeferredOperation() noexcept {
	return g_deferred_callback_scheduler != nullptr;
}

CommandScheduler::CommandScheduler(RenderContext& context, GraphicContext& graphics)
    : m_master(graphics), m_context(context), m_graphics(graphics),
      m_coalesce_submit(ReadSchedulerEnvFlag("KYTY_COALESCE_SUBMIT")),
      m_pool_reuse(!ReadSchedulerEnvFlagOff("KYTY_POOL_REUSE") &&
                   this == &context.GetCommandScheduler()),
      m_early_submit(!ReadSchedulerEnvFlagOff("KYTY_EARLY_SUBMIT") && !m_coalesce_submit),
      m_recorded(CommandRecorder::Enabled() && this == &context.GetCommandScheduler()),
      m_command_pool(graphics, m_master, graphics.queue_family, m_pool_reuse, m_recorded),
      m_command(*this), m_gpu_timer(*this),
      m_priority_thread([this](std::stop_token stop) { PriorityOperationsThread(stop); }),
      m_async_command(*this) {
	m_pending_buffers.reserve(8);
	m_submit_scratch.cmd_infos.reserve(8);
	m_submit_scratch.wait_infos.reserve(SubmitInfo::MaxSemaphores);
	m_submit_scratch.signal_infos.reserve(SubmitInfo::MaxSemaphores);
	m_retire_scratch.reserve(32);
}

CommandScheduler::~CommandScheduler() {
	Shutdown();
}

GpuTimer::~GpuTimer() {
	m_scheduler.Graphics().device.destroyQueryPool(m_pool, nullptr);
	m_scheduler.Graphics().device.destroyQueryPool(m_async_pool, nullptr);
}

bool GpuTimer::ProfileEnabled() {
	static const bool enabled = ReadSchedulerEnvFlag("KYTY_GPU_PROFILE") && !GroupsEnabled();
	return enabled;
}

bool GpuTimer::GroupsEnabled() {
	static const bool enabled = [] {
		const auto* value = std::getenv("KYTY_GPU_PROFILE");
		return value != nullptr && value[0] == '2';
	}();
	return enabled;
}

void GpuTimer::BeginBuffer() {
	// Only the statistics and SubmitTrial read the times.
	if (!PerfDiag::g_enabled && g_submit_in_pass != 3) {
		return;
	}
	auto& graphics = m_scheduler.Graphics();
	if (m_spans == 0) {
		const auto families = graphics.physical_device.getQueueFamilyProperties();
		if (families[graphics.queue_family].timestampValidBits < 64) {
			return; // Shorter counters wrap.
		}
		m_spans = ProfileEnabled() || GroupsEnabled() ? SpansPerRun : 1;
		const vk::QueryPoolCreateInfo info {.queryType  = vk::QueryType::eTimestamp,
		                                    .queryCount = Blocks * m_spans * 2};
		RequireVulkanSuccess(graphics.device.createQueryPool(&info, nullptr, &m_pool),
		                     "create GPU timestamp queries");
	}
	auto& block = m_blocks[m_next];
	if (block.tick != 0) {
		Collect();
	}
	if (block.tick != 0) {
		m_skipped++;
		return;
	}
	const auto command = m_scheduler.Buffer().Native();
	const auto first   = m_next * m_spans * 2;
	command.resetQueryPool(m_pool, first, m_spans * 2);
	command.writeTimestamp(vk::PipelineStageFlagBits::eTopOfPipe, m_pool, first);
	block.spans.assign(1, {});
	s_between = 0;
	s_groups  = GroupsEnabled() ? this : nullptr;
	m_open    = true;
	m_recording_since = std::chrono::steady_clock::now();
	m_spent_before    = SpentNs();
}

GpuTimer::Spent GpuTimer::SpentNs() {
	Spent spent {};
	for (size_t i = 0; i < spent.size(); ++i) {
		spent[i] = PerfDiag::GetStats().gpu_thread_ns[i].load(std::memory_order_relaxed);
	}
	return spent;
}

void GpuTimer::EndBuffer(bool waits) {
	if (!m_open) {
		return;
	}
	m_open   = false;
	s_groups = nullptr;
	m_scheduler.EndRendering();
	auto& block = m_blocks[m_next];
	m_scheduler.Buffer()
	    .Handle(PerfDiag::ComputeBarrier::Submit)
	    .writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, m_pool, m_next * m_spans * 2 + 1);
	block.spans[0].between = std::exchange(s_between, 0u);
	block.tick             = m_scheduler.CurrentTick();
	block.waits            = waits;
	block.recorded         = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
	                                                   std::chrono::steady_clock::now() - m_recording_since)
	                                                   .count());
	block.spent            = SpentNs();
	for (size_t i = 0; i < block.spent.size(); ++i) {
		block.spent[i] -= m_spent_before[i];
	}
	m_next                 = (m_next + 1) % Blocks;
}

// KYTY_GPU_LABELS=1 names each draw and dispatch by shader hash for Nsight Graphics.
static bool LabelsEnabled() {
	static const bool enabled = ReadSchedulerEnvFlag("KYTY_GPU_LABELS");
	return enabled;
}

void GpuTimer::NoteGroup() {
	if (s_between == 0) {
		BeginGroup(0, 0); // Ends the group before the copies.
	} else {
		m_blocks[m_next].spans.back().detail += std::exchange(s_detail, {});
	}
}

// The barrier before it is recorded, so its timestamp comes when the work before is done.
void GpuTimer::BeginGroup(uint64_t shader, uint64_t number) {
	auto& spans = m_blocks[m_next].spans;
	if (spans.size() >= m_spans) {
		s_detail.clear();
		return;
	}
	const auto span = static_cast<uint32_t>(spans.size());
	auto&      group = spans.emplace_back();
	group.shader     = shader;
	group.between    = std::exchange(s_between, 0u);
	group.cause      = std::exchange(s_cause, PerfDiag::ComputeBarrier::Count);
	group.queue      = m_scheduler.GuestQueue();
	group.detail     = std::exchange(s_detail, {});
	s_parted         = false;
	if (shader != 0) {
		group.uses.push_back({shader, 1, number});
		if (g_guest_markers) {
			group.detail += " \"" + GuestMarkers::Current() + "\"";
		}
	}
	m_scheduler.Buffer().Native().writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, m_pool,
	                                              (m_next * m_spans + span) * 2);
}

// First the buffer: tick, microseconds without work before it, own microseconds. Then its groups:
// microseconds until the next, kind (C copies, D dispatches, R draws), guest queue, cause of the
// barrier and work before it, and shader*times/number of each use.
void GpuTimer::ListGroups(const Block& block, const std::vector<uint64_t>& times) const {
	const auto period = m_scheduler.Graphics().physical_device_properties.limits.timestampPeriod;
	const auto us     = [&](uint64_t from, uint64_t to) {
		return to > from ? static_cast<double>(to - from) * period / 1e3 : 0.0;
	};
	std::string text = std::format("GROUPS {} {:.1f} {:.1f}\n", block.tick,
	                               us(m_last_end, times[0]), us(times[0], times[1]));
	for (size_t i = 1; i < block.spans.size(); ++i) {
		const auto& span  = block.spans[i];
		const auto  end   = i + 1 < block.spans.size() ? times[(i + 1) * 2] : times[1];
		const auto  cause = static_cast<size_t>(span.cause);
		text += std::format(" {:.1f} {} q{} {} {:x}", us(times[i * 2], end),
		                    span.uses.empty() ? 'C' : (span.compute ? 'D' : 'R'), span.queue,
		                    cause < PerfDiag::kComputeBarrierNames.size()
		                        ? PerfDiag::kComputeBarrierNames[cause] : "-", span.between);
		for (const auto& use: span.uses) {
			text += std::format(" {:x}*{}/{}", use.shader, use.count, use.number);
		}
		text += span.detail;
		text += '\n';
	}
	std::fwrite(text.data(), 1, text.size(), stderr);
}

uint32_t GpuTimer::BeginSpan(uint64_t shader, bool compute, uint64_t number, bool joins) {
	if (LabelsEnabled()) {
		char name[24];
		std::snprintf(name, sizeof(name), "0x%016llx", static_cast<unsigned long long>(shader));
		const auto text = g_guest_markers ? GuestMarkers::Current() + " " + name : std::string {name};
		vk::DebugUtilsLabelEXT label {};
		label.pLabelName = text.c_str();
		m_scheduler.Buffer().Native().beginDebugUtilsLabelEXT(&label);
	}
	if (this == s_groups) [[unlikely]] {
		const auto& last = m_blocks[m_next].spans.back();
		if (last.uses.empty() || last.compute != compute || s_between != 0 ||
		    (compute ? !joins || s_parted : last.uses.back().number != number)) {
			if (m_blocks[m_next].spans.size() >= m_spans) {
				m_untimed++;
				return 0;
			}
			BeginGroup(shader, number);
			m_blocks[m_next].spans.back().compute = compute;
			return 0;
		}
		auto& uses = m_blocks[m_next].spans.back().uses;
		if (uses.back().shader == shader && uses.back().number == number) {
			uses.back().count++;
		} else {
			uses.push_back({shader, 1, number});
		}
		return 0;
	}
	if (!m_open || m_blocks[m_next].spans.size() >= m_spans) {
		m_untimed += ProfileEnabled() ? 1u : 0u;
		return 0;
	}
	auto&      spans = m_blocks[m_next].spans;
	const auto span  = static_cast<uint32_t>(spans.size());
	spans.push_back({shader, std::exchange(s_between, 0u), compute});
	if (g_guest_markers) [[unlikely]] {
		spans.back().marker = GuestMarkers::Current();
	}
	m_scheduler.Buffer().Native().writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, m_pool,
	                                              (m_next * m_spans + span) * 2);
	return span;
}

void GpuTimer::EndSpan(uint32_t span) {
	if (LabelsEnabled()) {
		m_scheduler.Buffer().Native().endDebugUtilsLabelEXT();
	}
	if (span != 0) {
		m_scheduler.Buffer().Native().writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe,
		                                              m_pool, (m_next * m_spans + span) * 2 + 1);
	}
}

void GpuTimer::Collect() {
	std::vector<uint64_t> times;
	for (; m_blocks[m_oldest].tick != 0 && m_scheduler.IsFree(m_blocks[m_oldest].tick);
	     m_oldest = (m_oldest + 1) % Blocks) {
		auto& block = m_blocks[m_oldest];
		times.resize(block.spans.size() * 2);
		const auto read = [&](uint32_t query, uint32_t count) -> bool {
			const auto result = m_scheduler.Graphics().device.getQueryPoolResults(
			    m_pool, m_oldest * m_spans * 2 + query, count, count * sizeof(uint64_t),
			    &times[query], sizeof(uint64_t), vk::QueryResultFlagBits::e64);
			if (result == vk::Result::eNotReady) {
				return false;
			}
			RequireVulkanSuccess(result, "read GPU timestamps");
			return true;
		};
		if (GroupsEnabled()) [[unlikely]] {
			// The end queries of groups are never written.
			if (!read(0, 2)) {
				return;
			}
			constexpr uint32_t BuffersPerList = 400; // About five frames, at every tenth statistics.
			if (m_prints % 10 == 9 && m_listed < BuffersPerList) {
				for (uint32_t i = 2; i < times.size(); i += 2) {
					if (!read(i, 1)) {
						return;
					}
				}
				m_listed++;
				ListGroups(block, times);
			}
		} else {
			if (!read(0, static_cast<uint32_t>(times.size()))) {
				return;
			}
		}
		const auto idle_since = m_last_end;
		// A submission can start before the last one ends, so count the overlap once.
		const auto begin = std::max(times[0], m_last_end);
		m_busy += times[1] > begin ? times[1] - begin : 0;
		if (idle_since != 0 && times[0] > idle_since) {
			// The gap ends with the submission's way to the card, before which lies its recording.
			const auto period = m_scheduler.Graphics().physical_device_properties.limits.timestampPeriod;
			const auto gap    = static_cast<double>(times[0] - idle_since) * period / 1e6;
			m_gaps++;
			if (block.waits) {
				m_gap_compute += gap;
			} else {
				const auto all    = std::max(static_cast<double>(block.recorded) / 1e6, 1e-6);
				const auto during = std::min(gap, all);
				auto       rest   = during;
				for (size_t i = 0; i < block.spent.size(); ++i) {
					const auto part = std::min(rest, during * static_cast<double>(block.spent[i]) / 1e6 / all);
					m_gap_spent[i] += part;
					rest -= part;
				}
				m_gap_recorded += rest;
				m_gap_handover += gap - during;
			}
		}
		auto done = begin;
		const auto until = [&](uint64_t time) {
			const auto ticks = time > done ? time - done : 0;
			done += ticks;
			return ticks;
		};
		m_last_end = std::max(m_last_end, times[1]);
		m_buffers++;
		for (size_t index = 1; index < block.spans.size() && !GroupsEnabled(); ++index) {
			const auto& span = block.spans[index];
			m_between[span.between] += until(times[index * 2]);
			const auto own = until(times[index * 2 + 1]);
			for (auto* total: {&m_shaders[span.shader], &m_stages[span.compute ? 1 : 0]}) {
				total->first += own;
				total->second++;
			}
			if (g_guest_markers) {
				auto& total = m_markers[span.marker];
				total.first += own;
				total.second++;
			}
		}
		if (ProfileEnabled()) {
			m_between[block.spans[0].between] += until(times[1]);
		}
		if (m_async_pool != nullptr) [[unlikely]] {
			CollectAsync(block, times[0], times[1], idle_since);
		}
		block.tick = 0;
	}
}

void GpuTimer::BeginAsync(vk::CommandBuffer command) {
	auto& graphics = m_scheduler.Graphics();
	if (m_spans == 0 || m_async_untimed) {
		return;
	}
	if (m_async_pool == nullptr) {
		const auto families = graphics.physical_device.getQueueFamilyProperties();
		if (families[graphics.compute_queue_family].timestampValidBits < 64) {
			m_async_untimed = true;
			return;
		}
		const vk::QueryPoolCreateInfo info {.queryType  = vk::QueryType::eTimestamp,
		                                    .queryCount = AsyncBlocks * 2};
		RequireVulkanSuccess(graphics.device.createQueryPool(&info, nullptr, &m_async_pool),
		                     "create GPU timestamp queries");
	}
	if (m_async_ticks[m_async_next] != 0) {
		Collect();
	}
	m_async_open = m_async_ticks[m_async_next] == 0;
	if (m_async_open) {
		command.resetQueryPool(m_async_pool, m_async_next * 2, 2);
		command.writeTimestamp(vk::PipelineStageFlagBits::eTopOfPipe, m_async_pool, m_async_next * 2);
	}
}

void GpuTimer::EndAsync(vk::CommandBuffer command, uint64_t tick) {
	if (!std::exchange(m_async_open, false) || tick == 0) {
		return;
	}
	command.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, m_async_pool, m_async_next * 2 + 1);
	m_async_ticks[m_async_next] = tick;
	m_async_next                = (m_async_next + 1) % AsyncBlocks;
}

// After the graphics part of a tick, which is done with both parts: what earlier compute work ran beside
// it, then the compute part, which began after it.
void GpuTimer::CollectAsync(const Block& block, uint64_t begin, uint64_t end, uint64_t idle_since) {
	std::erase_if(m_async_spans, [&](const auto& span) { return span.second <= idle_since; });
	const auto counted = std::max(begin, idle_since);
	for (const auto& [first, last]: m_async_spans) {
		const auto from = std::max(first, counted);
		const auto to   = std::min(last, end);
		m_async_beside += to > from ? to - from : 0;
	}
	if (block.waits && begin > idle_since) {
		m_async_waited += begin - idle_since;
	}
	while (m_async_ticks[m_async_oldest] != 0 && m_async_ticks[m_async_oldest] < block.tick) {
		m_async_ticks[m_async_oldest] = 0; // The graphics part of that tick was not timed.
		m_async_oldest                = (m_async_oldest + 1) % AsyncBlocks;
	}
	if (m_async_ticks[m_async_oldest] != block.tick) {
		return;
	}
	std::array<uint64_t, 2> times {};
	const auto              result = m_scheduler.Graphics().device.getQueryPoolResults(
        m_async_pool, m_async_oldest * 2, 2, sizeof(times), times.data(), sizeof(uint64_t),
        vk::QueryResultFlagBits::e64);
	if (result == vk::Result::eNotReady) {
		return;
	}
	RequireVulkanSuccess(result, "read GPU timestamps");
	const auto after = std::max(end, m_async_spans.empty() ? 0 : m_async_spans.back().second);
	m_async_busy += times[1] > times[0] ? times[1] - times[0] : 0;
	m_async_change += times[0] > after ? times[0] - after : 0;
	if (times[1] >= times[0]) {
		m_async_spans.emplace_back(times[0], times[1]);
	}
	m_async_ticks[m_async_oldest] = 0;
	m_async_oldest                = (m_async_oldest + 1) % AsyncBlocks;
}

// busy above is that of the graphics queue. The card's is the sum of both without what ran side by side.
void GpuTimer::PrintAsync(FILE* out, double frames) {
	if (!m_scheduler.Graphics().async_compute) {
		return;
	}
	const auto period = m_scheduler.Graphics().physical_device_properties.limits.timestampPeriod;
	const auto ms = [&](uint64_t ticks) { return static_cast<double>(ticks) * period / 1e6 / frames; };
	auto&      stats = PerfDiag::GetStats();
	const auto take  = [&](PerfDiag::Counter& value) {
		return static_cast<double>(value.exchange(0, std::memory_order_relaxed)) / frames;
	};
	const auto signals = take(stats.async_signals);
	const auto held    = take(stats.async_signal_ns) / 1e6;
	const auto passed  = take(stats.async_barrier_waits);
	const auto early   = take(stats.async_idle_releases);
	std::fprintf(out,
	             "  ASYNC_COMPUTE per frame: submits=%.2f dispatches=%.1f busy=%.2f ms, %.2f of it beside "
	             "graphics work | change of queue %.3f ms | graphics waited %.2f ms, asked by: page table "
	             "%.2f, same guest queue %.2f, copy %.2f | signals held %.2f, %.2f ms each | waits made barriers %.2f, "
	             "stores released early while idle %.2f\n",
	             take(stats.async_submits), take(stats.async_dispatches), ms(m_async_busy),
	             ms(m_async_beside), ms(m_async_change), ms(m_async_waited),
	             take(stats.async_waits[static_cast<size_t>(PerfDiag::AsyncWait::Table)]),
	             take(stats.async_waits[static_cast<size_t>(PerfDiag::AsyncWait::Queue)]),
	             take(stats.async_waits[static_cast<size_t>(PerfDiag::AsyncWait::Copy)]), signals,
	             signals != 0.0 ? held / signals : 0.0, passed, early);
	std::fprintf(out, "  CARD_BUSY with both queues: %.2f ms/frame\n",
	             ms(m_busy + m_async_busy - std::min(m_async_beside, m_async_busy)));
	m_async_busy = m_async_beside = m_async_change = m_async_waited = 0;
}

// Of what is not printed yet, with both queues.
double GpuTimer::BusyMs() const {
	const auto period = m_scheduler.Graphics().physical_device_properties.limits.timestampPeriod;
	return static_cast<double>(m_busy + m_async_busy - std::min(m_async_beside, m_async_busy)) * period / 1e6;
}

double GpuTimer::CardBusyMs() {
	if (m_spans != 0) {
		Collect();
	}
	return m_busy_printed_ms + BusyMs();
}

void GpuTimer::Print(FILE* out, double seconds, uint64_t frames) {
	if (m_spans == 0) {
		return;
	}
	Collect();
	m_prints++;
	m_listed          = 0;
	const auto period = m_scheduler.Graphics().physical_device_properties.limits.timestampPeriod;
	const auto ms     = [&](uint64_t ticks) { return static_cast<double>(ticks) * period / 1e6; };
	const auto busy   = ms(m_busy);
	std::fprintf(out,
	             "  GPU_TIME: busy=%.1f ms/s (%.1f ms/frame) | submits=%.1f/s (avg %.2f ms/submit) | "
	             "untimed=%llu\n",
	             busy / seconds, frames != 0 ? busy / static_cast<double>(frames) : 0.0,
	             static_cast<double>(m_buffers) / seconds,
	             m_buffers != 0 ? busy / static_cast<double>(m_buffers) : 0.0,
	             static_cast<unsigned long long>(m_skipped));
	const auto  per     = static_cast<double>(std::max<uint64_t>(frames, 1));
	const auto  spent   = SpentNs();
	const auto  before  = std::exchange(m_spent_printed, spent);
	const auto  all     = [&] {
		double sum = m_gap_compute + m_gap_recorded + m_gap_handover;
		for (const auto part: m_gap_spent) sum += part;
		return sum;
	}();
	// What the GPU thread did in a gap is taken from the shares in the whole recording of what ended it.
	std::fprintf(out,
	             "  CARD_GAPS per frame, graphics queue: %.1f, together %.2f ms: waiting for the compute queue "
	             "%.2f, recording what came next %.2f, on its way %.2f",
	             static_cast<double>(m_gaps) / per, all / per, m_gap_compute / per, m_gap_recorded / per,
	             m_gap_handover / per);
	constexpr std::array names {"without a list", "all lists stopped", "waiting inside a packet",
	                            "serving other threads"};
	static_assert(names.size() == std::tuple_size_v<Spent>);
	for (size_t i = 0; i < names.size(); ++i) {
		std::fprintf(out, ", GPU thread %s %.2f", names[i], m_gap_spent[i] / per);
	}
	std::fprintf(out, " | GPU thread in all:");
	for (size_t i = 0; i < names.size(); ++i) {
		std::fprintf(out, "%s %s %.2f ms", i == 0 ? "" : ",", names[i],
		             static_cast<double>(spent[i] - before[i]) / 1e6 / per);
	}
	std::fprintf(out, "\n");
	m_gap_spent   = {};
	m_gap_compute = m_gap_recorded = m_gap_handover = 0;
	m_gaps                                          = 0;
	m_busy_printed_ms += BusyMs();
	PrintAsync(out, per);
	if (!m_shaders.empty()) {
		const auto per_frame = [&](uint64_t ticks) {
			return frames != 0 ? ms(ticks) / static_cast<double>(frames) : ms(ticks);
		};
		std::fprintf(out,
		             "  GPU_SPLIT ms/frame (adds up to busy): draws %.2f in %u, dispatches %.2f in %u, "
		             "untimed spans %llu\n",
		             per_frame(m_stages[0].first), m_stages[0].second, per_frame(m_stages[1].first),
		             m_stages[1].second, static_cast<unsigned long long>(m_untimed));
		std::vector<std::pair<uint64_t, uint32_t>> between;
		for (const auto& [work, ticks]: m_between) between.emplace_back(ticks, work);
		std::ranges::sort(between, std::greater {});
		constexpr std::array names {"buffer copies", "image uploads", "image readbacks",
		                            "image copies",  "clears",        "ray tracing"};
		for (const auto& [ticks, work]: between) {
			std::string label = work == 0 ? "barriers only" : "";
			for (uint32_t bit = 0; bit < names.size(); ++bit) {
				if ((work >> bit & 1u) == 0) continue;
				if (!label.empty()) label += " + ";
				label += names[bit];
			}
			std::fprintf(out, "    between: %7.2f %s\n", per_frame(ticks), label.c_str());
		}
		std::vector<std::pair<uint64_t, uint64_t>> top; // Ticks, shader.
		for (const auto& [shader, time]: m_shaders) {
			top.emplace_back(time.first, shader);
		}
		std::ranges::sort(top, std::greater {});
		uint64_t rest = 0;
		for (size_t index = 40; index < top.size(); ++index) rest += top[index].first;
		std::fprintf(out, "  GPU_PROFILE of %zu shaders, %.2f ms/frame in those not listed:\n", top.size(),
		             per_frame(rest));
		top.resize(std::min<size_t>(top.size(), 40));
		for (const auto& [ticks, shader]: top) {
			std::fprintf(out, "    0x%016llx: %7.2f ms/frame in %u spans\n",
			             static_cast<unsigned long long>(shader),
			             per_frame(ticks),
			             m_shaders[shader].second);
		}
	}
	if (!m_markers.empty()) {
		std::vector<std::pair<std::pair<uint64_t, uint32_t>, std::string_view>> top;
		for (const auto& [path, time]: m_markers) top.emplace_back(time, path);
		std::ranges::sort(top, std::greater {});
		std::fprintf(out, "  GPU_MARKERS: %zu paths, draws and dispatches without what lies between them:\n",
		             top.size());
		top.resize(std::min<size_t>(top.size(), 60));
		for (const auto& [time, path]: top) {
			std::fprintf(out, "    %7.2f ms/frame in %u spans: %.*s\n", ms(time.first) / per, time.second,
			             static_cast<int>(path.size()), path.data());
		}
	}
	m_busy = m_buffers = m_skipped = m_untimed = 0;
	m_stages                                   = {};
	m_between.clear();
	m_shaders.clear();
	m_markers.clear();
}

void CommandScheduler::Shutdown() {
	{
		std::unique_lock lock(m_operation_mutex);
		if (m_operation_state == OperationState::Closed) {
			return;
		}
		if (g_deferred_callback_scheduler == this) {
			EXIT_IF(m_operation_state == OperationState::Open);
			// A priority callback cannot join its own runner, while a normal callback can be
			// executing inside the shutdown owner's final PopPendingOperations. The owning
			// thread will finish shutdown after this callback returns.
			return;
		}
		if (m_operation_state == OperationState::Draining) {
			m_operation_available.wait(
			    lock, [this] { return m_operation_state == OperationState::Closed; });
			return;
		}
		m_operation_state = OperationState::Draining;
	}
	if (!m_command.IsInvalid() || !m_pending_buffers.empty()) {
		Submit();
	}
	m_master.Wait(CurrentTick() - 1);
	StopAfterCompute();
	PopPendingOperations();
	DrainPriorityOperations();
	m_priority_thread.request_stop();
	m_operation_available.notify_all();
	if (m_priority_thread.joinable()) {
		m_priority_thread.join();
	}
	{
		std::lock_guard lock(m_operation_mutex);
		EXIT_IF(!m_pending_operations.empty() || !m_priority_operations.empty() ||
		        m_priority_active_tick != 0);
		m_operation_state = OperationState::Closed;
	}
	m_operation_available.notify_all();
}

void CommandScheduler::Begin(HW::Context& registers, HW::UserConfig& user_config,
                             HW::Shader& shaders) {
	{
		std::lock_guard lock(m_operation_mutex);
		EXIT_IF(m_operation_state != OperationState::Open);
	}
	m_command.Bind(registers, user_config, shaders);

	if (m_command.IsInvalid()) {
		BeginNext();
	}
}

void CommandScheduler::Flush() {
	SubmitInfo submit;
	Flush(submit);
}

void CommandScheduler::Flush(SubmitInfo& submit) {
	Submit(submit);
	BeginNext();
}

void CommandScheduler::FlushFrame() {
	m_pass_change_submits = 0;
	const auto tick = Submit();
	m_command_pool.AdvanceFrameSlot(tick);
	if (m_async_pool != nullptr) {
		m_async_pool->AdvanceFrameSlot(tick);
	}
	BeginNext();
}

void CommandScheduler::QueueBuffer() {
	if (!m_coalesce_submit) {
		Flush();
		return;
	}
	EXIT_IF(m_command.IsInvalid());
	m_gpu_timer.EndBuffer();
	m_command.End();
	m_pending_buffers.push_back(m_command.m_buffer);
	m_command.m_buffer = nullptr;
	BeginNext();
}

bool CommandScheduler::HoldsWork() {
	// Without early submissions nobody counts the draws and dispatches of the tick.
	if (!m_early_submit || m_work_tick == CurrentTick() || m_command.m_touched || m_async_open ||
	    !m_pending_buffers.empty() || !m_first_barriers.empty() || !m_first_copies.empty()) {
		return true;
	}
	std::lock_guard lock(m_operation_mutex);
	const auto      waits = [&](const auto& operations) {
		return !operations.empty() && operations.back().tick == CurrentTick();
	};
	return waits(m_pending_operations) || waits(m_priority_operations);
}

void CommandScheduler::CountWork(bool pass_change) {
	static const uint32_t WorkPerCheck = [] {
		const char* env = std::getenv("KYTY_EARLY_SUBMIT_WORK");
		if (env == nullptr || env[0] == '\0') {
			return 16u;
		}
		return static_cast<uint32_t>(std::clamp(std::atoi(env), 1, 1024));
	}();
	// The next submission takes up the pass again. Every pass loads and stores its targets, so that
	// costs only time, for which more has to be recorded first.
	const uint32_t WorkInPass = std::max<uint32_t>(32u, WorkPerCheck);
	const bool in_passes = g_submit_in_pass == 1 || (g_submit_in_pass == 3 && m_trial_cuts);
	// KYTY_SUBMIT_AHEAD=1: submits once the card works on the last submission, not only after it.
	static const bool ahead = ReadSchedulerEnvFlag("KYTY_SUBMIT_AHEAD");
	m_work_count++;
	if (PassProbe::s_active && PassProbe::TakesCut()) [[unlikely]] {
		Flush();
	}
	if (!m_early_submit) {
		if (WaitLog::g_enabled) [[unlikely]] {
			WaitLog::NoteItem();
		}
		return;
	}
	if (const auto tick = CurrentTick(); m_work_tick != tick) {
		m_work_tick  = tick;
		m_work       = 0;
		m_work_check = WorkPerCheck;
	}
	const bool in_pass        = m_command.OpenPass() != 0;
	const bool between_passes = in_pass && pass_change && g_submit_between_passes &&
	                            m_pass_change_submits < s_max_pass_change_submits &&
	                            m_work >= 16u;
	if (between_passes ||
	    (m_work >= m_work_check && (!in_pass || (in_passes && m_work >= WorkInPass)))) {
		const auto before =
		    ahead && m_work_tick > 2 && (between_passes || m_work >= WorkInPass) ? 2u : 1u;
		// While dispatches are recorded for the compute queue, that one counts too.
		if (m_async_open ? IsFree(m_work_tick - before) : IsGraphicsDone(m_work_tick - before)) {
			auto& stats = PerfDiag::GetStats();
			stats.idle_submits.fetch_add(1, std::memory_order_relaxed);
			stats.pass_submits.fetch_add(in_pass && !between_passes ? 1 : 0,
			                             std::memory_order_relaxed);
			if (between_passes) {
				m_pass_change_submits++;
				stats.submits_between_passes.fetch_add(1, std::memory_order_relaxed);
			}
			const auto draw_tick = DrawTick();
			const auto bda_tick  = BdaTick();
			const bool bda_known = m_command.m_bda_tick == draw_tick;
			const bool followed  = m_command.m_bda_followed;
			Flush();
			m_work_tick = CurrentTick();
			m_idle_from = bda_tick;
			m_idle_tick = m_work_tick;
			if (in_pass && !between_passes) {
				m_cut_from = draw_tick;
				m_cut_tick = m_work_tick;
			}
			// For PrepareComputeBda. The check mode looks again and counts what was left waiting.
			if (bda_known) {
				m_command.m_bda_tick = DrawTick();
				if (g_keep_bda_window != 2) [[likely]] {
					m_command.m_bda_followed = followed;
				}
			}
			m_work = 0;
		}
		if (!between_passes) {
			m_work_check = m_work + WorkPerCheck;
		}
	}
	// After the submission above: this draw or dispatch goes into the next one.
	if (WaitLog::g_enabled) [[unlikely]] {
		WaitLog::NoteItem();
	}
	m_work++;
}

void CommandScheduler::EndTrialFrame() {
	m_pass_change_submits = 0;
	if (g_submit_in_pass != 3) [[likely]] {
		return;
	}
	using Common::DebugCounters::Counter;
	const auto& stats = PerfDiag::GetStats();
	m_trial_cuts = m_trial.EndFrame(
	    SubmitTrial::Clock::now(),
	    {.card_busy_ms = m_gpu_timer.CardBusyMs(),
	     .bda_ms       = static_cast<double>(stats.bda_sync_ns.load(std::memory_order_relaxed)) / 1e6,
	     .write_faults = stats.write_faults.load(std::memory_order_relaxed),
	     .submits      = Common::DebugCounters::Get(Counter::QueueSubmits),
	     .paused_ns    = Common::GuestPause::PausedInAllNs()});
}

void CommandScheduler::SubmitRecorded() {
	constexpr uint32_t MinimumWork = 1;
	// KYTY_FEWER_HOT_SUBMITS=1: not while more than one submission is ahead of it; CountWork submits it
	// once the GPU gets there. In a heavy place of Ghost of Yotei that left 55 of 370 per frame, but the
	// waits for the results got longer and the frames no shorter, so it is off.
	static const bool fewer = [] {
		const char* env = std::getenv("KYTY_FEWER_HOT_SUBMITS");
		return env == nullptr || env[0] != '0';
	}();
	if (m_early_submit && m_work_tick == CurrentTick() && m_work >= MinimumWork &&
	    (!fewer || m_work_tick < 2 || IsFree(m_work_tick - 2))) {
		PerfDiag::GetStats().hot_submits.fetch_add(1, std::memory_order_relaxed);
		Flush();
	}
}

void CommandScheduler::Finish() {
	CheckActive();
	if (!m_command.IsInvalid() || !m_pending_buffers.empty()) {
		Submit();
	}
	const auto wait_tick = CurrentTick() - 1;
	{
		PerfDiag::ScopedWaitReasonIfUnknown scope(PerfDiag::WaitReason::Finish);
		m_master.Wait(wait_tick);
	}
	m_command_pool.AdvanceFrameSlot(wait_tick);
	BeginNext();
	PopPendingOperations();
}

void CommandScheduler::Wait(uint64_t tick) {
	WaitTick(tick, false);
}

void CommandScheduler::WaitFinished(uint64_t tick) {
	WaitTick(tick, true);
}

void CommandScheduler::WaitTick(uint64_t tick, bool finished) {
	const auto wait = [&] { finished ? m_master.WaitFinished(tick) : m_master.Wait(tick); };
	EXIT_IF(tick > CurrentTick());
	if (tick == CurrentTick()) {
		CheckActive();
		// A stream-buffer wrap can wait while a draw is being prepared through a reference to
		// Current(). The wrapper stays stable while its pooled Vulkan buffer is retired. Deferred
		// resources are released only at the next GPU operation boundary.
		const auto submitted_tick = Submit();
		EXIT_IF(submitted_tick != tick);
		wait();
		BeginNext();
	} else {
		wait();
	}
}

void CommandScheduler::PopPendingOperations() {
	if (g_deferred_callback_scheduler == this) {
		return;
	}
	const CommandRecorder::FinishedWork finished(m_recorded);
	std::lock_guard                     retire_lock(m_retire_mutex);

	TakeOperations(m_master.KnownGpuTick());
	// The known tick can be old, so what is left may be finished too. Refresh outside
	// m_operation_mutex, so that QueueOperation and PriorityOperationsThread never wait for the driver.
	if (m_first_pending.load(std::memory_order_relaxed) != 0) {
		m_master.Refresh();
		TakeOperations(m_master.KnownGpuTick());
	}
	RunTakenOperations();
}

void CommandScheduler::PopBeforeWork() {
	constexpr uint32_t CallsPerRefresh = 16;
	const auto         first           = m_first_pending.load(std::memory_order_relaxed);
	if (first == 0 || first == CurrentTick()) {
		return;
	}
	if (!m_master.IsFree(first)) [[likely]] {
		if (++m_pop_calls % CallsPerRefresh != 0) [[likely]] {
			return;
		}
		m_master.Refresh();
	}
	auto tick = m_master.KnownGpuTick();
	{
		std::lock_guard lock(m_operation_mutex);
		const auto      priority = m_priority_active_tick != 0       ? m_priority_active_tick
		                           : !m_priority_operations.empty() ? m_priority_operations.front().tick
		                                                             : UINT64_MAX;
		tick                     = std::min(tick, priority - 1u);
	}
	if (tick < first || g_deferred_callback_scheduler == this) {
		return;
	}
	const CommandRecorder::FinishedWork finished(m_recorded);
	std::lock_guard                     retire_lock(m_retire_mutex);
	TakeOperations(tick);
	RunTakenOperations();
}

void CommandScheduler::TakeOperations(uint64_t tick) {
	std::lock_guard lock(m_operation_mutex);
	while (!m_pending_operations.empty() && m_pending_operations.front().tick <= tick) {
		m_retire_scratch.push_back(std::move(m_pending_operations.front()));
		m_pending_operations.pop();
	}
	m_first_pending.store(m_pending_operations.empty() ? 0 : m_pending_operations.front().tick,
	                      std::memory_order_relaxed);
}

void CommandScheduler::RunTakenOperations() {
	if (m_retire_scratch.empty()) {
		return;
	}
	WaitPriorityOperations(m_retire_scratch.back().tick); // Queued in the order of their ticks.
	for (auto& op: m_retire_scratch) {
		RunOperation(std::move(op.callback));
	}
	m_retire_scratch.clear();
}

void CommandScheduler::DeferOperation(Common::UniqueFunction<void>&& operation) {
	QueueOperation(std::move(operation), false);
}

void CommandScheduler::DeferPriorityOperation(Common::UniqueFunction<void>&& operation) {
	QueueOperation(std::move(operation), true);
}

void CommandScheduler::QueueOperation(Common::UniqueFunction<void>&& operation, bool priority) {
	CheckActive();
	EXIT_IF(!operation);
	std::unique_lock lock(m_operation_mutex);
	if (m_operation_state == OperationState::Open) {
		auto& queue = priority ? m_priority_operations : m_pending_operations;
		queue.push({std::move(operation), CurrentTick()});
		if (!priority && queue.size() == 1) {
			m_first_pending.store(queue.front().tick, std::memory_order_relaxed);
		}
		lock.unlock();
		if (priority) {
			m_operation_available.notify_one();
		}
		return;
	}
	if (g_deferred_callback_scheduler != this) {
		m_operation_available.wait(lock,
		                           [this] { return m_operation_state == OperationState::Closed; });
	}
	lock.unlock();
	operation();
}

bool CommandScheduler::HasPendingPriorityOperations() {
	std::lock_guard lock(m_operation_mutex);
	return !m_priority_operations.empty() || m_priority_active_tick != 0;
}

void CommandScheduler::PriorityOperationsThread(std::stop_token stop) {
	if (this == &m_context.GetCommandScheduler()) {
		Common::LongFrames::Watch(Common::LongFrames::Who::Completion);
	}
	const CommandRecorder::FinishedWork finished(m_recorded);
	while (!stop.stop_requested()) {
		PendingOperation operation;
		{
			std::unique_lock lock(m_operation_mutex);
			m_operation_available.wait(lock, [this, &stop] {
				return stop.stop_requested() || !m_priority_operations.empty();
			});
			if (stop.stop_requested()) {
				return;
			}
			operation = std::move(m_priority_operations.front());
			m_priority_operations.pop();
			m_priority_active_tick = operation.tick;
		}
		if (const auto delay = s_priority_delay_us.load(std::memory_order_relaxed); delay != 0) [[unlikely]] {
			std::this_thread::sleep_for(std::chrono::microseconds(delay));
		}
		{
			PerfDiag::ScopedWaitReason scope(PerfDiag::WaitReason::PriorityThread);
			// Its signals do not depend on what earlier ticks still have on the compute queue.
			m_master.WaitFinished(operation.tick);
		}
		if (!stop.stop_requested()) {
			RunOperation(std::move(operation.callback));
		}
		{
			std::lock_guard lock(m_operation_mutex);
			m_priority_active_tick = 0;
		}
		m_operation_available.notify_all();
	}
}

void CommandScheduler::DrainPriorityOperations() {
	EXIT_IF(g_deferred_callback_scheduler == this);
	std::unique_lock lock(m_operation_mutex);
	m_operation_available.wait(
	    lock, [this] { return m_priority_operations.empty() && m_priority_active_tick == 0; });
}

void CommandScheduler::WaitPriorityOperations(uint64_t tick) {
	EXIT_IF(g_deferred_callback_scheduler == this);
	std::unique_lock lock(m_operation_mutex);
	const auto done = [this, tick] {
		const bool active_before_or_at =
		    m_priority_active_tick != 0 && m_priority_active_tick <= tick;
		const bool queued_before_or_at =
		    !m_priority_operations.empty() && m_priority_operations.front().tick <= tick;
		return !active_before_or_at && !queued_before_or_at;
	};
	if (!done()) {
		const PerfDiag::GpuThreadScope scope(PerfDiag::GpuThreadTime::Wait);
		const Common::LongFrames::Scope waiting(PerfDiag::CardPart());
		m_operation_available.wait(lock, done);
	}
}

void CommandScheduler::RunOperation(Common::UniqueFunction<void>&& operation) {
	auto* previous                = g_deferred_callback_scheduler;
	g_deferred_callback_scheduler = this;
	operation();
	g_deferred_callback_scheduler = previous;
}

bool CommandScheduler::IsFree(uint64_t tick) {
	if (m_master.IsFree(tick)) {
		return true;
	}
	m_master.Refresh();
	return m_master.IsFree(tick);
}

bool CommandScheduler::IsFinished(uint64_t tick) {
	if (m_master.IsFinished(tick)) {
		return true;
	}
	m_master.Refresh();
	return m_master.IsFinished(tick);
}

bool CommandScheduler::IsGraphicsDone(uint64_t tick) {
	if (m_master.KnownGraphicsTick() >= tick) {
		return true;
	}
	m_master.Refresh();
	return m_master.KnownGraphicsTick() >= tick;
}

void CommandScheduler::CheckActive() const {
	EXIT_IF(!Active());
}

CommandBuffer& CommandScheduler::Current() {
	EXIT_IF(m_command.IsInvalid());
	if (m_follows && !m_hoists) [[unlikely]] {
		WaitForCompute(PerfDiag::AsyncWait::Queue);
	}
	// What is recorded here knows nothing of the placed buffers.
	if (m_foreign) [[unlikely]] {
		m_foreign = false;
		(void)m_command.SyncAll(PerfDiag::ComputeBarrier::Submit);
	}
	m_own = true;
	return m_command;
}

void CommandScheduler::PlaceBuffers(std::span<const ChunkBuffers::Buffer> buffers) {
	CheckActive();
	EXIT_IF(m_command.IsInvalid());
	if (buffers.empty()) {
		return;
	}
	// As any command of this guest queue, they follow its dispatches on the compute queue.
	if (m_follows) [[unlikely]] {
		WaitForCompute(PerfDiag::AsyncWait::Queue);
	}
	m_command.EndRendering();
	if (m_own) {
		m_own = false;
		(void)m_command.SyncAll(PerfDiag::ComputeBarrier::Submit);
	}
	// A buffer without commands stays open and goes behind these. The first of a submission may hold the
	// timer's start, which has to stay ahead of them.
	if (m_command.m_touched || (m_pending_buffers.empty() && m_gpu_timer.Timing())) {
		m_command.End();
		m_pending_buffers.push_back(std::exchange(m_command.m_buffer, nullptr));
		OpenBuffer(false);
	}
	for (const auto& buffer: buffers) {
		m_pending_buffers.push_back(buffer.command);
		m_placed.push_back(buffer);
	}
	m_foreign = true;
}

CommandBuffer& CommandScheduler::Buffer() {
	EXIT_IF(m_command.IsInvalid());
	return m_command;
}

void CommandScheduler::BeginList(uint32_t guest_queue) {
	m_guest_queue = guest_queue;
	if (ChunkTrace::g_enabled) [[unlikely]] {
		ChunkTrace::Queue(guest_queue);
	}
	m_follows     = m_async_tick != 0 && guest_queue == m_async_queue;
}

bool CommandScheduler::UsesComputeQueue() const noexcept {
	return m_graphics.async_compute && !m_coalesce_submit;
}

CommandBuffer& CommandScheduler::OpenCompute() {
	if (m_async_open) [[likely]] {
		return m_async_command;
	}
	EXIT_IF(!UsesComputeQueue());
	if (m_async_tick != 0 && m_async_queue != m_guest_queue) {
		// Only one guest queue's order is kept.
		WaitForCompute(PerfDiag::AsyncWait::Queue);
	}
	if (RecordedGraphics()) {
		// Earlier work goes to the card now. The tick then holds only what these dispatches need.
		Flush();
	}
	if (m_async_pool == nullptr) {
		m_async_pool = std::make_unique<CommandPool>(
		    m_graphics, m_master, m_graphics.compute_queue_family, m_pool_reuse, m_recorded);
	}
	m_async_command.m_buffer = m_async_pool->Commit();
	if (m_recorded) {
		CommandRecorder::RouteBeside(m_async_command.m_buffer);
	}
	m_async_command.Begin();
	m_gpu_timer.BeginAsync(m_async_command.m_buffer);
	m_async_command.m_touched = false;
	m_async_queue             = m_guest_queue;
	m_async_open              = true;
	m_follows                 = true;
	return m_async_command;
}

void CommandScheduler::WaitForCompute(PerfDiag::AsyncWait cause) {
	if (RecordsCompute()) {
		Flush();
	}
	if (m_async_tick != 0) {
		if (!IsFinished(m_async_tick)) {
			PerfDiag::GetStats().async_waits[static_cast<size_t>(cause)].fetch_add(
			    1, std::memory_order_relaxed);
			if (RecordedGraphics()) {
				Flush(); // What is recorded already does not have to wait.
			}
		}
		// Also if they are done: the wait makes what they wrote visible to the graphics queue.
		m_graphics_wait = std::exchange(m_async_tick, 0);
	}
	m_follows = m_async_open;
}

bool CommandScheduler::ComputeBehind() {
	if (!m_graphics.async_compute || m_guest_queue != m_async_queue) [[likely]] {
		return false;
	}
	return RecordsCompute() || HoldsSignals() || !IsFinished(m_async_last);
}

bool CommandScheduler::TakesCompute() {
	return UsesComputeQueue() && (m_guest_queue == m_async_queue ||
	                              (!RecordsCompute() && !HoldsSignals() && IsFinished(m_async_last)));
}

void CommandScheduler::AfterCompute(Common::UniqueFunction<void>&& store, uint64_t address,
                                    uint64_t size, Common::UniqueFunction<void>&& interrupt,
                                    std::optional<uint64_t> value) {
	m_held_stores.push_back({std::move(store), address, size, std::chrono::steady_clock::now(), value});
	const bool all_work = static_cast<bool>(interrupt);
	auto       run      = [this, until = m_stores_run + m_held_stores.size(),
	                       interrupt = std::move(interrupt)] {
		RunHeldStores(until);
		if (interrupt) {
			interrupt();
		}
		m_after_count.fetch_sub(1, std::memory_order_release);
	};
	m_after_count.fetch_add(1, std::memory_order_relaxed);
	QueueAfterCompute(std::move(run), all_work);
}

void CommandScheduler::RunHeldStores(uint64_t until) {
	while (m_stores_run < until) {
		const auto store = std::move(m_held_stores.front());
		m_held_stores.pop_front();
		m_stores_run++;
		store.run();
		const auto held  = std::chrono::steady_clock::now() - store.since;
		auto&      stats = PerfDiag::GetStats();
		stats.async_signals.fetch_add(1, std::memory_order_relaxed);
		stats.async_signal_ns.fetch_add(
		    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(held).count()),
		    std::memory_order_relaxed);
	}
}

bool CommandScheduler::HoldsStore(uint64_t address, uint64_t size) const {
	return std::ranges::any_of(m_held_stores, [&](const auto& store) {
		return address < store.address + store.size && store.address < address + size;
	});
}

std::optional<uint64_t> CommandScheduler::HeldValue(uint64_t address, uint64_t size) const {
	// All held stores are from that guest queue, see TakesCompute.
	if (m_guest_queue != m_async_queue) {
		return std::nullopt;
	}
	const HeldStore* found = nullptr;
	for (const auto& store: m_held_stores) {
		if (address < store.address + store.size && store.address < address + size) {
			if (found != nullptr) {
				return std::nullopt;
			}
			found = &store;
		}
	}
	if (found == nullptr || !found->value || address < found->address ||
	    address + size > found->address + found->size) {
		return std::nullopt;
	}
	return *found->value >> (8u * (address - found->address));
}

void CommandScheduler::BarrierCompute() {
	// A submitted buffer of that queue ended with a barrier for what follows it, see Submit.
	if (RecordsCompute()) {
		(void)m_async_command.SyncAll(PerfDiag::ComputeBarrier::Command);
	}
}

size_t CommandScheduler::HeldLabels() const {
	return static_cast<size_t>(
	    std::ranges::count_if(m_held_stores, [](const auto& store) { return store.size != 0; }));
}

void CommandScheduler::ReleaseStores() {
	WaitForCompute(PerfDiag::AsyncWait::Queue);
	// The dispatches may not have reached the driver yet, which closes the pages they write.
	m_context.GetPageManager().FinishCloses();
	RunHeldStores(m_stores_run + m_held_stores.size());
}

void CommandScheduler::ResumeAfterCompute(Common::UniqueFunction<void>&& operation) {
	QueueAfterCompute(std::move(operation), false);
}

void CommandScheduler::QueueAfterCompute(Common::UniqueFunction<void>&& operation, bool all_work) {
	const auto compute = RecordsCompute() ? CurrentTick() : m_async_last;
	const auto tick    = all_work ? CurrentTick() : compute;
	if (!m_after_thread.joinable()) {
		m_after_thread = std::jthread([this](std::stop_token stop) { AfterComputeThread(stop); });
	}
	{
		std::lock_guard lock(m_after_mutex);
		m_after_compute.push({{std::move(operation), tick}, compute});
	}
	m_after_available.notify_one();
}

void CommandScheduler::StopAfterCompute() {
	if (m_after_thread.joinable()) {
		m_after_thread.request_stop();
		m_after_thread.join();
	}
	m_after_count.store(0, std::memory_order_relaxed);
}

void CommandScheduler::AfterComputeThread(std::stop_token stop) {
	for (;;) {
		AfterOperation next;
		{
			std::unique_lock lock(m_after_mutex);
			// Once stopped, what is left still runs: all ticks are done then.
			if (!m_after_available.wait(lock, stop, [this] { return !m_after_compute.empty(); })) {
				return;
			}
			next = std::move(m_after_compute.front());
			m_after_compute.pop();
		}
		// A later tick can be done before the dispatches.
		m_master.WaitFinished(next.compute_tick);
		m_master.WaitFinished(next.tick);
		m_context.SendToGpu(std::move(next.callback));
	}
}

CommandBuffer& CommandScheduler::BeginCommand() {
	EXIT_IF(!m_command.IsInvalid());
	OpenBuffer(true);
	return m_command;
}

void CommandScheduler::OpenBuffer(bool times) {
	m_command.m_buffer = m_command_pool.Commit();
	if (m_recorded) {
		CommandRecorder::Route(m_command.m_buffer);
	}
	m_command.Begin();
	m_dynamic_state.Invalidate();
	if (times) {
		m_gpu_timer.BeginBuffer();
	}
	m_command.m_touched = false;
}

uint64_t CommandScheduler::Submit(SubmitInfo submit) {
	const bool async = RecordsCompute();
	if (m_async_open) [[unlikely]] {
		// One without a dispatch is dropped.
		m_gpu_timer.EndAsync(m_async_command.Handle(PerfDiag::ComputeBarrier::Submit),
		                     async ? CurrentTick() : 0);
		m_async_command.End();
		m_async_open = false;
	}
	if (const auto done = m_master.KnownComputeTick(); done > m_async_waited) [[unlikely]] {
		// This wait is over already. It makes what the dispatches wrote visible to this queue, also if
		// later ones still run.
		m_graphics_wait = std::max(m_graphics_wait, done);
		m_async_tick    = done >= m_async_tick ? 0 : m_async_tick;
	}
	m_async_waited = std::max(m_async_waited, m_graphics_wait);
	if (m_graphics_wait != 0) [[unlikely]] {
		submit.AddWait(m_master.ComputeHandle(), m_graphics_wait);
	}
	if (const auto bind = m_graphics.texture_binds.load(std::memory_order_acquire); bind > m_bind_waited) {
		// Holds for all later work of this queue, and through its tick for the compute queue.
		submit.AddWait(m_graphics.texture_bind_semaphore, bind);
		m_bind_waited = bind;
	}
	if (!m_command.IsInvalid()) {
		if (m_command.OpenPass() != 0) {
			// The next submission can take up the pass with its targets in the same state, which gives no
			// barrier, and submissions alone do not order their attachments' loads after the stores here.
			m_command.EndRendering();
			(void)m_command.SyncAll(PerfDiag::ComputeBarrier::Submit);
		}
		if (BurnProbe::CardEnabled()) [[unlikely]] {
			BurnCard();
		}
		m_gpu_timer.EndBuffer(m_graphics_wait != 0 && !m_master.IsFinished(m_graphics_wait));
		m_command.End();
		m_pending_buffers.push_back(m_command.m_buffer);
		m_command.m_buffer = nullptr;
	}
	if (const auto first = RecordFirst(); first) {
		m_pending_buffers.insert(m_pending_buffers.begin(), first);
	}
	EXIT_IF(m_pending_buffers.empty() && submit.num_wait_semaphores == 0 &&
	        submit.num_signal_semaphores == 0);
	EXIT_IF(m_graphics.queue == nullptr);

	// Only one thread at a time submits a scheduler's work, so ticks follow the order of submission.
	if (async) [[unlikely]] {
		m_master.NoteCompute(CurrentTick());
	}
	const auto tick = m_master.NextTick();
	if (WaitLog::g_enabled) [[unlikely]] {
		if (this == &m_context.GetCommandScheduler()) {
			WaitLog::NoteSubmit(tick, m_master);
		}
	}
	submit.AddSignal(m_master.Handle(), tick);
	if (ChunkTrace::g_enabled) [[unlikely]] {
		ChunkTrace::Submit(tick, PerfDiag::WaitReasonName(PerfDiag::CurrentWaitReason()),
		                   PerfDiag::g_cp_opcode);
	}
	m_graphics_wait          = 0;
	auto&              pages = m_context.GetPageManager();
	const QueuedSubmit work {&m_graphics,
	                         &m_submit_scratch,
	                         submit,
	                         tick,
	                         &pages,
	                         pages.Closes(),
	                         false,
	                         m_upload_jobs,
	                         m_upload_jobs != nullptr ? m_upload_jobs->Requested() : 0u,
	                         m_recorded};
	if (m_recorded) {
		CommandRecorder::EnqueueSubmit(&QueueSubmit2, &work, sizeof(work), m_pending_buffers);
	} else {
		// A presented frame was drawn by the submissions before it.
		if (submit.after_recorded) {
			CommandRecorder::SyncQueue();
		}
		QueueSubmit2(&work, m_pending_buffers.data(),
		             static_cast<uint32_t>(m_pending_buffers.size()));
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::QueueSubmits);
	if (async) [[unlikely]] {
		SubmitInfo after;
		after.AddWait(m_master.Handle(), tick);
		after.AddSignal(m_master.ComputeHandle(), tick);
		const QueuedSubmit beside {
		    &m_graphics, &m_submit_scratch, after, tick, &pages, pages.Closes(), true};
		if (m_recorded) {
			CommandRecorder::EnqueueSubmit(&QueueSubmit2, &beside, sizeof(beside),
			                               {&m_async_command.m_buffer, 1});
		} else {
			QueueSubmit2(&beside, &m_async_command.m_buffer, 1);
		}
		PerfDiag::GetStats().async_submits.fetch_add(1, std::memory_order_relaxed);
		m_async_tick = m_async_last = tick;
	}
	m_async_command.m_buffer = nullptr;
	m_follows                = m_async_tick != 0 && m_guest_queue == m_async_queue;

	m_pending_buffers.clear();
	// Their pools wait for this tick.
	for (const auto& buffer: m_placed) {
		ChunkBuffers::Release(buffer, tick);
	}
	m_placed.clear();
	m_command_pool.MaybeAdvanceSlot(tick);
	if (async) {
		m_async_pool->MaybeAdvanceSlot(tick);
	}
	return tick;
}

void CommandScheduler::BurnCard() {
	if (!GuestGpu::IsGpuThread() || this != &m_context.GetCommandScheduler()) {
		return;
	}
	bool       shader  = false;
	const auto part_ns = BurnProbe::CardPartNs(shader);
	if (m_card_burn == nullptr) {
		if (part_ns == 0) {
			return;
		}
		m_card_burn = std::make_unique<CardBurn>(*this);
	}
	// Without a part it only reads the times of earlier ones. What it binds needs no restoring: the
	// buffer ends here, and the next one begins with nothing bound.
	m_card_burn->Record(part_ns != 0 ? m_command.Handle(PerfDiag::ComputeBarrier::Submit) : vk::CommandBuffer {},
	                    CurrentTick(), part_ns, shader);
}

void CommandScheduler::CopyFirst(vk::Buffer source, vk::Buffer destination,
                                 std::span<const vk::BufferCopy> regions, bool ordered) {
	if (regions.empty()) {
		return;
	}
	m_first_copies.push_back({source, destination, static_cast<uint32_t>(m_first_regions.size()),
	                          static_cast<uint32_t>(regions.size()), ordered});
	m_first_regions.insert(m_first_regions.end(), regions.begin(), regions.end());
	m_command.m_touched = true;
}

vk::CommandBuffer CommandScheduler::RecordFirst() {
	if (m_first_barriers.empty() && m_first_copies.empty()) [[likely]] {
		return nullptr;
	}
	const auto buffer = m_command_pool.Commit();
	// The recorder's thread records the main buffer, of the same pool. It gets this one after that.
	if (m_recorded) {
		CommandRecorder::Route(buffer);
	}
	const vk::CommandBufferBeginInfo begin {.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit};
	RequireVulkanSuccess(buffer.begin(&begin), "begin first commands");
	if (!m_first_barriers.empty()) {
		vk::DependencyInfo dependency {};
		dependency.imageMemoryBarrierCount = static_cast<uint32_t>(m_first_barriers.size());
		dependency.pImageMemoryBarriers    = m_first_barriers.data();
		buffer.pipelineBarrier2(dependency);
	}
	if (!m_first_copies.empty()) {
		constexpr auto any  = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
		constexpr auto copy = vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite;
		const auto     order = [&](vk::PipelineStageFlags from, vk::AccessFlags written,
		                           vk::PipelineStageFlags to, vk::AccessFlags used) {
			const vk::MemoryBarrier barrier {.srcAccessMask = written, .dstAccessMask = used};
			buffer.pipelineBarrier(from, to, {}, 1, &barrier, 0, nullptr, 0, nullptr);
		};
		// Any stage of earlier submissions may have used these buffers, and any of this one may next. Reads
		// before a copy only need the order, so just writes are made available.
		order(vk::PipelineStageFlagBits::eAllCommands, vk::AccessFlagBits::eMemoryWrite,
		      vk::PipelineStageFlagBits::eTransfer, copy);
		for (size_t i = 0; i < m_first_copies.size(); ++i) {
			const auto& entry = m_first_copies[i];
			if (entry.ordered && i != 0) [[unlikely]] {
				order(vk::PipelineStageFlagBits::eTransfer, vk::AccessFlagBits::eTransferWrite,
				      vk::PipelineStageFlagBits::eTransfer, copy);
			}
			buffer.copyBuffer(entry.source, entry.destination, entry.count,
			                  m_first_regions.data() + entry.first);
		}
		order(vk::PipelineStageFlagBits::eTransfer, vk::AccessFlagBits::eTransferWrite,
		      vk::PipelineStageFlagBits::eAllCommands, any);
	}
	RequireVulkanSuccess(buffer.end(), "end first commands");
	m_first_barriers.clear();
	m_first_copies.clear();
	m_first_regions.clear();
	return buffer;
}

void CommandScheduler::BeginNext() {
	CheckActive();
	BeginCommand();
}

} // namespace Libs::Graphics
