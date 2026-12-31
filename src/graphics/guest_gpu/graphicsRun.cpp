#include "graphics/guest_gpu/graphicsRun.h"

#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/logging/log.h"
#include "common/longFrames.h"
#include "common/profiler.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "graphics/guest_gpu/burnProbe.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/guest_gpu/command_processor/guestQueryStats.h"
#include "graphics/guest_gpu/command_processor/pm4Dispatch.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/host_gpu/dispatchFast.h"
#include "graphics/host_gpu/renderer/chunkTrace.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/dispatchRepeats.h"
#include "graphics/host_gpu/renderer/drawRuns.h"
#include "graphics/host_gpu/renderer/perfDiag.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/renderDraw.h"
#include "graphics/host_gpu/renderer/sync.h"
#include "graphics/host_gpu/renderer/waitLog.h"
#include "graphics/presentation/videoOut.h"
#include "graphics/presentation/window.h"
#include "graphics/shader/recompiler/ir/passes/SrtWalker.h"
#include "graphics/shader/shader.h"
#include "kernel/memory.h"
#include "libs/errno.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <memory>
#include <mutex>
#include <ranges>
#include <semaphore>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace Libs::Graphics {

static thread_local Pm4Execution* g_current_execution = nullptr;
static thread_local GuestGpu*     g_gpu_state         = nullptr;
static thread_local bool          g_yielded_to_compute = false;
// See Submission::stopped_store and Submission::store_released.
static thread_local GuestRange    g_stopped_store;
static thread_local bool          g_store_released = false;

GuestGpu::GuestGpu(RenderContext& renderer): m_renderer(renderer) {
	EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
	m_gfx_cp = std::make_unique<CommandProcessor>(renderer, 0);
	m_thread = std::jthread(ThreadRun, this);
}

GuestGpu::~GuestGpu() {
	Shutdown();
}

void GuestGpu::Shutdown() {
	std::lock_guard shutdown_lock(m_shutdown_mutex);
	if (m_shutdown_complete) {
		return;
	}
	{
		Common::LockGuard lock(m_queue_mutex);
		m_accepting = false;
		m_stopping  = true;
		m_work_available.SignalAll();
	}
	if (m_thread.joinable()) {
		m_thread.join();
	}
	if (BurnProbe::Enabled()) [[unlikely]] {
		BurnProbe::Flush();
	}
	if (WaitLog::g_enabled) [[unlikely]] {
		WaitLog::Flush();
	}
	if (auto* ahead = m_renderer.GetPipelineCache().GetReadAhead()) {
		ahead->Stop();
		if (ahead->Checks()) ahead->DumpDiagStats(stderr, 1.0);
	}
	m_shutdown_complete = true;
}

bool GuestGpu::IsStopping() {
	Common::LockGuard lock(m_queue_mutex);
	return m_stopping;
}

void GuestGpu::SendCommand(Common::UniqueFunction<void>&& command) {
	EXIT_IF(!command);
	if (IsGpuThread()) {
		command();
		return;
	}
	Common::LockGuard lock(m_queue_mutex);
	EXIT_IF(!m_accepting);
	PushCommand(std::move(command));
}

void GuestGpu::SendSignal(Common::UniqueFunction<void>&& command) {
	Common::LockGuard lock(m_queue_mutex);
	PushCommand(std::move(command));
}

void GuestGpu::PushCommand(Common::UniqueFunction<void>&& command) {
	m_commands.push_back(std::move(command));
	m_pending_commands.fetch_add(1, std::memory_order_release);
	m_work_available.Signal();
}

void GuestGpu::ProcessCommands() {
	while (m_pending_commands.load(std::memory_order_acquire) != 0) {
		Common::UniqueFunction<void> command;
		{
			Common::LockGuard lock(m_queue_mutex);
			EXIT_IF(m_commands.empty());
			command = std::move(m_commands.front());
			m_commands.pop_front();
			EXIT_IF(m_pending_commands.fetch_sub(1, std::memory_order_acq_rel) == 0);
		}
		const PerfDiag::GpuThreadScope serving(PerfDiag::GpuThreadTime::Request);
		command();
	}
}

void GuestGpu::SendCommandSync(Common::UniqueFunction<void>&& command) {
	EXIT_IF(!command);
	if (IsGpuThread()) {
		command();
		return;
	}
	const Common::LongFrames::Scope waiting(Common::LongFrames::Part::GpuThread);
	std::binary_semaphore done {0};
	SendCommand([this, operation = std::move(command), &done]() mutable {
		operation();
		m_renderer.GetPageManager().FinishCloses();
		done.release();
	});
	done.acquire();
}

void GuestGpu::RunReadback(ReadbackRequest& request, bool inside_packet) {
	if (!request.done && request.run(inside_packet)) {
		request.done = true;
		request.finished.release();
	}
}

void GuestGpu::SendReadbackSync(std::function<bool(bool)>&& request) {
	if (IsGpuThread()) {
		(void)request(false);
		return;
	}
	const auto shared = std::make_shared<ReadbackRequest>();
	shared->run       = std::move(request);
	{
		Common::LockGuard lock(m_queue_mutex);
		m_readbacks.push_back(shared);
	}
	SendCommand([this, shared] {
		RunReadback(*shared, false);
		Common::LockGuard lock(m_queue_mutex);
		std::erase(m_readbacks, shared);
	});
	// The GPU thread answers between two packets, mostly before this thread could sleep, and waking one costs
	// it a system call. KYTY_REQUEST_SPIN=<us>, 0 sleeps at once.
	static const auto spin = [] {
		const char* env = std::getenv("KYTY_REQUEST_SPIN");
		return std::chrono::microseconds(env == nullptr ? 20l : std::clamp(std::atol(env), 0l, 1000l));
	}();
	auto& stats = PerfDiag::GetStats();
	stats.requests.fetch_add(1, std::memory_order_relaxed);
	for (const auto end = std::chrono::steady_clock::now() + spin; std::chrono::steady_clock::now() < end;) {
		if (shared->finished.try_acquire()) {
			stats.requests_awake.fetch_add(1, std::memory_order_relaxed);
			return;
		}
#if defined(__x86_64__) || defined(_M_X64)
		for (int i = 0; i < 8; ++i) _mm_pause();
#endif
	}
	shared->finished.acquire();
}

// KYTY_WATCH_LABELS=0: while every queue is stopped, their labels are only looked at after sleeps, which
// Windows makes 1 ms long.
static bool WatchesLabels() {
	static const bool enabled = [] {
		const char* env = std::getenv("KYTY_WATCH_LABELS");
		return env == nullptr || env[0] != '0';
	}();
	return enabled;
}

// Whether the label a queue is stopped at has its value. The packet itself looks again.
static bool HasLabelValue(uint64_t address, uint64_t ref, uint64_t mask, uint32_t func, uint32_t size) {
	if (LibKernel::Memory::NeedsGpuReadback(address, size)) {
		return false; // Reading it could wait for the GPU.
	}
	uint64_t value = 0;
	LibKernel::Memory::ReadGuestMemory(address, &value, size);
	return TestWaitRegMemValue(value, ref, mask, func);
}

void GuestGpu::SpinForQueues() {
	const auto end   = std::chrono::steady_clock::now() + std::chrono::milliseconds(1);
	auto&      cache = m_renderer.GetBufferCache();
	std::array<Pm4Execution::Wait, QueueCount> labels;
	size_t                                     count = 0;
	if (WatchesLabels()) {
		Common::LockGuard lock(m_queue_mutex);
		for (const auto& queue: m_queues) {
			if (!queue.empty() && queue.front().execution.m_wait.size != 0) {
				labels[count++] = queue.front().execution.m_wait;
			}
		}
	}
	while (!cache.FinishPolledReadbacks() && std::chrono::steady_clock::now() < end) {
		{
			Common::LockGuard lock(m_queue_mutex);
			if (!m_commands.empty() || std::ranges::any_of(m_queues, [](const auto& queue) {
				    return !queue.empty() && !queue.front().blocked;
			    })) {
				return;
			}
		}
		if (std::ranges::any_of(std::span(labels).first(count), [](const auto& label) {
			    return HasLabelValue(label.address, label.ref, label.mask, label.func, label.size);
		    })) {
			PerfDiag::GetStats().labels_seen.fetch_add(1, std::memory_order_relaxed);
			return;
		}
#if defined(__x86_64__) || defined(_M_X64)
		// The other half of the core gets more of it.
		for (int i = 0; i < 16; ++i) _mm_pause();
#endif
		std::this_thread::yield();
	}
}

bool GuestGpu::ReleaseStoppedStore(uint64_t address, uint64_t size) {
	for (auto& queue: m_queues) {
		if (queue.empty()) {
			continue;
		}
		const auto& store = queue.front().stopped_store;
		if (store.size != 0 && address < store.address + store.size && store.address < address + size) {
			queue.front().store_released = true;
			return true;
		}
	}
	return false;
}

bool GuestGpu::ReleaseHeldLabels() {
	auto& scheduler = m_renderer.GetCommandScheduler();
	{
		Common::LockGuard lock(m_queue_mutex);
		if (std::ranges::none_of(m_queues, [&](const auto& queue) {
			    return !queue.empty() &&
			           queue.front().execution.m_wait.size != 0 &&
			           (scheduler.HoldsStore(queue.front().execution.m_wait.address,
			                                 queue.front().execution.m_wait.size) ||
			            ReleaseStoppedStore(queue.front().execution.m_wait.address,
			                                queue.front().execution.m_wait.size));
		    })) {
			return false;
		}
	}
	scheduler.ReleaseStores();
	return true;
}

bool GuestGpu::ReleaseIdleLabels() {
	auto&      scheduler = m_renderer.GetCommandScheduler();
	const auto held      = scheduler.HeldLabels();
	if (held == 0 || !m_queues[scheduler.ComputeGuestQueue()].empty()) {
		return false;
	}
	PerfDiag::GetStats().async_idle_releases.fetch_add(held, std::memory_order_relaxed);
	m_queue_mutex.Unlock();
	scheduler.ReleaseStores();
	m_queue_mutex.Lock();
	return true;
}

void GuestGpu::ProcessReadbacks() {
	std::vector<std::shared_ptr<ReadbackRequest>> requests;
	{
		Common::LockGuard lock(m_queue_mutex);
		requests = m_readbacks;
	}
	for (const auto& request: requests) {
		RunReadback(*request, true);
	}
}

void GuestGpu::Submit(std::span<const uint32_t> commands) {
	if (commands.empty()) {
		return;
	}
	Submission submission;
	submission.type     = SubmissionType::Commands;
	submission.queue_id = 0;
	submission.commands = commands;
	Enqueue(std::move(submission));
}

void GuestGpu::SubmitCompute(uint32_t queue, std::span<const uint32_t> commands) {
	EXIT_IF(commands.empty());

	EXIT_NOT_IMPLEMENTED(queue < ComputeQueueBase || queue >= ComputeQueueBase + ComputeQueueCount);

	const auto compute_queue = queue - ComputeQueueBase;
	Submission submission;
	submission.type     = SubmissionType::Commands;
	submission.queue_id = 1 + compute_queue;
	submission.commands = commands;
	Enqueue(std::move(submission));
}

void GuestGpu::SubmitFlipPreparation(uint64_t request_id) {
	Submission submission;
	submission.type            = SubmissionType::FlipPreparation;
	submission.queue_id        = 0;
	submission.flip_request_id = request_id;
	Enqueue(std::move(submission));
}

void GuestGpu::SuspendPoint() {
	EXIT_IF(IsGpuThread() || CommandScheduler::InDeferredOperation());
	// Do not hold a queue lock while waiting: asynchronous work may be needed to
	// process the preceding graphics frame. The first point returns immediately.
	Common::LongFrames::Watch(Common::LongFrames::Who::Game);
	if (WaitLog::g_enabled) [[unlikely]] {
		WaitLog::NoteSuspendPoint();
	}
	uint64_t burn_ns = 0;
	uint64_t wait_ns = 0;
	if (BurnProbe::Enabled()) [[unlikely]] {
		burn_ns = BurnProbe::MaybeBurnGame();
	}
	{
		const Common::LongFrames::Scope waiting(Common::LongFrames::Part::GpuThread);
		if (BurnProbe::Enabled()) [[unlikely]] {
			const auto start = std::chrono::steady_clock::now();
			m_suspend_point_ready.acquire();
			wait_ns = BurnProbe::NsSince(start);
		} else {
			m_suspend_point_ready.acquire();
		}
	}
	if (BurnProbe::Enabled()) [[unlikely]] {
		BurnProbe::RecordGame(burn_ns, wait_ns);
	}
	Submission submission;
	submission.type = SubmissionType::SuspendPoint;
	Enqueue(std::move(submission));
	m_done_num++;
}

int GuestGpu::GetFrameNum() const {
	return m_done_num;
}

CommandProcessor& GuestGpu::GetProcessor(uint32_t queue_id) {
	if (queue_id == 0) {
		return *m_gfx_cp;
	}
	auto& processor = m_compute_cp[queue_id - 1];
	if (processor == nullptr) {
		processor = std::make_unique<CommandProcessor>(m_renderer, ComputeQueueBase + queue_id - 1);
	}
	return *processor;
}

void CommandProcessor::Reset() {
	m_sh_ctx.Reset();
	m_ucfg.Reset();
	m_ctx.Reset();
	m_saved_ctx.reset();
	m_index_type_and_size              = 0;
	m_index_buffer_size                = 0;
	m_index_base_addr                  = 0;
	m_num_instances                    = 1;
	m_num_instances_addr               = 0;
	m_counted_draws.clear();
	m_predicate_skip                   = false;
	m_draw_indirect_args_base_addr     = 0;
	m_dispatch_indirect_args_base_addr = 0;
}

// Pops a pushed context, then resets the register state the operation bits name.
void CommandProcessor::ResetQueue(uint32_t op) {
	if ((op & Pm4::ResetQueueOp::PopContext) != 0 && m_saved_ctx.has_value()) {
		ApplyContextStateOperation(ContextStateOperation::Pop);
	}
	if ((op & Pm4::ResetQueueOp::CxState) != 0) {
		m_ctx.Reset();
		m_context_changed = true;
	}
	if ((op & Pm4::ResetQueueOp::ShState) != 0) {
		m_sh_ctx.Reset();
	}
	if ((op & Pm4::ResetQueueOp::UcState) != 0) {
		m_ucfg.Reset();
	}
}

void CommandProcessor::ApplyContextStateOperation(ContextStateOperation operation) {
	m_context_changed = true;
	switch (operation) {
		case ContextStateOperation::Clear: m_ctx.Reset(); break;
		case ContextStateOperation::Push:
			EXIT_IF(m_saved_ctx.has_value());
			m_saved_ctx.emplace(m_ctx);
			break;
		case ContextStateOperation::Pop:
			EXIT_IF(!m_saved_ctx.has_value());
			m_ctx = *m_saved_ctx;
			m_saved_ctx.reset();
			break;
		case ContextStateOperation::PushClear:
			EXIT_IF(m_saved_ctx.has_value());
			m_saved_ctx.emplace(m_ctx);
			m_ctx.Reset();
			break;
	}
}

void CommandProcessor::BufferInit() {
	m_draws = 0;
	GetScheduler().Begin(m_ctx, m_ucfg, m_sh_ctx);
}

void CommandProcessor::BufferFlush() {
	GetScheduler().Flush();
	// The occlusion counters reach a guest that polls them without waiting for a later fence.
	m_renderer.GetOcclusionQueries().Publish();
	m_needs_flush = false;
}

void CommandProcessor::BufferFlushFrame() {
	if (GetScheduler().CoalesceSubmitEnabled() || GetScheduler().PoolReuseEnabled()) {
		GetScheduler().FlushFrame();
	} else {
		GetScheduler().Flush();
	}
	m_renderer.GetOcclusionQueries().Publish();
	m_needs_flush = false;
}

void CommandProcessor::BufferWait() {
	BufferInit();
	GetScheduler().Finish();
}

void CommandProcessor::WaitForRewind(bool valid) {
	if (!valid) {
		SuspendPm4();
	}
}

bool TestWaitRegMemValue(uint64_t value, uint64_t ref, uint64_t mask, uint32_t func) {
	switch (func) {
		case 0: return true;
		case 1: return (value & mask) < ref;
		case 2: return (value & mask) <= ref;
		case 3: return (value & mask) == ref;
		case 4: return (value & mask) != ref;
		case 5: return (value & mask) >= ref;
		case 6: return (value & mask) > ref;
		default: EXIT("unknown wait compare function: %" PRIu32 "\n", func);
	}

	return false;
}

template <typename T>
void CommandProcessor::WaitRegMem(uint32_t func, const T* addr, T ref, T mask, uint32_t wait_op) {
	EXIT_IF(addr == nullptr);
	if ((wait_op & ~1u) != 0) {
		EXIT("unsupported wait_reg_mem operation: 0x%08" PRIx32 "\n", wait_op);
	}

	PerfDiag::NoteBdaCause(PerfDiag::WriteHistory::Wait);
	// Only the label's own bytes can make this wait: other bytes on its page may stay on the GPU.
	T value {};
	LibKernel::Memory::ReadGuestMemory(reinterpret_cast<uint64_t>(addr), &value, sizeof(value));
	if (!TestWaitRegMemValue(value, ref, mask, func)) {
		if (g_async_order_labels != 0) [[unlikely]] {
			// This queue's own label, held until the card is done: the wait asks only for the order.
			const auto held = GetScheduler().HeldValue(reinterpret_cast<uint64_t>(addr), sizeof(value));
			if (held && TestWaitRegMemValue(static_cast<T>(*held), ref, mask, func)) {
				GetScheduler().BarrierCompute();
				// What the list stores from here on tells the guest the same as after a flush, or changes
				// what the dispatches before this still read.
				m_stops_for_compute = true;
				PerfDiag::GetStats().async_barrier_waits.fetch_add(1, std::memory_order_relaxed);
				return;
			}
		}
		g_current_execution->m_wait = {reinterpret_cast<uint64_t>(addr), ref, mask, func, sizeof(value)};
		SuspendPm4();
	}
}

template void CommandProcessor::WaitRegMem<uint32_t>(uint32_t, const uint32_t*, uint32_t, uint32_t,
                                                     uint32_t);
template void CommandProcessor::WaitRegMem<uint64_t>(uint32_t, const uint64_t*, uint64_t, uint64_t,
                                                     uint32_t);

void CommandProcessor::MemSemaphore(uint64_t* counter, bool signal, bool write) {
	if (!signal) {
		PerfDiag::NoteBdaCause(PerfDiag::WriteHistory::Semaphore);
	}
	if (signal) {
		*counter = write ? 1u : *counter + 1u;
	} else if (*counter == 0) {
		SuspendPm4();
	} else {
		(*counter)--;
	}
}

void CommandProcessor::WriteData(uint64_t dst, const uint32_t* src, uint32_t dw_num,
                                 uint32_t write_control) {
	const uint32_t dst_sel = ((write_control >> 30u) & 0x1u) | ((write_control >> 7u) & 0x1eu);
	const bool     write_one_address = ((write_control >> 16u) & 0x1u) != 0;

	switch (dst_sel) {
		case 0:
		case 2:
		case 4:
		case 5:
		case 6: break;
		default: EXIT("unsupported writeData destination selector 0x%02" PRIx32 "\n", dst_sel);
	}

	// A GDS destination is a 16-bit DWORD offset.
	if (dst_sel == 6) {
		for (uint32_t i = 0; i < dw_num; i++, dst += !write_one_address) {
			m_renderer.GetBufferCache().FillBuffer((dst & 0xffffu) * 4u, 4u, src[i], true);
		}
		return;
	}

	// Labels are short. For more, one fault that opens the page costs less than these stores.
	constexpr uint32_t MaxOwnStores = 8;
	if (dw_num <= MaxOwnStores) {
		for (uint32_t i = 0; i < dw_num; i++) {
			m_renderer.StoreOwn(dst, &src[i], sizeof(src[i]));
			dst += write_one_address ? 0u : sizeof(src[i]);
		}
		return;
	}
	// Completion labels can be reused immediately; memcpy may write a destination twice.
	auto* output = reinterpret_cast<volatile uint32_t*>(dst);
	for (uint32_t i = 0; i < dw_num; i++) {
		*output = src[i];
		output += !write_one_address;
	}
}

void CommandProcessor::WriteReferenceClock(uint64_t dst_address, uint32_t num_bytes) {
	if (dst_address == 0 || (num_bytes != sizeof(uint32_t) && num_bytes != sizeof(uint64_t)) ||
	    (dst_address & (num_bytes - 1u)) != 0) {
		EXIT("invalid reference-clock copy, dst=0x%016" PRIx64 " size=%u\n", dst_address,
		     num_bytes);
	}
	const auto value = Sync::ReadReferenceClock();
	std::memcpy(reinterpret_cast<void*>(dst_address), &value, num_bytes);
	static std::atomic<uint32_t> clock_log_count {0};
	if (clock_log_count.fetch_add(1) < 64) {
		LOGF("\t copy_data reference clock: dst=0x%016" PRIx64 " value=0x%016" PRIx64
		     " size=%u\n",
		     dst_address, value, num_bytes);
	}
}

void CommandProcessor::GetLodStats(volatile uint32_t* dst, uint32_t size, bool reset) {
	auto& counters = m_renderer.GetRenderExecutor().m_mip_stats;
	// Each of up to 256 2-dword slots after the 16-dword header holds the clamped sample count
	// (dword 0 bits 0-23), the slot id (bits 24-31), the unclamped sample count (dword 1 bits 0-23)
	// and the finest mip sampled (bits 24-27, 15 for none). A non-zero header dword 0 then marks
	// the report complete.
	if (dst != nullptr && size >= 64) {
		const auto slots = std::min((size - 64) / 8, 256u);
		for (uint32_t slot = 0; slot < slots; slot++) {
			const auto& counter = counters[slot];
			dst[16 + slot * 2]  = (slot << 24u) | uint32_t {counter.clamped};
			dst[16 + slot * 2 + 1] =
			    (uint32_t {counter.finest_level} << 24u) | uint32_t {counter.unclamped};
		}
		dst[0] = 1;
	}
	if (reset) {
		counters = {};
	}
}

void CommandProcessor::DmaData(uint8_t dst_sel, uint64_t dst_address_or_offset, uint8_t src_sel,
                               uint64_t src_address_or_offset_or_immediate, uint32_t num_bytes) {
	if (num_bytes == 0) {
		return;
	}
	auto decode_gds = [](uint8_t selector, bool& is_gds) {
		switch (selector) {
			case 0:
			case 3: is_gds = false; return true;
			case 1: is_gds = true; return true;
			default: return false;
		}
	};
	if (dst_sel == 2) {
		// kNowhere discards the GL2 prefetch destination without a guest-visible write.
		if (src_sel != 3) {
			EXIT("unsupported dmaData nowhere source selector 0x%02" PRIx8 "\n", src_sel);
		}
		return;
	}
	bool dst_gds = false;
	if (!decode_gds(dst_sel, dst_gds)) {
		EXIT("unsupported dmaData destination selector 0x%02" PRIx8 "\n", dst_sel);
	}
	auto& buffer_cache = m_renderer.GetBufferCache();
	if (src_sel == 2) {
		buffer_cache.FillBuffer(
		    dst_address_or_offset, num_bytes,
		    static_cast<uint32_t>(src_address_or_offset_or_immediate & 0xffffffffu), dst_gds);
		return;
	}
	bool src_gds = false;
	if (!decode_gds(src_sel, src_gds)) {
		EXIT("unsupported dmaData source selector 0x%02" PRIx8 "\n", src_sel);
	}
	if (src_gds && dst_gds) {
		EXIT("unsupported dmaData GDS-to-GDS copy\n");
	}
	buffer_cache.CopyBuffer(dst_address_or_offset, src_address_or_offset_or_immediate, num_bytes,
	                        dst_gds, src_gds);
}

void GuestGpu::Enqueue(Submission submission) {
	if (auto* ahead = m_renderer.GetPipelineCache().GetReadAhead();
	    ahead != nullptr && submission.type == SubmissionType::Commands) {
		submission.read_ahead = ahead->Submit(submission.queue_id, submission.commands);
	}
	Common::LockGuard lock(m_queue_mutex);
	EXIT_IF(!m_accepting);
	m_queues[submission.queue_id].push_back(std::move(submission));
	m_submission_count++;
	WatchQueues();
	m_work_available.Signal();
}

void GuestGpu::WaitForIdle() {
	EXIT_IF(IsGpuThread() || CommandScheduler::InDeferredOperation());
	Common::LockGuard lock(m_queue_mutex);
	while (m_processing || !m_commands.empty() || m_submission_count != 0 ||
	       m_renderer.GetCommandScheduler().HoldsSignals()) {
		m_idle.Wait(&m_queue_mutex);
	}
}

static uint64_t NanosecondsSince(std::chrono::steady_clock::time_point start) {
	return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
	                                 std::chrono::steady_clock::now() - start)
	                                 .count());
}

void GuestGpu::ThreadRun(void* data) {
	auto* gpu = static_cast<GuestGpu*>(data);
	EXIT_IF(gpu == nullptr);
	KYTY_PROFILER_THREAD("Thread_Gpu");
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	// Guest job threads spin while they wait for work; keep them from taking this core.
	if (!Common::Thread::SetCurrentPriorityHighest()) {
		Log::WriteToConsoleAndLog("GPU: could not raise the GPU thread priority\n");
	}
#endif
	g_gpu_state = gpu;
	PerfDiag::t_counts_gpu_thread = PerfDiag::g_enabled;
	Common::LongFrames::Watch(Common::LongFrames::Who::Gpu);
	gpu->m_renderer.GetPageManager().CloseLateHere(true);
	if (const auto processor = Common::Thread::ReserveCoreForCurrentThread(); processor >= 0) {
		Log::WriteToConsoleAndLog(fmt::format(
		    "GPU: command processor assigned to the core of logical processor {}.\n", processor));
	}

	for (;;) {
		Submission                   submission;
		Common::UniqueFunction<void> command;
		bool                         should_stop       = false;
		bool                         flush_before_wait = false;
		uint32_t                     flush_queue       = 0;
		uint64_t                     flush_tick        = 0;
		{
			Common::LockGuard lock(gpu->m_queue_mutex);
			while (gpu->m_commands.empty() && gpu->m_submission_count == 0 && !gpu->m_stopping) {
				if (gpu->m_pending_flush) {
					flush_before_wait = true;
					flush_queue       = gpu->m_pending_flush_queue;
					flush_tick        = gpu->m_pending_flush_tick;
					break;
				}
				if (g_async_order_labels >= 2 && gpu->ReleaseIdleLabels()) [[unlikely]] {
					continue;
				}
				gpu->m_processing = false;
				gpu->m_idle.Signal();
				const PerfDiag::GpuThreadScope idle(PerfDiag::GpuThreadTime::NoList);
				const Common::LongFrames::Scope waiting(Common::LongFrames::Part::NoList);
				if (BurnProbe::Enabled()) [[unlikely]] {
					const auto start = std::chrono::steady_clock::now();
					gpu->m_work_available.Wait(&gpu->m_queue_mutex);
					BurnProbe::AddCmdIdle(BurnProbe::NsSince(start));
				} else {
					gpu->m_work_available.Wait(&gpu->m_queue_mutex);
				}
			}
			if (flush_before_wait) {
				gpu->m_processing = true;
			} else if (gpu->m_stopping && gpu->m_commands.empty() &&
			           gpu->m_submission_count == 0) {
				gpu->m_processing = false;
				gpu->m_idle.SignalAll();
				should_stop = true;
			} else if (!gpu->m_commands.empty()) {
				command = std::move(gpu->m_commands.front());
				gpu->m_commands.pop_front();
				EXIT_IF(gpu->m_pending_commands.fetch_sub(1, std::memory_order_acq_rel) == 0);
				gpu->m_processing = true;
			} else {
				int selected_queue = -1;
				for (uint32_t offset = 0; offset < QueueCount; offset++) {
					const auto id = (gpu->m_next_queue + offset) % QueueCount;
					if (!gpu->m_queues[id].empty() && !gpu->m_queues[id].front().blocked) {
						selected_queue = static_cast<int>(id);
						break;
					}
				}
				if (selected_queue < 0) {
					if (gpu->m_pending_flush) {
						flush_before_wait = true;
						flush_queue       = gpu->m_pending_flush_queue;
						flush_tick        = gpu->m_pending_flush_tick;
						gpu->m_processing = true;
					} else {
						bool released = g_async_order_labels >= 2 && gpu->ReleaseIdleLabels();
						if (!released && g_async_early_labels != 0 &&
						    (gpu->m_renderer.GetCommandScheduler().HoldsSignals() ||
						     std::ranges::any_of(gpu->m_queues, [](const auto& queue) {
							     return !queue.empty() && queue.front().stopped_store.size != 0;
						     }))) [[unlikely]] {
							gpu->m_queue_mutex.Unlock();
							released = gpu->ReleaseHeldLabels();
							gpu->m_queue_mutex.Lock();
						}
						if (released) [[unlikely]] {
							for (auto& queue: gpu->m_queues) {
								if (!queue.empty()) {
									queue.front().blocked = false;
								}
							}
							continue;
						}
						gpu->m_processing = false;
						const auto                     idle_since = std::chrono::steady_clock::now();
						const PerfDiag::GpuThreadScope stopped(PerfDiag::GpuThreadTime::Stopped);
						const Common::LongFrames::RunningScope waiting(Common::LongFrames::Part::Labels);
						const bool watch = WatchesLabels() && idle_since < gpu->m_watch_until &&
						                   std::ranges::any_of(gpu->m_queues, [](const auto& queue) {
							                   return !queue.empty() && queue.front().execution.m_wait.size != 0;
						                   });
						if (watch || (FastReadbackPolls() &&
						              gpu->m_renderer.GetBufferCache().HasPolledReadback())) {
							gpu->m_queue_mutex.Unlock();
							gpu->SpinForQueues();
							gpu->m_queue_mutex.Lock();
						} else {
							gpu->m_work_available.WaitFor(&gpu->m_queue_mutex, 100);
							auto& stats = PerfDiag::GetStats();
							stats.label_sleeps.fetch_add(1, std::memory_order_relaxed);
							stats.label_sleep_ns.fetch_add(NanosecondsSince(idle_since),
							                               std::memory_order_relaxed);
						}
						if (BurnProbe::Enabled()) [[unlikely]] {
							BurnProbe::AddCmdIdle(BurnProbe::NsSince(idle_since));
						}
						for (auto& suspended: PerfDiag::GetWriteHistory().suspended) {
							if (suspended.waiting == 0) continue;
							suspended.idle += std::chrono::steady_clock::now() - idle_since;
							suspended.starved += std::exchange(suspended.starving, true) ? 0 : 1;
						}
						for (auto& queue: gpu->m_queues) {
							if (!queue.empty()) {
								queue.front().blocked = false;
							}
						}
						continue;
					}
				} else {
					auto& queue = gpu->m_queues[static_cast<uint32_t>(selected_queue)];
					submission  = std::move(queue.front());
					queue.pop_front();
					gpu->m_submission_count--;
					gpu->m_next_queue = (static_cast<uint32_t>(selected_queue) + 1) % QueueCount;
					gpu->m_processing = true;
				}
			}
		}
		if (flush_before_wait) {
			{
				Common::DebugCounters::ScopedTimer busy(
				    Common::DebugCounters::Counter::GpuThreadBusyNs);
				if (gpu->m_renderer.GetCommandScheduler().CurrentTick() == flush_tick) {
					gpu->GetProcessor(flush_queue).BufferFlush();
				}
				gpu->m_pending_flush = false;
			}
			Common::LockGuard lock(gpu->m_queue_mutex);
			gpu->m_processing = false;
			continue;
		}
		if (should_stop) {
			gpu->m_gfx_cp->BufferWait();
			gpu->m_renderer.GetPageManager().FinishCloses();
			gpu->m_renderer.GetPageManager().CloseLateHere(false);
			g_gpu_state = nullptr;
			return;
		}

		if (command) {
			{
				Common::DebugCounters::ScopedTimer busy(
				    Common::DebugCounters::Counter::GpuThreadBusyNs);
				const PerfDiag::GpuThreadScope serving(PerfDiag::GpuThreadTime::Request);
				command();
			}

			Common::LockGuard lock(gpu->m_queue_mutex);
			gpu->m_processing = false;
			if (gpu->m_commands.empty() && gpu->m_submission_count == 0) {
				gpu->m_idle.SignalAll();
			}
			continue;
		}

		g_yielded_to_compute = false;
		g_stopped_store      = {};
		g_store_released     = std::exchange(submission.store_released, false);
		const bool complete = [&] {
			Common::DebugCounters::ScopedTimer busy(
			    Common::DebugCounters::Counter::GpuThreadBusyNs);
			return gpu->Process(submission);
		}();

		Common::LockGuard lock(gpu->m_queue_mutex);
		if (complete || submission.execution.MadeProgress()) {
			gpu->WatchQueues();
		}
		if (!complete) {
			submission.blocked        = !g_yielded_to_compute;
			submission.stopped_store  = g_stopped_store;
			g_yielded_to_compute      = false;
			gpu->m_queues[submission.queue_id].push_front(std::move(submission));
			gpu->m_submission_count++;
		} else {
			g_yielded_to_compute = false;
			for (auto& queue: gpu->m_queues) {
				if (!queue.empty()) {
					queue.front().blocked = false;
				}
			}
		}
		gpu->m_processing = false;
		if (gpu->m_commands.empty() && gpu->m_submission_count == 0) {
			gpu->m_idle.SignalAll();
		}
	}
}

bool GuestGpu::Process(Submission& submission) {
	auto& cp = GetProcessor(submission.queue_id);
	m_renderer.GetCommandScheduler().BeginList(submission.queue_id);
	m_renderer.GetBufferCache().PublishHotCopies();

	cp.BufferInit();
	cp.ClearNeedsFlush();
	PerfDiag::NoteBdaCause(PerfDiag::WriteHistory::Submission);
	// The guest stored before it submitted.
	m_renderer.GetBufferCache().EndDrawWindow();
	m_renderer.GetBufferCache().ApplyHostStores();
	bool complete = true;

	switch (submission.type) {
		case SubmissionType::Commands:
			if (submission.read_ahead != nullptr) {
				m_renderer.GetPipelineCache().GetReadAhead()->Begin(submission.read_ahead.get());
			}
			complete =
			    cp.Process(submission.execution, submission.commands) == Pm4ProcessResult::Complete;
			if (submission.read_ahead != nullptr) {
				m_renderer.GetPipelineCache().GetReadAhead()->End(complete);
			}
			if (submission.execution.MadeProgress()) {
				const bool defer_complete =
				    m_renderer.GetCommandScheduler().CoalesceSubmitEnabled() && complete;
				const bool defer_switch =
				    g_coalesce_queue_switch && !complete &&
				    !submission.execution.IsAwaitingReadback() &&
				    !m_renderer.GetCommandScheduler().RecordsCompute();
				if ((defer_complete || defer_switch) && !cp.NeedsFlush()) {
					m_pending_flush       = true;
					m_pending_flush_queue = submission.queue_id;
					m_pending_flush_tick  = m_renderer.GetCommandScheduler().CurrentTick();
				} else if (g_skip_empty_submits && !cp.NeedsFlush() &&
				           !m_renderer.GetCommandScheduler().HoldsWork()) {
					m_renderer.GetOcclusionQueries().Publish();
					m_pending_flush = false;
				} else {
					cp.BufferFlush();
					m_pending_flush = false;
				}
			}
			break;
		case SubmissionType::FlipPreparation:
			cp.PrepareCpuFlip(submission.flip_request_id);
			m_pending_flush = false;
			break;
		case SubmissionType::SuspendPoint:
			// Age caches at the frame boundary, not once per command list.
			m_renderer.RunGarbageCollector();
			cp.BufferFlushFrame();
			m_pending_flush = false;
			cp.Reset();
			m_renderer.GetPageManager().FinishCloses();
			// Like completion labels, the point has executed once the CP has submitted every
			// packet before it, without waiting for the host GPU.
			m_renderer.GetCommandScheduler().DrainUploads();
			if (BurnProbe::Enabled()) [[unlikely]] {
				const auto& stats = PerfDiag::GetStats();
				BurnProbe::OnSuspendPoint(stats.async_barrier_waits.load(std::memory_order_relaxed),
				                          stats.async_idle_releases.load(std::memory_order_relaxed));
				// Only this thread reads it, and only as it decides what to do with a wait or an idle
				// moment: nothing is left behind that the other value would not serve. Held stores and
				// stopped lists go on through the thread that waits for the compute queue.
				static const int from_env = g_async_order_labels;
				const auto       phase    = BurnProbe::Phase();
				g_async_order_labels      = phase == 5 ? 1 : phase == 6 ? 2 : from_env;
			}
			m_suspend_point_ready.release();
			break;
	}

	// The guest may learn from here on that the queue is idle.
	m_renderer.GetPageManager().FinishCloses();
	return complete;
}

Pm4ProcessResult CommandProcessor::Process(Pm4Execution&             execution,
                                           std::span<const uint32_t> commands) {
	KYTY_PROFILER_BLOCK("CommandProcessor::Process");
	EXIT_IF(g_current_execution != nullptr);
	EXIT_IF(commands.size() > UINT32_MAX);
	if (execution.m_buffer_stack.empty() && !commands.empty()) {
		execution.m_buffer_stack.push_back({commands});
		m_markers.Clear(); // One left open must not name all later lists.
	}
	execution.m_suspended     = false;
	execution.m_made_progress = false;
	execution.m_wait          = {};

	struct ExecutionScope {
		ExecutionScope(Pm4Execution& execution, const GuestMarkers& markers) {
			g_current_execution = &execution;
			GuestMarkers::SetCurrent(&markers);
		}
		~ExecutionScope() {
			g_current_execution = nullptr;
			GuestMarkers::SetCurrent(nullptr);
		}
	} execution_scope(execution, m_markers);

	ProcessPm4(execution);
	return execution.m_buffer_stack.empty() ? Pm4ProcessResult::Complete
	                                        : Pm4ProcessResult::Blocked;
}

void CommandProcessor::ProcessIndirectBuffer(std::span<const uint32_t> commands, bool chain) {
	EXIT_IF(g_current_execution == nullptr);
	EXIT_IF(!g_current_execution->m_next_buffer.empty());
	g_current_execution->m_next_buffer = commands;
	g_current_execution->m_chain       = chain;
}

bool CommandProcessor::AwaitReadback(uint64_t address, uint64_t size) {
	auto& cache = m_renderer.GetBufferCache();
	if (cache.PollReadback(address, size)) {
		return true;
	}
	// A copy is dropped if the GPU writes the bytes again before it lands. Words that keep changing
	// are read the blocking way.
	constexpr auto MaxSuspension = std::chrono::milliseconds(100);
	auto&          since         = g_current_execution->m_awaiting_since;
	const auto     now           = std::chrono::steady_clock::now();
	if (since == std::chrono::steady_clock::time_point {}) {
		since           = now;
		auto& suspended = PerfDiag::GetWriteHistory().suspended[IsAsyncComputeQueue() ? 1 : 0];
		suspended.count++;
		suspended.waiting++;
		suspended.starving = false;
	} else if (now - since > MaxSuspension) {
		cache.ReadMemory(address, size);
		return true;
	}
	SuspendPm4();
	return false;
}

bool CommandProcessor::CanRead(uint64_t address, uint64_t size) {
	if (!LibKernel::Memory::NeedsGpuReadback(address, size)) [[likely]] {
		return true;
	}
	// Outside a command buffer no packet can run again, so there reading waits.
	PerfDiag::ScopedWaitReason scope(PerfDiag::WaitReason::CommandProcessorRead);
	return g_current_execution == nullptr || AwaitReadback(address, size);
}

void CommandProcessor::SuspendPm4() {
	EXIT_IF(g_current_execution == nullptr);
	g_current_execution->m_suspended = true;
	if (ChunkTrace::g_enabled) [[unlikely]] {
		ChunkTrace::Suspend(PerfDiag::g_cp_opcode);
	}
}

void CommandProcessor::ProcessBetweenPackets() {
	if (m_renderer.GetBufferCache().StampGpuWrites()) {
		GetScheduler().SubmitRecorded();
	}
	m_renderer.GetBufferCache().CopyHotPages();
	if (g_gpu_state != nullptr) {
		g_gpu_state->ProcessCommands();
	}
	m_renderer.GetBufferCache().ApplyHostStores();
}

// Whether nothing the packet does can wait for or be seen by the draws noted before it, or by the
// dispatches if those are noted. flushed: a flush lies behind one of them, so what it writes counts from there on.
static bool KeepsDrawRun(const uint32_t* packet, uint32_t opcode, bool dispatches, bool flushed) {
	switch (opcode) {
		case Pm4::IT_DISPATCH_DIRECT: return dispatches;
		case Pm4::IT_DRAW_INDEX_2:
		case Pm4::IT_DRAW_INDEX_OFFSET_2:
		case Pm4::IT_DRAW_INDEX_MULTI_INST:
		case Pm4::IT_DRAW_INDEX_AUTO:
		case Pm4::IT_DRAW_INDIRECT:
		case Pm4::IT_DRAW_INDEX_INDIRECT:
		case Pm4::IT_DRAW_INDIRECT_MULTI:
		case Pm4::IT_DRAW_INDEX_INDIRECT_MULTI: return !dispatches;
		case Pm4::IT_NOP: {
			const auto code = KYTY_PM4_R(packet[0]);
			// Markers that are followed name the draws recorded after them.
			return code == Pm4::R_ZERO ||
			       (!g_guest_markers && (code == Pm4::R_PUSH_MARKER || code == Pm4::R_POP_MARKER ||
			                             code == Pm4::R_SET_MARKER));
		}
		case Pm4::IT_PRIME_UTCL2: return true; // Fetches ahead.
		// Read here, and a noted dispatch may have to write it first. The long form branches on memory.
		case Pm4::IT_INDIRECT_BUFFER: return !flushed && KYTY_PM4_LEN(packet[0]) == 4u;
		case Pm4::IT_SET_CONTEXT_REG_INDIRECT:
		case Pm4::IT_SET_SH_REG_INDIRECT:
		case Pm4::IT_SET_UCONFIG_REG_INDIRECT: return !flushed;
		// Also flips, waits for them and resets of the queue.
		case Pm4::IT_SET_UCONFIG_REG:
		case Pm4::IT_SET_UCONFIG_REG_INDEX: return packet[1] != Pm4::SQ_THREAD_TRACE_USERDATA_2;
		default: return g_cp_op_keeps_draw_run[opcode];
	}
}

// Whether the packet only orders the draws and dispatches before it against those after it: it ends the draw
// window and does nothing else, so noted draws can wait behind it. See TriggerEvent and CpOpAcquireMem.
static bool OnlyOrdersWork(const uint32_t* packet, uint32_t opcode) {
	if (opcode == Pm4::IT_ACQUIRE_MEM) {
		// The long form can write GPU-written images back for the guest.
		const auto header = packet[0] & ~1u;
		return header == 0xc0055800u || (header == 0xc0065800u && (packet[7] & 0x9800u) != 0x8000u);
	}
	if (opcode != Pm4::IT_EVENT_WRITE) {
		return false;
	}
	const auto index = (packet[1] >> 8u) & 7u;
	switch (packet[1] & 0x3fu) {
		case 0x07u:
		case 0x0fu:
		case 0x10u: return true;
		case 0x16u:
		case 0x2au:
		case 0x2cu:
		case 0x2eu:
		case 0x31u: return index == 0u || index == 7u;
		default: return false;
	}
}

// The packets whose memory writes are made here, at once, instead of by the GPU.
static bool StoresFromProcessor(uint32_t opcode) {
	switch (opcode) {
		case Pm4::IT_WRITE_DATA:
		case Pm4::IT_COPY_DATA:
		case Pm4::IT_DMA_DATA:
		case Pm4::IT_MEM_SEMAPHORE: return true;
		default: return false;
	}
}

// Where such a packet stores.
static GuestRange StoreOf(const uint32_t* packet, uint32_t opcode) {
	const auto at = [packet](uint32_t low) { return packet[low] | uint64_t {packet[low + 1u]} << 32u; };
	switch (opcode) {
		case Pm4::IT_WRITE_DATA:
			return {at(2), uint64_t {KYTY_PM4_LEN(packet[0]) - 4u} * sizeof(uint32_t)};
		case Pm4::IT_COPY_DATA: return {at(4), (packet[1] & 1u << 16u) != 0 ? 8u : 4u};
		case Pm4::IT_DMA_DATA: return {at(4), packet[6] & 0x03ffffffu};
		case Pm4::IT_MEM_SEMAPHORE: return {at(1) & 0x3fffffffffff8ull, sizeof(uint64_t)};
		default: return {};
	}
}

// Whether the packet may store to guest memory or tell the guest anything.
static bool StoresOrSignals(const uint32_t* packet, uint32_t opcode) {
	if (!g_cp_op_keeps_front[opcode]) {
		return true;
	}
	switch (opcode) {
		// Also flips and others, see SQ_THREAD_TRACE_USERDATA_2.
		case Pm4::IT_SET_UCONFIG_REG:
		case Pm4::IT_SET_UCONFIG_REG_INDEX: return packet[1] == Pm4::SQ_THREAD_TRACE_USERDATA_2;
		// The dump of the occlusion counters has an address.
		case Pm4::IT_EVENT_WRITE: return (packet[1] & 0x3fu) == 0x39u;
		default: return false;
	}
}

// Before a packet: closes the pages it could give the guest a signal for, and those it reads itself.
void CommandProcessor::FinishCloses(const uint32_t* packet, uint32_t opcode) {
	auto& pages = m_renderer.GetPageManager();
	bool  now   = !g_cp_op_keeps_draw_window[opcode];
	switch (opcode) {
		// Also flips.
		case Pm4::IT_SET_UCONFIG_REG:
		case Pm4::IT_SET_UCONFIG_REG_INDEX: now = packet[1] == Pm4::SQ_THREAD_TRACE_USERDATA_2; break;
		// Read their arguments, and the lists below their words, with plain loads. Those get GPU-written
		// bytes only from a page that is closed.
		case Pm4::IT_DRAW_INDIRECT:
		case Pm4::IT_DRAW_INDEX_INDIRECT:
		case Pm4::IT_DRAW_INDIRECT_MULTI:
		case Pm4::IT_DRAW_INDEX_INDIRECT_MULTI: now = true; break;
		case Pm4::IT_INDIRECT_BUFFER:
			now = KYTY_PM4_LEN(packet[0]) != 4u ||
			      pages.AwaitsClose((packet[1] & ~3u) | uint64_t {packet[2]} << 32u,
			                        uint64_t {packet[3] & 0xfffffu} * sizeof(uint32_t));
			break;
		case Pm4::IT_SET_CONTEXT_REG_INDIRECT:
		case Pm4::IT_SET_SH_REG_INDIRECT:
		case Pm4::IT_SET_UCONFIG_REG_INDIRECT:
			now = pages.AwaitsClose((packet[1] & ~3u) | uint64_t {packet[2]} << 32u,
			                        uint64_t {packet[4] & 0x3fffu} * 2u * sizeof(uint32_t));
			break;
		default: break;
	}
	if (now) {
		pages.FinishCloses();
	}
}

bool CommandProcessor::FindsReadyCompute() {
	std::array<std::pair<uint32_t, Pm4Execution::Wait>, GuestGpu::QueueCount> waits;
	size_t                                                                    count = 0;
	{
		Common::LockGuard lock(g_gpu_state->m_queue_mutex);
		for (uint32_t id = 1; id < GuestGpu::QueueCount; id++) {
			const auto& queue = g_gpu_state->m_queues[id];
			if (queue.empty()) {
				continue;
			}
			if (!queue.front().blocked) {
				return true;
			}
			if (const auto& wait = queue.front().execution.m_wait; wait.size != 0) {
				waits[count++] = {id, wait};
			}
		}
	}
	// A blocked queue is else tried again only when another list has ended or nothing can run. A
	// graphics list is a whole frame, while the guest waits for what the compute list would write.
	// KYTY_RELEASE_WAITS=0 leaves it at that, as before.
	static const bool enabled = [] {
		const char* env = std::getenv("KYTY_RELEASE_WAITS");
		return env == nullptr || env[0] != '0';
	}();
	if (!enabled) {
		return false;
	}
	// Looks at the labels without the mutex: reading guest memory can fault.
	size_t ready = 0;
	for (size_t i = 0; i < count; i++) {
		const auto& wait = waits[i].second;
		if (HasLabelValue(wait.address, wait.ref, wait.mask, wait.func, wait.size)) {
			waits[ready++] = waits[i];
		}
	}
	if (ready == 0) {
		return false;
	}
	{
		// Only this thread takes lists from the front.
		Common::LockGuard lock(g_gpu_state->m_queue_mutex);
		for (size_t i = 0; i < ready; i++) {
			g_gpu_state->m_queues[waits[i].first].front().blocked = false;
		}
	}
	PerfDiag::GetStats().waits_released.fetch_add(ready, std::memory_order_relaxed);
	return true;
}

void CommandProcessor::ProcessPm4(Pm4Execution& execution) {
	constexpr uint32_t YieldCheckInterval        = 64;
	const bool         debug_dump                = graphics_debug_dump_enabled();
	auto*              read_ahead                = m_renderer.GetPipelineCache().GetReadAhead();
	const auto*        draw_runs                 = m_renderer.GetDrawRuns();
	uint32_t           packets_since_yield_check = 0;
	while (!execution.m_buffer_stack.empty()) {
		// With draws noted, this waits for them: it may submit, or serve another thread's request.
		const bool noted = draw_runs != nullptr && !draw_runs->Empty();
		if (!noted) {
			ProcessBetweenPackets();
		}
		if (execution.m_buffer_stack.back().offset_dw ==
		    execution.m_buffer_stack.back().commands.size()) {
			execution.m_buffer_stack.pop_back();
			continue;
		}
		if (packets_since_yield_check < YieldCheckInterval) {
			++packets_since_yield_check;
		}
		if (packets_since_yield_check >= YieldCheckInterval && execution.m_made_progress &&
		    execution.m_awaiting_since == std::chrono::steady_clock::time_point {} &&
		    !IsAsyncComputeQueue() && g_gpu_state != nullptr && !noted &&
		    GetScheduler().Buffer().OpenPass() == 0) {
			packets_since_yield_check = 0;
			if (FindsReadyCompute()) {
				g_yielded_to_compute = true;
				return;
			}
		}
		auto& cursor = execution.m_buffer_stack.back();

		const auto* const packet        = cursor.commands.data() + cursor.offset_dw;
		const auto        total_dw      = static_cast<uint32_t>(cursor.commands.size());
		const auto        remaining_dw  = total_dw - cursor.offset_dw;
		const auto        packet_header = packet[0];
		const auto        opcode        = (packet_header >> 8u) & 0xffu;

		if (packet_header == 0x80000000u || Pm4::PacketSizeDw(packet_header) == 1u) {
			cursor.offset_dw++;
			execution.m_made_progress = true;
			continue;
		}

		EXIT_NOT_IMPLEMENTED(remaining_dw < 2);

		if (debug_dump) {
			LOGF("CP packet: offset=0x%05" PRIx32 " cmd_id=0x%08" PRIx32 " op=0x%02" PRIx32
			     " len=%" PRIu32 "\n",
			     cursor.offset_dw, packet_header, opcode, KYTY_PM4_LEN(packet_header));
		}

		if ((packet_header & 1u) != 0) [[unlikely]] {
			GuestQueryStats::NotePredicated(opcode, ShouldSkipPredicatedPackets());
			if (ShouldSkipPredicatedPackets()) {
				auto packet_dw = KYTY_PM4_LEN(packet_header);
				EXIT_NOT_IMPLEMENTED(packet_dw > remaining_dw);
				cursor.offset_dw += packet_dw;
				execution.m_made_progress = true;
				continue;
			}
		}

		auto handler = g_cp_op_func[opcode];

		if (handler == nullptr) {
			const auto offset = cursor.offset_dw;
			// To the console too: the game may have reused the list, or a late readback landed on it.
			const auto  address = reinterpret_cast<uint64_t>(packet);
			auto&       buffers = m_renderer.GetBufferCache();
			const bool  guest   = GuestRange {address, sizeof(uint32_t)}.Valid();
			Log::WriteToConsoleAndLog(fmt::format(
			    "unknown PM4 packet: data=0x{:016x}, num_dw={}, offset=0x{:05x}, current=0x{:016x}, event id "
			    "0x{:x}, depth {}, page GPU-written {}, word GPU-written {}, compute queue behind {}, signals "
			    "held {}\n",
			    address - uint64_t {offset} * sizeof(uint32_t), total_dw, offset, address, m_interrupt_event_id,
			    execution.m_buffer_stack.size(), guest && buffers.IsRegionGpuModified(address, sizeof(uint32_t)),
			    guest && buffers.HasGpuDirtyBytes(address, sizeof(uint32_t)), GetScheduler().ComputeBehind(),
			    GetScheduler().HoldsSignals()));
			const auto  dump_begin = (offset > 8 ? offset - 8 : 0);
			const auto  dump_end   = std::min<uint32_t>(total_dw, offset + 16);
			auto* const base       = packet - offset;
			for (uint32_t i = dump_begin; i < dump_end; i++) {
				Log::WriteToConsoleAndLog(
				    fmt::format("\t{:05x}{} {:08x}\n", i, i == offset ? ":" : " ", base[i]));
			}
			EXIT("unknown op\n\t%05" PRIx32 ":\n\tcmd_id = %08" PRIx32 "\n", offset, packet_header);
		}

		if (noted && OnlyOrdersWork(packet, opcode)) {
			if (read_ahead != nullptr && read_ahead->NextPacket(packet, opcode)) [[unlikely]] {
				ResumeReadAhead(execution);
			}
			m_renderer.GetDrawRuns()->NoteFlush(opcode == Pm4::IT_EVENT_WRITE && (packet[1] & 0x3fu) == 0x07u);
			if (BurnProbe::Enabled()) [[unlikely]] {
				BurnProbe::OnPacket(opcode);
			}
			EXIT_IF(KYTY_PM4_LEN(packet_header) > remaining_dw);
			cursor.offset_dw += KYTY_PM4_LEN(packet_header);
			execution.m_made_progress = true;
			continue;
		}
		if (noted && !KeepsDrawRun(packet, opcode, draw_runs->HoldsDispatches(), draw_runs->HasOpenFlushes())) {
			RecordNotedDraws();
			ProcessBetweenPackets();
		}
		if (m_stops_for_compute && StoresFromProcessor(opcode)) [[unlikely]] {
			// Released: a queue waits for this very store, and the graphics queue for the dispatches.
			const bool released = std::exchange(g_store_released, false);
			if (!released && GetScheduler().ComputeBehind()) {
				// After a CS_PARTIAL_FLUSH such a store tells the guest that the dispatches are done.
				// The list can be tried again before that.
				if (!std::exchange(m_resumes_after_compute, true)) {
					GetScheduler().ResumeAfterCompute([this] {
						m_resumes_after_compute = false;
						const auto queue =
						    IsAsyncComputeQueue() ? static_cast<size_t>(m_interrupt_event_id - 0x20 + 1) : 0u;
						Common::LockGuard lock(g_gpu_state->m_queue_mutex);
						if (auto& lists = g_gpu_state->m_queues[queue]; !lists.empty()) {
							lists.front().blocked = false;
						}
					});
				}
				g_stopped_store = StoreOf(packet, opcode);
				SuspendPm4();
				return;
			}
			m_stops_for_compute = released; // The next store may be one that no queue waits for.
		}
		FinishCloses(packet, opcode);
		// A conditional branch reads memory, so the guest can signal with it that it stored something.
		if (!g_cp_op_keeps_draw_window[opcode] ||
		    (opcode == Pm4::IT_INDIRECT_BUFFER && KYTY_PM4_LEN(packet[0]) != 4u)) {
			m_renderer.GetBufferCache().EndDrawWindow();
			PerfDiag::NoteBdaCause(PerfDiag::WriteHistory::Packet, opcode);
			if (ChunkTrace::g_enabled) [[unlikely]] {
				ChunkTrace::Packet(opcode);
			}
		}
		PerfDiag::g_cp_opcode = opcode;
		if (read_ahead != nullptr) {
			if (read_ahead->NextPacket(packet, opcode)) [[unlikely]] {
				ResumeReadAhead(execution);
			}
		}
		const bool signals = StoresOrSignals(packet, opcode);
		if (signals) {
			GetScheduler().NoteGuestSignal();
		}
		const auto packet_dw =
		    handler(*this, packet_header & ~1u, packet + 1, remaining_dw, total_dw) + 1;
		if (signals) {
			GetScheduler().NoteGuestSignal(); // The packet may have submitted before.
		}
		if (!g_cp_op_keeps_draw_window[opcode]) {
			// The copies and fills of the command processor itself are done for the next packet.
			m_renderer.GetPageManager().FinishCloses();
		}
		m_context_changed |= opcode == Pm4::IT_SET_CONTEXT_REG ||
		                     opcode == Pm4::IT_SET_CONTEXT_REG_INDIRECT;
		EXIT_IF(packet_dw > remaining_dw);
		if (execution.m_suspended) {
			return;
		}
		if (BurnProbe::Enabled()) [[unlikely]] {
			BurnProbe::OnPacket(opcode);
		}
		cursor.offset_dw += packet_dw;
		execution.m_made_progress = true;
		if (execution.m_awaiting_since != std::chrono::steady_clock::time_point {}) {
			auto& suspended = PerfDiag::GetWriteHistory().suspended[IsAsyncComputeQueue() ? 1 : 0];
			suspended.waited += std::chrono::steady_clock::now() -
			                    std::exchange(execution.m_awaiting_since, {});
			suspended.waiting--;
		}
		if (!execution.m_next_buffer.empty()) {
			if (read_ahead != nullptr && read_ahead->Checks()) {
				const auto address = reinterpret_cast<uint64_t>(execution.m_next_buffer.data());
				const auto size    = execution.m_next_buffer.size_bytes();
				auto&      cache   = m_renderer.GetBufferCache();
				const bool guest   = GuestRange {address, size}.Valid();
				read_ahead->NextBuffer(guest && cache.IsRegionGpuModified(address, size),
				                       guest && cache.HasGpuDirtyBytes(address, size));
			}
			// Chains and taken branches reuse the fetcher; only calls retain a return cursor.
			if (execution.m_chain) {
				cursor = {execution.m_next_buffer};
			} else {
				execution.m_buffer_stack.push_back({execution.m_next_buffer});
			}
			execution.m_next_buffer = {};
		}
	}
	if (draw_runs != nullptr && !draw_runs->Empty()) {
		RecordNotedDraws();
		ProcessBetweenPackets(); // Stamps what they wrote before the list is submitted.
	}
}

// Lets the helper go on from the packet at hand, with the registers it has.
void CommandProcessor::ResumeReadAhead(const Pm4Execution& execution) {
	std::vector<std::span<const uint32_t>> rest;
	for (const auto& cursor: execution.m_buffer_stack | std::views::reverse) {
		if (const auto left = cursor.commands.subspan(cursor.offset_dw); !left.empty()) {
			rest.push_back(left);
		}
	}
	std::vector<std::pair<uint32_t, uint32_t>> registers;
	const auto stage = [&](uint32_t pgm, uint64_t address, uint32_t rsrc2, uint32_t user_sgpr,
	                       uint32_t user_data, std::span<const uint32_t> values) {
		registers.emplace_back(pgm, static_cast<uint32_t>(address >> 8u));
		registers.emplace_back(pgm + 1u, static_cast<uint32_t>(address >> 40u) & 0xffu);
		// All stages keep the count of their user registers in the same bits.
		registers.emplace_back(rsrc2, (user_sgpr & 0x1fu) << 1u | (user_sgpr >> 5u) << 27u);
		for (uint32_t i = 0; i < values.size(); ++i) registers.emplace_back(user_data + i, values[i]);
	};
	const auto& vs = m_sh_ctx.GetVs();
	const auto& ps = m_sh_ctx.GetPs();
	const auto& cs = m_sh_ctx.GetCs();
	stage(Pm4::SPI_SHADER_PGM_LO_ES, vs.es_regs.data_addr, Pm4::SPI_SHADER_PGM_RSRC2_GS,
	      vs.gs_regs.rsrc2.user_sgpr, Pm4::SPI_SHADER_USER_DATA_GS_0, vs.gs_user_sgpr.value);
	stage(Pm4::SPI_SHADER_PGM_LO_PS, ps.ps_regs.data_addr, Pm4::SPI_SHADER_PGM_RSRC2_PS,
	      ps.ps_regs.rsrc2.user_sgpr, Pm4::SPI_SHADER_USER_DATA_PS_0, ps.ps_user_sgpr.value);
	stage(Pm4::COMPUTE_PGM_LO, cs.cs_regs.data_addr, Pm4::COMPUTE_PGM_RSRC2, cs.cs_regs.user_sgpr,
	      Pm4::COMPUTE_USER_DATA_0, std::span(cs.cs_user_sgpr.value).first(16));
	registers.emplace_back(Pm4::SPI_SHADER_USER_DATA_ADDR_LO_GS,
	                       static_cast<uint32_t>(vs.gs_regs.user_data_addr));
	registers.emplace_back(Pm4::SPI_SHADER_USER_DATA_ADDR_HI_GS,
	                       static_cast<uint32_t>(vs.gs_regs.user_data_addr >> 32u));
	registers.emplace_back(Pm4::COMPUTE_NUM_THREAD_X, cs.cs_regs.num_thread_x);
	registers.emplace_back(Pm4::COMPUTE_NUM_THREAD_Y, cs.cs_regs.num_thread_y);
	registers.emplace_back(Pm4::COMPUTE_NUM_THREAD_Z, cs.cs_regs.num_thread_z);
	m_renderer.GetPipelineCache().GetReadAhead()->Resume(std::move(rest), std::move(registers),
	                                                     GetDispatchIndirectArgsBaseAddress());
}

bool CommandProcessor::NoteDraw(const std::variant<DrawIndexArgs, DrawAutoArgs>& args) {
	auto* runs = m_renderer.GetDrawRuns();
	if (runs == nullptr || g_current_execution == nullptr || graphics_debug_dump_enabled())
	    [[unlikely]] {
		return false;
	}
	if (runs->Full()) [[unlikely]] {
		RecordNotedDraws(DrawRuns::MaxDraws - DrawRuns::DrawsPerPart);
		PerfDiag::GetStats().run_parts.fetch_add(1, std::memory_order_relaxed);
	}
	runs->Add(std::visit([](const auto& draw) { return NotedArgs {draw}; }, args),
	          m_renderer.GetPipelineCache().GetReadAhead()->Here(), PerfDiag::g_cp_opcode,
	          {m_ctx, m_ucfg, m_sh_ctx}, std::exchange(m_context_changed, false));
	return true;
}

bool CommandProcessor::NoteDispatch(uint32_t x, uint32_t y, uint32_t z, uint32_t mode) {
	auto*       runs      = m_renderer.GetDrawRuns();
	auto&       pipelines = m_renderer.GetPipelineCache();
	const auto* execution = g_current_execution;
	const bool  threads   = (mode & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0;
	const auto  can_note  = [&] {
		return pipelines.CanNoteDispatch(m_sh_ctx.GetCs(), threads, runs->Window(),
		                                 GetScheduler().WorkCount());
	};
	// A dispatch that ran before and waits for GPU-written words goes on as it began.
	if (g_dispatch_runs == 0 || runs == nullptr || execution == nullptr ||
	    PerfDiag::g_cp_opcode != Pm4::IT_DISPATCH_DIRECT || !execution->m_missing_inputs.empty() ||
	    ComputeOverlapLevel() < 2 || x == 0 || y == 0 || z == 0 || graphics_debug_dump_enabled() ||
	    !can_note()) {
		if (DispatchRepeats::g_enabled && x != 0 && y != 0 && z != 0 &&
		    (execution == nullptr || execution->m_missing_inputs.empty())) [[unlikely]] {
			DispatchRepeats::CountNotNoted(pipelines.WhyNotNoted(m_sh_ctx.GetCs(), threads));
		}
		return false;
	}
	if (runs->Full()) [[unlikely]] {
		RecordNotedDraws();
		if (!can_note()) {
			return false; // Those may have written words that this one waits for.
		}
	}
	pipelines.DispatchNoted(m_sh_ctx.GetCs());
	PerfDiag::GetStats().dispatches_noted.fetch_add(1, std::memory_order_relaxed);
	runs->Add(DispatchArgs {{x, y, z}, mode, IsAsyncComputeQueue()}, pipelines.GetReadAhead()->Here(),
	          PerfDiag::g_cp_opcode, {m_ctx, m_ucfg, m_sh_ctx}, false);
	return true;
}

void CommandProcessor::RepeatFlushes(const NotedFlushes& flushes) {
	if (flushes.count == 0) {
		return;
	}
	ProcessBetweenPackets();
	m_renderer.GetPageManager().FinishCloses();
	for (uint32_t i = 0; i < flushes.count; ++i) {
		m_renderer.GetBufferCache().EndDrawWindow();
	}
	m_renderer.GetDrawRuns()->FlushesDone(flushes.count);
	PerfDiag::NoteBdaCause(PerfDiag::WriteHistory::Packet, Pm4::IT_ACQUIRE_MEM);
	if (ChunkTrace::g_enabled) [[unlikely]] {
		ChunkTrace::Packet(Pm4::IT_ACQUIRE_MEM);
	}
	if (flushes.compute) {
		m_stops_for_compute = GetScheduler().ComputeBehind();
	}
}

void CommandProcessor::RecordNotedDraws(uint32_t kept) {
	auto* runs = m_renderer.GetDrawRuns();
	if (runs == nullptr || runs->Empty()) {
		return;
	}
	auto&      executor   = m_renderer.GetRenderExecutor();
	auto&      read_ahead = *m_renderer.GetPipelineCache().GetReadAhead();
	const auto here       = read_ahead.Here();
	const auto opcode     = PerfDiag::g_cp_opcode;
	do {
		const DispatchRepeats::TimedDispatch timed(runs->HoldsDispatches());
		auto& draw = runs->Next();
		RepeatFlushes(draw.flushes);
		// The first follows on what was done before its packet.
		ProcessBetweenPackets();
		read_ahead.GoTo(draw.place);
		PerfDiag::g_cp_opcode = draw.opcode;
		const auto* dispatch  = std::get_if<DispatchArgs>(&draw.args);
		if (dispatch != nullptr) {
			// It reads only the compute part of the shaders, see DrawRuns::Add. The rest just has to exist.
			GetScheduler().BindRegisters(m_ctx, m_ucfg, draw.shaders);
		} else {
			GetScheduler().BindRegisters(*draw.context, draw.user_config, draw.shaders);
		}
		if (const auto* following = g_fetch_ahead ? runs->Following() : nullptr) {
			executor.FetchAhead(*following);
		}
		if (dispatch != nullptr) {
			GetScheduler().CountWork();
			const auto& [x, y, z] = dispatch->groups;
			const auto waited     = m_renderer.GetBufferCache().UnfinishedReads();
			executor.DispatchDirect(GetScheduler().Buffer(), x, y, z, dispatch->mode, dispatch->async_compute,
			                        nullptr, &draw);
			if (m_renderer.GetBufferCache().UnfinishedReads() != waited) [[unlikely]] {
				m_renderer.GetPipelineCache().DispatchWaited(draw.shaders.GetCs());
			}
			runs->Done();
			continue;
		}
		CountDraw(&draw);
		bool drawn = false;
		if (const auto* indexed = std::get_if<DrawIndexArgs>(&draw.args)) {
			drawn = executor.DrawIndex(CurrentBuffer(), *indexed, &draw);
		} else {
			drawn = executor.DrawAuto(CurrentBuffer(), std::get<DrawAutoArgs>(draw.args), &draw);
		}
		EXIT_IF(!drawn); // Only draws whose records the CPU has to read are not, and those are not noted.
		runs->Done();
	} while (runs->Pending() > kept);
	if (runs->Empty()) [[likely]] {
		RepeatFlushes(runs->TakeFlushes());
	}
	// Before the caller can submit: a write noted for a later tick than its dispatch on the compute queue
	// would count as finished without it.
	if (m_renderer.GetBufferCache().StampGpuWrites()) {
		GetScheduler().SubmitRecorded();
	}
	GetScheduler().BindRegisters(m_ctx, m_ucfg, m_sh_ctx);
	read_ahead.GoTo(here);
	PerfDiag::g_cp_opcode = opcode;
}

void CommandProcessor::SetIndexType(uint32_t index_type_and_size) {
	m_index_type_and_size = index_type_and_size & 0x3u;
}

void CommandProcessor::SetIndexBaseAddress(uint64_t index_base_addr) {
	m_index_base_addr = index_base_addr;
}

void CommandProcessor::SetIndexBufferSize(uint32_t index_buffer_size) {
	m_index_buffer_size = index_buffer_size;
}

void CommandProcessor::SetDrawIndirectArgsBaseAddress(uint64_t draw_indirect_args_base_addr) {
	m_draw_indirect_args_base_addr = draw_indirect_args_base_addr;
}

void CommandProcessor::SetDispatchIndirectArgsBaseAddress(
    uint64_t dispatch_indirect_args_base_addr) {
	m_dispatch_indirect_args_base_addr = dispatch_indirect_args_base_addr;
}

void CommandProcessor::SetNumInstances(uint32_t num_instances) {
	if (num_instances == 0) {
		num_instances = 1;
	}

	m_num_instances      = num_instances;
	m_num_instances_addr = 0;
	m_counted_draws.clear();
}

uint32_t CommandProcessor::ReadDword(uint64_t address) {
	PerfDiag::ScopedWaitReason scope(PerfDiag::WaitReason::CommandProcessorRead);
	PerfDiag::g_reader = {};
	if (LibKernel::Memory::NeedsGpuReadback(address, sizeof(uint32_t))) {
		PerfDiag::RecordCpRead(address);
	}
	uint32_t value = 0;
	LibKernel::Memory::ReadGuestMemory(address, &value, sizeof(value));
	return value;
}

std::optional<uint32_t> CommandProcessor::NumInstances() {
	for (auto draws = m_counted_draws.rbegin(); draws != m_counted_draws.rend(); ++draws) {
		if (!CanRead(draws->count_addr, sizeof(uint32_t))) {
			return {};
		}
		const auto count = std::min(ReadDword(draws->count_addr), draws->max_count);
		if (count != 0) {
			m_num_instances_addr = draws->records + uint64_t {count - 1} * draws->stride +
			                       offsetof(vk::DrawIndirectCommand, instanceCount);
			break;
		}
	}
	m_counted_draws.clear();
	if (m_num_instances_addr != 0) {
		if (!CanRead(m_num_instances_addr, sizeof(uint32_t))) {
			return {};
		}
		m_num_instances      = ReadDword(m_num_instances_addr);
		m_num_instances_addr = 0;
	}
	return m_num_instances;
}

void CommandProcessor::SetPredication(uint32_t condition, uint32_t op, uint32_t wait_op,
                                      const volatile void* address) {
	uint64_t value = 0;

	GuestQueryStats::NotePredication(condition, op, wait_op);
	switch (op) {
		case 0x00:
			m_predicate_skip = false;
			return;
		case 0x01: {
			EXIT_NOT_IMPLEMENTED(address == nullptr);
			m_renderer.GetOcclusionQueries().Publish();
			// One begin/end pair per DB; bit 63 marks each counter ready.
			constexpr uint64_t ready_bit = 1ull << 63u;
			const auto* results = reinterpret_cast<const volatile uint64_t*>(address);
			for (uint32_t db = 0; db < 16u; db++) {
				const auto begin = results[db * 2u];
				const auto end   = results[db * 2u + 1u];
				if ((begin & end & ready_bit) == 0) {
					if (wait_op == 0) {
						GuestQueryStats::NoteStopped();
						SuspendPm4();
					} else {
						m_predicate_skip = false;
					}
					return;
				}
				value += end - begin;
			}
		} break;
		case 0x03:
			// The wait selector applies only to Z-pass query readiness.
			EXIT_NOT_IMPLEMENTED(address == nullptr);
			if (!CanRead(reinterpret_cast<uint64_t>(address), sizeof(value))) {
				return;
			}
			LibKernel::Memory::ReadGuestMemory(reinterpret_cast<uint64_t>(address), &value, sizeof(value));
			break;
		default: EXIT("unknown predication op: 0x%08" PRIx32 "\n", op);
	}
	switch (condition) {
		case 0x00: m_predicate_skip = (value != 0); break;
		case 0x01: m_predicate_skip = (value == 0); break;
		default: EXIT("unknown predication condition: 0x%08" PRIx32 "\n", condition);
	}
}

// Submits the recorded work every N draws so the host GPU starts before a long buffer ends.
void CommandProcessor::CountDraw(const NotedDraw* noted) {
	if (g_current_execution != nullptr && g_current_execution->IsAwaitingReadback()) [[unlikely]] {
		return; // Counted before its packet was suspended.
	}
	if (m_open_queries != 0) [[unlikely]] {
		GuestQueryStats::NoteDrawInQuery();
	}
	const bool pass_change = g_submit_between_passes &&
	                         m_renderer.GetRenderExecutor().ChangesPass(GetScheduler().Buffer(), noted);
	GetScheduler().CountWork(pass_change);
	if (m_flush_draws == 0) {
		return;
	}
	if (m_draws == m_flush_draws) {
		if (GetScheduler().CoalesceSubmitEnabled()) {
			GetScheduler().QueueBuffer();
		} else {
			GetScheduler().Flush();
		}
		m_draws = 0;
	}
	m_draws++;
}

void CommandProcessor::DrawIndex(DrawIndexArgs args) {
	args.index_type_and_size = m_index_type_and_size;
	const bool count_known   = m_num_instances_addr == 0 && m_counted_draws.empty();
	if (args.instance_count == 0 && count_known) {
		args.instance_count = m_num_instances;
	}
	if (args.instance_count != 0 && NoteDraw(args)) [[likely]] {
		return;
	}
	RecordNotedDraws();
	CountDraw();
	if (args.instance_count == 0) {
		const auto instances = NumInstances();
		if (!instances) return;
		args.instance_count = *instances;
	}
	m_renderer.GetRenderExecutor().DrawIndex(CurrentBuffer(), args);
}

const void* CommandProcessor::IndexAddress(uint32_t first_index) const {
	uint64_t index_size = 0;
	switch (m_index_type_and_size) {
		case 0: index_size = 2; break;
		case 1: index_size = 4; break;
		case 2: index_size = 1; break;
		default: EXIT("unknown index_type_and_size: %u\n", m_index_type_and_size);
	}
	return reinterpret_cast<const void*>(m_index_base_addr + first_index * index_size);
}

void CommandProcessor::DrawIndexOffset(uint32_t index_offset, uint32_t index_count) {
	DrawIndex({.index_count = index_count, .index_addr = IndexAddress(index_offset)});
}

static void PatchIndirectDrawOffsets(CommandProcessor& cp, IndirectDrawRegisters registers,
                                     uint32_t vertex_offset, uint32_t instance_offset,
                                     uint32_t first_index, uint32_t draw_index) {
	const auto write = [&](uint32_t location, uint32_t value) {
		if (location == Pm4::SH_NOP) {
			return;
		}
		EXIT_NOT_IMPLEMENTED(location >= Pm4::SH_NUM ||
		                     g_hw_sh_indirect_func[location] == nullptr);
		g_hw_sh_indirect_func[location](cp, location, value);
	};
	write(registers.vertex_offset, vertex_offset);
	write(registers.instance_offset, instance_offset);
	write(registers.index_offset, first_index);
	write(registers.draw_index, draw_index);
}

// Notes the user-data slots the packet patches, or returns why the shaders cannot read the offsets from
// GPU records. For patches the vertex shader has the HS registers, the evaluation shader the GS ones.
static CpuRecords IndirectDrawOffsets(IndirectDrawRegisters registers, bool patches,
                                      DrawIndirectArgs& records) {
	if (registers.index_offset != Pm4::SH_NOP) {
		return CpuRecords::FirstIndex;
	}
	if (registers.draw_index != Pm4::SH_NOP) {
		return CpuRecords::DrawIndex;
	}
	auto& gs_offsets = patches ? records.evaluation_offsets : records.offsets;
	for (const auto [location, offset]:
	     {std::pair {registers.vertex_offset, &ShaderIndirectOffsets::vertex},
	      std::pair {registers.instance_offset, &ShaderIndirectOffsets::instance}}) {
		if (location == Pm4::SH_NOP) {
			continue;
		}
		const uint32_t gs_slot = location - Pm4::SPI_SHADER_USER_DATA_GS_0;
		const uint32_t hs_slot = location - Pm4::SPI_SHADER_USER_DATA_HS_0;
		if (gs_slot < HW::UserSgprInfo::SGPRS_MAX) {
			gs_offsets.*offset = static_cast<uint8_t>(gs_slot);
		} else if (patches && hs_slot < HW::UserSgprInfo::SGPRS_MAX) {
			records.offsets.*offset = static_cast<uint8_t>(hs_slot);
		} else {
			return CpuRecords::Register;
		}
	}
	return CpuRecords::None;
}

void CommandProcessor::DrawIndirectMulti(uint32_t data_offset, uint32_t max_count_or_count,
                                         const volatile uint32_t* count_addr,
                                         uint32_t stride_in_bytes, IndirectDrawRegisters registers,
                                         uint32_t draw_initiator, bool indexed) {
	EXIT_NOT_IMPLEMENTED((draw_initiator & ~0x20u) != (indexed ? 0u : 2u));
	EXIT_NOT_IMPLEMENTED(m_draw_indirect_args_base_addr == 0);
	// The guest records match Vulkan's indirect commands byte for byte.
	EXIT_NOT_IMPLEMENTED((stride_in_bytes & 3u) != 0 ||
	                     stride_in_bytes < (indexed ? sizeof(vk::DrawIndexedIndirectCommand)
	                                                : sizeof(vk::DrawIndirectCommand)));

	auto&      executor  = m_renderer.GetRenderExecutor();
	const auto args_addr = m_draw_indirect_args_base_addr + data_offset;
	// The GPU reads the records if the shaders allow; the VS prolog removes Vulkan's bases
	// from the index VGPRs and copies them only to the user SGPRs the packet patches.
	DrawIndirectArgs records {args_addr, max_count_or_count, stride_in_bytes};
	const bool       patches     = m_ucfg.GetPrimType() == Prospero::PrimitiveType::kPatch;
	auto             by_cpu      = IndirectDrawOffsets(registers, patches, records);
	const bool       gpu_records = by_cpu == CpuRecords::None;
	const auto       by_index    = [&] {
		return DrawIndexArgs {.index_count         = m_index_buffer_size,
		                      .index_addr          = IndexAddress(0),
		                      .index_type_and_size = m_index_type_and_size,
		                      .indirect            = records};
	};
	const auto draw = [&] {
		if (!gpu_records) {
			return false;
		}
		if (!indexed) {
			return executor.DrawAuto(CurrentBuffer(), {.indirect = records});
		}
		return m_index_buffer_size != 0 && executor.DrawIndex(CurrentBuffer(), by_index());
	};
	// NUM_INSTANCES keeps the last draw's instance count.
	const auto keep_instances = [&](uint32_t draw_count) {
		Common::DebugCounters::Add(Common::DebugCounters::Counter::IndirectDraws, draw_count);
		m_counted_draws.clear();
		m_num_instances_addr = args_addr + static_cast<uint64_t>(draw_count - 1) * stride_in_bytes +
		                       offsetof(vk::DrawIndirectCommand, instanceCount);
	};
	// Where the CPU reads the records it also writes registers, which draws after it take over. So those are
	// not noted, nor those whose count is in memory.
	if (gpu_records && count_addr == nullptr && max_count_or_count != 0 &&
	    (!indexed || m_index_buffer_size != 0) && !IndirectDrawMayNeedCpu(m_ctx, m_ucfg, m_sh_ctx, records) &&
	    (indexed ? NoteDraw(by_index()) : NoteDraw(DrawAutoArgs {.indirect = records}))) [[likely]] {
		PerfDiag::GetStats().indirect_noted.fetch_add(1, std::memory_order_relaxed);
		keep_instances(max_count_or_count);
		return;
	}
	PerfDiag::GetStats().indirect_at_once.fetch_add(1, std::memory_order_relaxed);
	if (const auto* runs = m_renderer.GetDrawRuns(); runs != nullptr && !runs->Empty()) {
		RecordNotedDraws();
		// The plain loads below get what those draws wrote only from closed pages.
		m_renderer.GetPageManager().FinishCloses();
	}
	CountDraw();
	// A count the GPU just wrote would stall the CPU until the GPU caught up.
	const auto count_address = reinterpret_cast<uint64_t>(count_addr);
	if (gpu_records && max_count_or_count != 0 && count_addr != nullptr &&
	    m_renderer.GetGraphics().draw_indirect_count_enabled && (count_address & 3u) == 0 &&
	    LibKernel::Memory::NeedsGpuReadback(count_address, sizeof(uint32_t)) &&
	    m_renderer.IsMapped(args_addr, uint64_t {max_count_or_count} * stride_in_bytes)) {
		records.count_address = count_address;
		if (draw()) {
			PerfDiag::GetStats().gpu_draw_counts.fetch_add(1, std::memory_order_relaxed);
			m_counted_draws.push_back(
			    {args_addr, count_address, max_count_or_count, stride_in_bytes});
			return;
		}
		records.count_address = 0;
	}

	if (count_addr != nullptr && !CanRead(count_address, sizeof(uint32_t))) {
		return;
	}
	const auto draw_count = count_addr == nullptr
	                            ? max_count_or_count
	                            : std::min(ReadDword(count_address), max_count_or_count);
	if (draw_count == 0) {
		return;
	}
	records.count          = draw_count;
	const bool drawn       = draw();
	const auto record_size = indexed ? sizeof(vk::DrawIndexedIndirectCommand)
	                                 : sizeof(vk::DrawIndirectCommand);
	if (!drawn && !CanRead(args_addr, uint64_t {draw_count - 1u} * stride_in_bytes + record_size)) {
		return;
	}
	keep_instances(draw_count);
	if (drawn) {
		return;
	}
	if (patches) {
		if (gpu_records) {
			by_cpu = indexed && m_index_buffer_size == 0 ? CpuRecords::NoIndexBuffer : CpuRecords::Shaders;
		}
		executor.GetShadowProbes().NoteTessCpuRecords(by_cpu);
	}

	const uint32_t max_indices = m_index_buffer_size != 0 ? m_index_buffer_size : UINT32_MAX;
	for (uint32_t i = 0; i < draw_count; i++) {
		const auto addr = args_addr + static_cast<uint64_t>(i) * stride_in_bytes;
		if (!indexed) {
			vk::DrawIndirectCommand args;
			LibKernel::Memory::ReadGuestMemory(addr, &args, sizeof(args));
			PatchIndirectDrawOffsets(*this, registers, args.firstVertex, args.firstInstance, 0, i);
			executor.DrawAuto(CurrentBuffer(), {.vertex_count   = args.vertexCount,
			                                    .instance_count = args.instanceCount,
			                                    .first_vertex   = args.firstVertex,
			                                    .first_instance = args.firstInstance,
			                                    .offset_source  = DrawOffsetSource::IndirectArgs});
			continue;
		}

		vk::DrawIndexedIndirectCommand args;
		LibKernel::Memory::ReadGuestMemory(addr, &args, sizeof(args));
		PatchIndirectDrawOffsets(*this, registers, static_cast<uint32_t>(args.vertexOffset),
		                         args.firstInstance, args.firstIndex, i);
		executor.DrawIndex(CurrentBuffer(), {.index_count = std::min(args.indexCount, max_indices),
		                                     .index_addr  = IndexAddress(args.firstIndex),
		                                     .instance_count      = args.instanceCount,
		                                     .index_type_and_size = m_index_type_and_size,
		                                     .base_vertex         = args.vertexOffset,
		                                     .first_instance      = args.firstInstance,
		                                     .offset_source = DrawOffsetSource::IndirectArgs});
	}
}

template <typename Dispatch>
void CommandProcessor::DispatchWithInputs(Dispatch&& dispatch) {
	// Outside a command buffer no packet can run again.
	auto* execution = g_current_execution;
	if (execution == nullptr || ComputeOverlapLevel() < 2) {
		// Nothing tells here whether the guest ordered the dispatch, or it does not count.
		m_renderer.GetBufferCache().EndDrawWindow();
	}
	if (execution == nullptr || execution->m_awaiting_since == std::chrono::steady_clock::time_point {}) {
		GetScheduler().CountWork();
	}
	if (execution == nullptr) {
		dispatch(nullptr);
		return;
	}
	auto& missing = execution->m_missing_inputs;
	do {
		bool ready = true;
		for (size_t i = 0; i < missing.size(); ++i) {
			PerfDiag::ScopedWaitReason scope(PerfDiag::WaitReason::ReadbackSrt);
			// Asks for all of them at once.
			if (!AwaitReadback(missing[i].first, missing[i].second)) {
				ready                     = false;
				execution->m_missing_last = i;
			}
		}
		if (!ready) {
			return;
		}
		if (PerfDiag::g_enabled && !missing.empty()) {
			const auto [address, size] = missing[execution->m_missing_last];
			const auto write           = PerfDiag::LatestGpuWrite(address, size);
			auto&      read            = PerfDiag::GetWriteHistory().suspended_reads[
			    {IsAsyncComputeQueue(), execution->m_missing_reader, write.writer, write.hash}];
			read.count++;
			read.unfinished += execution->m_missing_unfinished ? 1 : 0;
			read.uses |= execution->m_missing_uses;
			read.waited += std::chrono::steady_clock::now() - execution->m_missing_since;
			read.vaddr = address;
			read.size  = size;
		}
		if (g_note_readbacks == 2) [[unlikely]] {
			// The dispatches that follow are noted then, and other threads can only read what is there.
			PerfDiag::ScopedWaitReason scope(PerfDiag::WaitReason::ReadbackSrt);
			for (const auto& [address, size]: missing) m_renderer.GetBufferCache().ReadAround(address, size);
		}
		missing.clear();
		dispatch(&missing);
		if (!missing.empty()) {
			execution->m_missing_since      = std::chrono::steady_clock::now();
			execution->m_missing_reader     = ShaderRecompiler::IR::LastWalkedShader();
			execution->m_missing_last       = 0;
			execution->m_missing_uses       = ShaderRecompiler::IR::t_srt_readbacks.uses;
			execution->m_missing_unfinished = std::ranges::any_of(missing, [&](const auto& range) {
				return m_renderer.GetBufferCache().HasUnfinishedWrites(range.first, range.second);
			});
		}
	} while (!missing.empty());
}

void CommandProcessor::DispatchDirect(uint32_t thread_group_x, uint32_t thread_group_y,
                                      uint32_t thread_group_z, uint32_t mode) {
	m_sh_ctx.SetCsWaveSize(Pm4::ComputeWaveSize(mode));
	if (NoteDispatch(thread_group_x, thread_group_y, thread_group_z, mode)) {
		return;
	}
	RecordNotedDraws();
	DispatchWithInputs([&](std::vector<std::pair<uint64_t, uint64_t>>* missing) {
		m_renderer.GetRenderExecutor().DispatchDirect(GetScheduler().Buffer(), thread_group_x,
		                                              thread_group_y, thread_group_z, mode,
		                                              IsAsyncComputeQueue(), missing);
	});
	if (const auto* execution = g_current_execution;
	    execution != nullptr && execution->m_missing_inputs.empty() && !execution->m_suspended) [[likely]] {
		m_renderer.GetPipelineCache().DispatchDone(m_sh_ctx.GetCs(), m_renderer.GetBufferCache().DrawWindow(),
		                                           GetScheduler().WorkCount());
	}
}

void CommandProcessor::ProcessPssr(const Pssr::Request& request) {
	EXIT_NOT_IMPLEMENTED(IsAsyncComputeQueue());
	m_renderer.GetRenderExecutor().ProcessPssr(CurrentBuffer(), request);
}

void CommandProcessor::DispatchIndirect(uint64_t args_addr, uint32_t mode) {
	EXIT_NOT_IMPLEMENTED(args_addr == 0 || (args_addr & 3u) != 0);
	auto&          executor  = m_renderer.GetRenderExecutor();
	constexpr auto args_size = sizeof(vk::DispatchIndirectCommand);
	if ((mode & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0 &&
	    (!g_gpu_thread_counts || !LibKernel::Memory::NeedsGpuReadback(args_addr, args_size) ||
	     executor.NeedsCpuThreadCounts(m_sh_ctx.GetCs().cs_regs.data_addr))) {
		if (!CanRead(args_addr, args_size)) {
			return;
		}
		vk::DispatchIndirectCommand args;
		LibKernel::Memory::ReadGuestMemory(args_addr, &args, sizeof(args));
		DispatchDirect(args.x, args.y, args.z, mode);
		return;
	}
	m_sh_ctx.SetCsWaveSize(Pm4::ComputeWaveSize(mode));
	bool dispatched = true;
	DispatchWithInputs([&](std::vector<std::pair<uint64_t, uint64_t>>* missing) {
		dispatched = executor.DispatchIndirect(CurrentBuffer(), args_addr, mode,
		                                       IsAsyncComputeQueue(), missing);
	});
	if (!dispatched) [[unlikely]] {
		DispatchIndirect(args_addr, mode); // Now with the counts read here.
	}
}

void CommandProcessor::DrawIndexAuto(DrawAutoArgs args) {
	if (args.instance_count == 0 && m_num_instances_addr == 0 && m_counted_draws.empty()) {
		args.instance_count = m_num_instances;
	}
	if (args.instance_count != 0 && NoteDraw(args)) [[likely]] {
		return;
	}
	RecordNotedDraws();
	CountDraw();
	if (args.instance_count == 0) {
		// An instance count inherited from a record the GPU just wrote can stay on the GPU.
		if (m_counted_draws.empty() && m_num_instances_addr != 0 &&
		    LibKernel::Memory::NeedsGpuReadback(m_num_instances_addr, sizeof(uint32_t))) {
			args.instance_count_address = m_num_instances_addr;
			if (m_renderer.GetRenderExecutor().DrawAuto(CurrentBuffer(), args)) {
				PerfDiag::GetStats().gpu_instance_counts.fetch_add(1, std::memory_order_relaxed);
				return;
			}
			args.instance_count_address = 0;
		}
		const auto instances = NumInstances();
		if (!instances) return;
		args.instance_count = *instances;
	}
	m_renderer.GetRenderExecutor().DrawAuto(CurrentBuffer(), args);
}

void CommandProcessor::WaitFlipDone(const uint64_t* label) {
	BufferFlush();

	m_renderer.GetVideoOut().WaitFlipDone(label);
}

void CommandProcessor::ReleaseMem(uint32_t data_sel, uint32_t interrupt_selector, void* address,
                                  uint64_t data, uint32_t interrupt_context_id,
                                  bool gl2_writeback) {
	if (graphics_debug_dump_enabled()) {
		LOGF("CommandProcessor::ReleaseMem()\n"
		     "\t data_sel           = %" PRIu32 "\n"
		     "\t interrupt_selector = %" PRIu32 "\n"
		     "\t address            = 0x%016" PRIx64 "\n"
		     "\t data               = 0x%016" PRIx64 "\n"
		     "\t interrupt_context  = 0x%08" PRIx32 "\n",
		     data_sel, interrupt_selector, reinterpret_cast<uint64_t>(address), data,
		     interrupt_context_id);
	}

	// QueuedInterrupt: kNone, kOnly, kAfterWriteConfirm, kDataAfterWriteConfirm, kSendIntCtx.
	EXIT_NOT_IMPLEMENTED(interrupt_selector > 4);
	const bool interrupt = (interrupt_selector != 0 && interrupt_selector != 3);
	// kSendIntCtx has no label, and kOnly writes none on graphics queues.
	if (address == nullptr || interrupt_selector == 4 ||
	    (interrupt_selector == 1 && !IsAsyncComputeQueue())) {
		data_sel = 0;
	}
	// A GL2 writeback makes GPU writes CPU-visible even without a signal.
	if (gl2_writeback) {
		WriteBackImages();
	}
	if (data_sel == 0 && !interrupt) {
		return;
	}
	if (WaitLog::g_touch) [[unlikely]] {
		WaitLog::NoteRelease(static_cast<uint32_t>(IsAsyncComputeQueue() ? m_interrupt_event_id - 0x20 + 1 : 0));
	}
	// Dispatches on the card's compute queue run beside the work after them, so the guest learns of
	// their end when it comes. Reading GDS waits for everything anyway.
	if (data_sel != 5 && GetScheduler().ComputeBehind()) [[unlikely]] {
		// An interrupt also waits for the list's other work, as below.
		m_needs_flush |= interrupt;
		Common::UniqueFunction<void> trigger;
		if (interrupt) {
			trigger = [this, interrupt_context_id] {
				m_renderer.TriggerInterrupt(m_interrupt_event_id, interrupt_context_id);
			};
		}
		const uint64_t size = data_sel == 0 ? 0 : data_sel == 1 ? sizeof(uint32_t) : sizeof(uint64_t);
		// A clock or GDS value is not known before the store.
		std::optional<uint64_t> value;
		if (data_sel == 1) {
			value = static_cast<uint32_t>(data);
		} else if (data_sel == 2) {
			value = data;
		}
		GetScheduler().AfterCompute(
		    [this, data_sel, address, data] { StoreEndOfPipe(data_sel, address, data); },
		    reinterpret_cast<uint64_t>(address), size, std::move(trigger), value);
		return;
	}

	// Dumped occlusion counters are written before any end-of-pipe signal reaches the guest.
	m_renderer.GetOcclusionQueries().Publish();
	StoreEndOfPipe(data_sel, address, data);

	// GuestGpu::Process's end-of-slice flush submits the work this interrupt waits on.
	if (interrupt) {
		m_needs_flush = true;
		GetScheduler().DeferPriorityOperation(
		    [&renderer = m_renderer, event_id = m_interrupt_event_id, interrupt_context_id] {
			    renderer.TriggerInterrupt(event_id, interrupt_context_id);
		    });
	}
}

void CommandProcessor::StoreEndOfPipe(uint32_t data_sel, void* address, uint64_t data) {
	GetScheduler().NoteGuestSignal(); // It may come between packets.
	// A label beside GPU-written bytes goes to the backing store, so they are not downloaded.
	// Other labels go through the guest mapping: its fault keeps a clean cached copy current and
	// downloads GPU-written bytes under the label before the store.
	const auto write_label = [this, address](const void* value, uint64_t size) {
		const auto vaddr   = reinterpret_cast<uint64_t>(address);
		auto&      buffers = m_renderer.GetBufferCache();
		if (!GuestRange {vaddr, size}.Valid() || !buffers.IsRegionGpuModified(vaddr, size) ||
		    buffers.HasGpuDirtyBytes(vaddr, size) ||
		    !LibKernel::Memory::TryWriteBacking(vaddr, value, size)) {
			m_renderer.StoreOwn(vaddr, value, size);
		}
	};
	// EndOfPipeData: kNone, kImmediate32b, kImmediate64b, kRefClk; 5 reads GDS.
	switch (data_sel) {
		case 0: break;
		case 1: {
			const auto value = static_cast<uint32_t>(data);
			write_label(&value, sizeof(value));
			break;
		}
		case 3: data = Sync::ReadReferenceClock(); [[fallthrough]];
		case 2: write_label(&data, sizeof(data)); break;
		case 5: {
			GetScheduler().Finish();
			const auto gds = static_cast<uint32_t>(data);
			Sync::ReadGds(*m_renderer.GetBufferCache().GetGdsBuffer(),
			              static_cast<uint32_t*>(address), gds & 0xffffu, gds >> 16u);
			break;
		}
		default: EXIT("unknown release_mem data selector: %" PRIu32 "\n", data_sel);
	}
	if (WaitLog::g_touch) [[unlikely]] {
		WaitLog::NoteGiven(static_cast<uint32_t>(IsAsyncComputeQueue() ? m_interrupt_event_id - 0x20 + 1 : 0));
	}
}

void CommandProcessor::WriteBackImages() {
	// GPU-written images are copied back without holding any signal: a held signal exposes the host
	// GPU's speed. Guest accesses to them wait for the copies.
	// Dispatches on the compute queue write no images, so the copies do not wait for them.
	// shortcut: copies in the tick of such dispatches still land with them; submit first if a game that
	// needs image readbacks uses the compute queue.
	const CommandScheduler::HoistScope hoist(GetScheduler());
	if (m_renderer.GetTextureCache().WriteBackImages()) {
		GetScheduler().Flush();
	}
}

void CommandProcessor::TriggerEvent(uint32_t event_type, uint32_t event_index,
                                    uint64_t event_address) {
	if (graphics_debug_dump_enabled()) {
		LOGF("CommandProcessor::TriggerEvent()\n"
		     "\t event_type  = 0x%08" PRIx32 "\n"
		     "\t event_index = 0x%08" PRIx32 "\n"
		     "\t address     = 0x%016" PRIx64 "\n",
		     event_type, event_index, event_address);
	}

	const auto valid_cache_event_index = event_index == 0x00000000 || event_index == 0x00000007;
	// Partial flushes and cache writebacks only order GPU work, which the renderer's resource
	// barriers already order.
	switch (event_type) {
		// CsPartialFlush, GsPartialFlush, PsPartialFlush.
		case 0x00000007: m_stops_for_compute = GetScheduler().ComputeBehind(); break;
		case 0x0000000f:
		case 0x00000010: break;
		// CbDbDataWritebackInvalidate, CbDataWritebackInvalidate, DbDataWritebackInvalidate,
		// DbMetadataWritebackInvalidate, CbMetadataWritebackInvalidate.
		case 0x00000016:
		case 0x00000031:
		case 0x0000002a:
		case 0x0000002c:
		case 0x0000002e:
			if (!valid_cache_event_index) {
				EXIT("unknown event type: 0x%08" PRIx32 ", 0x%08" PRIx32 "\n", event_type,
				     event_index);
			}
			break;
		case 0x0000000d:
		case 0x0000000e:
		case 0x00000012:
		case 0x00000017:
		case 0x00000018:
		case 0x00000019:
		case 0x0000001a:
		case 0x0000001b:
		case 0x00000038:
		case 0x0000003a:
			LOGF("\t temporary: ignoring unsupported event_write type 0x%08" PRIx32
			     ", index 0x%08" PRIx32 "\n",
			     event_type, event_index);
			break;
		case 0x00000039: {
			if (event_index != 0x00000001 || event_address == 0 || (event_address & 0x7u) != 0) {
				EXIT("invalid occlusion-counter dump: index=0x%08" PRIx32 ", address=0x%016" PRIx64
				     "\n",
				     event_index, event_address);
			}
			// Begins dump to the results, ends 8 bytes into them.
			const bool begins = (event_address & 8u) == 0;
			GuestQueryStats::NoteDump(begins);
			if (begins) {
				m_open_queries++;
			} else if (m_open_queries != 0) {
				m_open_queries--;
			}
			if (auto& queries = m_renderer.GetOcclusionQueries(); queries.Enabled()) {
				queries.Dump(event_address);
				break;
			}
			static std::once_flag warning_once;
			std::call_once(warning_once, [] {
				std::printf("Warning: game uses occlusion queries, which are treated as always "
				            "visible without --occlusion-queries; GPU usage may be higher and FPS "
				            "may be lower.\n");
			});

			// Without host occlusion queries, publish an always-visible result. The PS5 layout
			// contains one interleaved begin/end pair per DB, and bit 63 marks a result ready.
			constexpr uint64_t ready_bit    = 1ull << 63u;
			constexpr uint64_t counter_mask = ready_bit - 1u;
			auto*              results      = reinterpret_cast<volatile uint64_t*>(event_address);
			const auto         value        = ready_bit | m_synthetic_occlusion_counter;
			for (uint32_t db = 0; db < 16u; db++) {
				results[db * 2u] = value;
			}
			m_synthetic_occlusion_counter = (m_synthetic_occlusion_counter + 1u) & counter_mask;
			break;
		}
		default:
			EXIT("unknown event type: 0x%08" PRIx32 ", 0x%08" PRIx32 "\n", event_type, event_index);
	}
}

void CommandProcessor::Flip(int handle, int index, int flip_mode, int64_t flip_arg) {
	if (graphics_debug_dump_enabled()) {
		LOGF("CommandProcessor::Flip()\n");
	}
	m_renderer.GetOcclusionQueries().Publish();

	auto& command = CurrentBuffer();
	auto  request = Sync::PrepareVideoOutFlip(command, handle, index, flip_mode, flip_arg);
	GetScheduler().DeferPriorityOperation(
	    [&renderer = m_renderer, request] { renderer.GetVideoOut().CompleteFlip(request); });
	if (GetScheduler().CoalesceSubmitEnabled() || GetScheduler().PoolReuseEnabled()) {
		GetScheduler().FlushFrame();
	} else {
		GetScheduler().Flush();
	}
	m_needs_flush = false;
}

void CommandProcessor::PrepareCpuFlip(uint64_t request_id) {
	auto& command = CurrentBuffer();
	m_renderer.GetVideoOut().PrepareFlip(request_id, command);
	GetScheduler().DeferPriorityOperation(
	    [this, request_id] { m_renderer.GetVideoOut().CompleteFlip(request_id); });
	if (GetScheduler().CoalesceSubmitEnabled() || GetScheduler().PoolReuseEnabled()) {
		GetScheduler().FlushFrame();
	} else {
		GetScheduler().Flush();
	}
	m_needs_flush = false;
}

bool GuestGpu::IsGpuThread() noexcept {
	return g_gpu_state != nullptr;
}

} // namespace Libs::Graphics
