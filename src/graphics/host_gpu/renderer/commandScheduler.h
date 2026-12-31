#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDSCHEDULER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDSCHEDULER_H_

#include "common/common.h"
#include "common/uniqueFunction.h"
#include "graphics/host_gpu/renderer/cache/uploadJobs.h"
#include "graphics/host_gpu/renderer/chunkBuffers.h"
#include "graphics/host_gpu/renderer/dynamicState.h"
#include "graphics/host_gpu/renderer/masterSemaphore.h"
#include "graphics/host_gpu/renderer/perfDiag.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/submitTrial.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics {

class CardBurn;

// Times submissions on the GPU and, with KYTY_GPU_PROFILE=1, each draw and dispatch by shader and
// the work between them. A span runs from the end of everything before it to its own end, so the
// parts add up to the busy time. KYTY_GPU_PROFILE=2 leaves the overlap of dispatches on and times
// what lies between two barriers instead: now and then a list of these groups goes to stderr.
class GpuTimer {
public:
	// Work recorded between spans; without any, the time went to barriers and waiting.
	enum Work : uint32_t {
		BufferCopy    = 1,
		ImageUpload   = 2, // Detiling included.
		ImageReadback = 4,
		ImageCopy     = 8,
		Clear         = 16,
		RayTracing    = 32,
	};
	static void Note(Work work) {
		if (s_groups != nullptr) [[unlikely]] {
			s_groups->NoteGroup();
		}
		s_between |= work;
	}
	[[nodiscard]] static bool TimesGroups() { return s_groups != nullptr; }
	// Text for the next group, or for the open one of copies.
	static void Describe(std::string_view text) { s_detail += text; }
	// An image barrier parts dispatches that could overlap otherwise.
	static void NoteImageBarrier() { s_parted = true; }
	// What put a barrier after the dispatches so far.
	static void NoteBarrier(PerfDiag::ComputeBarrier cause) { s_cause = cause; }

	explicit GpuTimer(CommandScheduler& scheduler): m_scheduler(scheduler) {}
	~GpuTimer();
	KYTY_CLASS_NO_COPY(GpuTimer);

	[[nodiscard]] static bool ProfileEnabled();
	[[nodiscard]] static bool GroupsEnabled();
	// Whether the buffers of the running submission are timed.
	[[nodiscard]] bool        Timing() const noexcept { return m_open; }
	void                      BeginBuffer();
	// waits: the submission waits for the compute queue.
	void                      EndBuffer(bool waits = false);
	// The same around a buffer of the compute queue, which belongs to the tick.
	void                      BeginAsync(vk::CommandBuffer command);
	void                      EndAsync(vk::CommandBuffer command, uint64_t tick);
	// Returns the span for EndSpan, or 0 when it is not timed.
	// For groups: number is the dispatch's workgroups (0: not known) or the draw's pass, and joins
	// tells that no barrier lies before a dispatch.
	[[nodiscard]] uint32_t    BeginSpan(uint64_t shader, bool compute, uint64_t number = 0,
	                                    bool joins = false);
	void                      EndSpan(uint32_t span);
	// The time the card has worked since the start, as far as it is known.
	[[nodiscard]] double      CardBusyMs();
	// Prints what finished since the last call.
	void                      Print(FILE* out, double seconds, uint64_t frames);

private:
	static constexpr uint32_t Blocks      = 512;
	static constexpr uint32_t SpansPerRun = 1024; // Including the submission's own span.

	using Spent = std::array<uint64_t, static_cast<size_t>(PerfDiag::GpuThreadTime::Count)>;
	// Nanoseconds of PerfDiag::Stats::gpu_thread_ns.
	static Spent         SpentNs();
	[[nodiscard]] double BusyMs() const;

	struct Span {
		uint64_t shader  = 0;
		uint32_t between = 0; // Work since the span before; of the submission: after its last span.
		bool     compute = false;
		struct Use {
			uint64_t shader = 0;
			uint32_t count  = 0;
			uint64_t number = 0;
		};
		std::vector<Use>         uses; // Of a group, in order.
		uint32_t                 queue = 0; // The guest's.
		std::string              detail;
		PerfDiag::ComputeBarrier cause = PerfDiag::ComputeBarrier::Count; // Of the barrier before it.
		std::string              marker; // The guest's, with KYTY_GUEST_MARKERS.
	};
	struct Block {
		uint64_t          tick  = 0; // 0 while its queries are unused.
		bool              waits = false;
		// Of its recording by the GPU thread: nanoseconds in all, and of them those not spent recording.
		uint64_t          recorded = 0;
		Spent             spent {};
		std::vector<Span> spans;
	};
	static constexpr uint32_t AsyncBlocks = 64;
	inline static thread_local uint32_t  s_between = 0;
	inline static thread_local GpuTimer* s_groups  = nullptr; // While it times groups in a buffer.
	inline static thread_local PerfDiag::ComputeBarrier s_cause = PerfDiag::ComputeBarrier::Count;

	inline static thread_local bool        s_parted = false;
	inline static thread_local std::string s_detail;

	void NoteGroup();
	void BeginGroup(uint64_t shader, uint64_t number);
	void ListGroups(const Block& block, const std::vector<uint64_t>& times) const;

	void Collect();
	void CollectAsync(const Block& block, uint64_t begin, uint64_t end, uint64_t idle_since);
	void PrintAsync(FILE* out, double frames);

	CommandScheduler&         m_scheduler;
	vk::QueryPool             m_pool       = nullptr;
	uint32_t                  m_spans      = 0; // Per block; 0 before the first use.
	// On the heap, as tests keep whole renderers on their stack.
	std::vector<Block>        m_blocks     = std::vector<Block>(Blocks);
	uint32_t                  m_next       = 0;
	uint32_t                  m_oldest     = 0;
	bool                      m_open       = false;
	uint64_t                  m_last_end   = 0;
	uint64_t                  m_busy       = 0; // Device ticks.
	uint32_t                  m_prints = 0, m_listed = 0; // Statistics so far; buffers listed since.
	double                    m_busy_printed_ms = 0; // Of both queues, already printed.
	// The time the graphics queue had no work, in milliseconds.
	double                    m_gap_compute = 0, m_gap_recorded = 0, m_gap_handover = 0;
	std::array<double, std::tuple_size_v<Spent>> m_gap_spent {};
	uint64_t                  m_gaps        = 0;
	Spent                     m_spent_printed {};
	std::chrono::steady_clock::time_point m_recording_since;
	Spent                                 m_spent_before {};
	// Of the compute queue: the ticks of the buffers whose queries are in use, and in device ticks its
	// busy time, that beside graphics work, the time from the end of what a buffer waits for to its
	// begin, and the time the graphics queue stood still for it.
	vk::QueryPool                     m_async_pool = nullptr;
	std::array<uint64_t, AsyncBlocks> m_async_ticks {};
	uint32_t                          m_async_next = 0, m_async_oldest = 0;
	bool                              m_async_open = false, m_async_untimed = false;
	std::vector<std::pair<uint64_t, uint64_t>> m_async_spans; // That later graphics work may overlap.
	uint64_t m_async_busy = 0, m_async_beside = 0, m_async_change = 0, m_async_waited = 0;
	uint64_t                  m_buffers    = 0;
	uint64_t                  m_skipped    = 0;
	uint64_t                  m_untimed    = 0; // Draws and dispatches past SpansPerRun.
	std::array<std::pair<uint64_t, uint32_t>, 2>                m_stages {}; // Draws, dispatches.
	std::unordered_map<uint32_t, uint64_t>                      m_between;   // Ticks by Work.
	std::unordered_map<uint64_t, std::pair<uint64_t, uint32_t>> m_shaders; // Ticks, spans.
	std::unordered_map<std::string, std::pair<uint64_t, uint32_t>> m_markers; // The same.
};

class CommandScheduler {
public:
	CommandScheduler(RenderContext& context, GraphicContext& graphics);
	~CommandScheduler();
	KYTY_CLASS_NO_COPY(CommandScheduler);

	void           Begin(HW::Context& registers, HW::UserConfig& user_config, HW::Shader& shaders);
	// Changes which registers the current buffer refers to, until the next Begin.
	void           BindRegisters(HW::Context& registers, HW::UserConfig& user_config,
	                             HW::Shader& shaders) {
		CheckActive();
		m_command.Bind(registers, user_config, shaders);
	}
	// The guest queue whose packets follow. Its order is kept across the card's queues, see Current.
	void           BeginList(uint32_t guest_queue);
	[[nodiscard]] uint32_t GuestQueue() const noexcept { return m_guest_queue; }
	void           EndRendering() { m_command.EndRendering(); }
	void           Flush();
	void           Flush(SubmitInfo& submit);
	void           FlushFrame();
	void           QueueBuffer();
	// Puts finished buffers of ChunkBuffers after everything recorded so far; what is recorded next comes
	// after them, and the next submission takes all of it. Barriers between them are the caller's, written
	// through Buffer(). Where this thread's own commands, those through Current(), meet them, a full
	// barrier is put in.
	void           PlaceBuffers(std::span<const ChunkBuffers::Buffer> buffers);
	// Command buffers that the next submission takes beside the open one.
	[[nodiscard]] size_t PendingBuffers() const noexcept { return m_pending_buffers.size(); }
	// Whether a submission now would carry or finish anything: commands, a draw or dispatch that was begun,
	// or an operation deferred to the current tick.
	[[nodiscard]] bool HoldsWork();
	// Before a draw or dispatch: submits the recorded work once enough of it waits on an idle GPU,
	// so that a later readback does not find all of it still ahead. pass_change: the upcoming draw
	// ends the open render pass and begins another, so submitting here adds no extra load/store.
	void           CountWork(bool pass_change = false);
	// Maximum extra submissions per frame made at pass changes (tests may adjust).
	static inline uint32_t s_max_pass_change_submits = 12;
	// How often it was called: the same count again tells that no draw or dispatch was begun in between.
	[[nodiscard]] uint64_t WorkCount() const noexcept { return m_work_count; }
	// The current tick, or for a render pass that CountWork cut the one it began in. Nothing but the cut
	// lies between, so what holds within a tick holds on in the next.
	[[nodiscard]] uint64_t DrawTick() const noexcept {
		const auto tick = CurrentTick();
		return tick == m_cut_tick ? m_cut_from : tick;
	}
	// The same for looking for uploads of memory that shaders read by address: any submission that CountWork
	// makes on its own keeps it, since the guest learns nothing from one.
	[[nodiscard]] uint64_t BdaTick() const noexcept {
		const auto tick = CurrentTick();
		return tick == m_idle_tick ? m_idle_from : tick;
	}
	void                             EndTrialFrame();
	[[nodiscard]] const SubmitTrial& GetTrial() const noexcept { return m_trial; }
	// Between packets: submits the recorded work if it holds enough draws or dispatches.
	void           SubmitRecorded();
	void           Finish();
	CommandBuffer& BeginCommand();
	uint64_t       Submit(SubmitInfo submit = {});
	[[nodiscard]] bool CoalesceSubmitEnabled() const noexcept { return m_coalesce_submit; }
	[[nodiscard]] bool PoolReuseEnabled() const noexcept { return m_pool_reuse; }
	[[nodiscard]] bool HasPendingSubmit() const noexcept { return !m_pending_buffers.empty(); }
	// Deferred callbacks can observe an externally owned drain, but cannot initiate shutdown:
	// the priority runner cannot join itself.
	void                      Shutdown();
	void                      Wait(uint64_t tick);
	// Waits for the tick itself. Earlier ones may still run on the compute queue.
	void                      WaitFinished(uint64_t tick);
	void                      PopPendingOperations();
	// The same before each draw or dispatch, on the GPU thread: it asks the driver only every few calls
	// how far the card is, and leaves what priority operations still have to go before.
	void                      PopBeforeWork();
	void                      DrainPriorityOperations();
	void                      WaitPriorityOperations(uint64_t tick);
	// For tests: holds up the thread of the priority operations before it looks whether one is due.
	static inline std::atomic<uint32_t> s_priority_delay_us {0};
	// Guest-memory completions use the priority queue; normal callbacks maintain GPU resources.
	void                      DeferOperation(Common::UniqueFunction<void>&& operation);
	void                      DeferPriorityOperation(Common::UniqueFunction<void>&& operation);
	[[nodiscard]] bool        HasPendingPriorityOperations();
	[[nodiscard]] static bool InDeferredOperation() noexcept;

	// The first barrier of a new image, which no command can have used yet, ahead of everything
	// recorded since the last submission. On NVIDIA any barrier parts the dispatches around it.
	void BarrierFirst(const vk::ImageMemoryBarrier2& barrier) { m_first_barriers.push_back(barrier); }

	// Copies ahead of everything recorded since the last submission, after everything before it. With
	// ordered, also after the copies this has already taken; without, none of those may touch the bytes.
	void CopyFirst(vk::Buffer source, vk::Buffer destination, std::span<const vk::BufferCopy> regions,
	               bool ordered);
	// The guest may learn from now on that work recorded so far is done, or the command processor itself
	// stores to guest memory. That says nothing about a submission in which nothing is recorded yet.
	void               NoteGuestSignal() noexcept {
		DrainUploads();
		if (m_command.m_touched || RecordsCompute() || !m_pending_buffers.empty()) {
			m_signal_tick = CurrentTick();
		}
	}
	// The buffer cache's copies to staging memory that other threads make, or null.
	void               SetUploadJobs(UploadJobs* jobs) noexcept { m_upload_jobs = jobs; }
	// GPU thread, before the guest may rewrite memory: makes those that are pending.
	void               DrainUploads() noexcept {
		if (m_upload_jobs != nullptr) {
			m_upload_jobs->Drain();
		}
	}
	[[nodiscard]] bool GuestSignalled() const noexcept { return m_signal_tick == CurrentTick(); }
	// A shader that stores by address, so nobody knows where, was recorded.
	void               NoteAddressWrites() noexcept { m_address_write_tick = CurrentTick(); }
	[[nodiscard]] bool WrittenByAddress() const noexcept { return m_address_write_tick == CurrentTick(); }
	[[nodiscard]] bool PreparesCompute() const noexcept { return m_prepares_compute; }
	// Whether copies may go first at all.
	// shortcut: what placed buffers read is not known here, so no later copy of their submission goes
	// ahead of them. Once they tell, let those that miss them.
	[[nodiscard]] bool TakesCopiesFirst() const noexcept { return m_placed.empty(); }

	[[nodiscard]] bool Active() const noexcept { return m_command.m_registers != nullptr; }
	void                           CheckActive() const;
	// The buffer of the graphics queue. If dispatches of the same guest queue run on the compute queue,
	// what is recorded next waits for them: only uploads and the preparation of such a dispatch, in a
	// HoistScope, are recorded ahead of them.
	CommandBuffer&                 Current();
	// The same without that order, for looking at the buffer or handing it on.
	[[nodiscard]] CommandBuffer&   Buffer();

	// ---- The compute queue (KYTY_ASYNC_COMPUTE). A tick has up to two buffers: that of the graphics
	// queue, and one of the compute queue, which waits for the graphics work up to and including its
	// tick. Graphics work after it does not wait, so whoever depends on it has to: the guest by its
	// labels, which come only when it is done (AfterCompute), and the emulator by WaitForCompute.
	// GPU thread, only on the renderer's own scheduler.
	[[nodiscard]] bool   UsesComputeQueue() const noexcept;
	// Whether dispatches of the current guest queue can go there. The order of labels is kept for one guest
	// queue at a time, so those of another stay on the graphics queue until the first one's are all stored.
	[[nodiscard]] bool   TakesCompute();
	// The compute queue's buffer of the current tick. Submitting closes it.
	CommandBuffer&       OpenCompute();
	// The buffer the dispatch being prepared goes to, for commands only that dispatch depends on.
	CommandBuffer&       ForDispatch() { return m_prepares_compute ? OpenCompute() : Current(); }
	// For the state of the dispatches on the compute queue, whether its buffer is open or not.
	[[nodiscard]] const CommandBuffer& ComputeState() const noexcept { return m_async_command; }
	// An upload was recorded: as on the graphics queue, the next dispatch that reads by address looks for
	// more of them (see KYTY_KEEP_BDA_WINDOW).
	void                 NoteUpload() { m_async_command.m_bda_followed = m_command.m_bda_followed = true; }
	// Whether that buffer holds dispatches that are not submitted yet.
	[[nodiscard]] bool   RecordsCompute() const noexcept {
		return m_async_open && m_async_command.m_touched;
	}
	// What is recorded next on the graphics queue waits for the compute queue.
	void                 WaitForCompute(PerfDiag::AsyncWait cause);
	// Whether dispatches of the current guest queue, or signals after them, are not done yet.
	[[nodiscard]] bool   ComputeBehind();
	// Runs a signal to the guest on the GPU thread once those dispatches are done, in the order of the
	// calls: store, which writes the label at address, and then interrupt, if any. That one also waits for
	// what is recorded for the graphics queue so far. ReleaseStores can run store earlier. value: what store
	// writes there, if that is known already.
	void                 AfterCompute(Common::UniqueFunction<void>&& store, uint64_t address,
	                                  uint64_t size, Common::UniqueFunction<void>&& interrupt,
	                                  std::optional<uint64_t> value = std::nullopt);
	// GPU thread: what the bytes will hold, if the current guest queue holds exactly one store that touches
	// them, and that one covers them with a known value.
	[[nodiscard]] std::optional<uint64_t> HeldValue(uint64_t address, uint64_t size) const;
	// What is dispatched next on the compute queue waits for everything there before it, caches included.
	void                 BarrierCompute();
	// GPU thread: held stores that write a label, and the guest queue they are from.
	[[nodiscard]] size_t   HeldLabels() const;
	[[nodiscard]] uint32_t ComputeGuestQueue() const noexcept { return m_async_queue; }
	// GPU thread, between lists: whether a store to these bytes is held back.
	[[nodiscard]] bool   HoldsStore(uint64_t address, uint64_t size) const;
	// Runs all of them now. What the guest does once it sees them gets to the card in later submissions of
	// the graphics queue, so that queue waits for the dispatches first. Interrupts stay held.
	void                 ReleaseStores();
	// The same for going on with a list. It is no signal: nobody waits for it but that list.
	void                 ResumeAfterCompute(Common::UniqueFunction<void>&& operation);
	[[nodiscard]] bool   HoldsSignals() const noexcept {
		return m_after_count.load(std::memory_order_acquire) != 0;
	}
	// Hands over what is left of those, for which the guest GPU still has to exist.
	void                 StopAfterCompute();

	class HoistScope {
	public:
		explicit HoistScope(CommandScheduler& scheduler, bool prepares_compute = false)
		    : m_scheduler(scheduler), m_hoists(scheduler.m_hoists),
		      m_prepares(scheduler.m_prepares_compute) {
			scheduler.m_hoists = true;
			scheduler.m_prepares_compute |= prepares_compute;
		}
		~HoistScope() {
			m_scheduler.m_hoists           = m_hoists;
			m_scheduler.m_prepares_compute = m_prepares;
		}
		KYTY_CLASS_NO_COPY(HoistScope);

	private:
		CommandScheduler& m_scheduler;
		bool              m_hoists;
		bool              m_prepares;
	};

	[[nodiscard]] uint64_t         CurrentTick() const noexcept { return m_master.CurrentTick(); }
	// Whether everything up to the tick is done, and whether the tick itself is: see MasterSemaphore.
	[[nodiscard]] bool             IsFree(uint64_t tick);
	[[nodiscard]] bool             IsFinished(uint64_t tick);
	[[nodiscard]] bool             IsGraphicsDone(uint64_t tick); // Leaves out the compute queue.
	[[nodiscard]] GpuTimer&        GetGpuTimer() noexcept { return m_gpu_timer; }
	[[nodiscard]] MasterSemaphore& GetMasterSemaphore() noexcept { return m_master; }
	[[nodiscard]] DynamicState&    GetDynamicState() noexcept { return m_dynamic_state; }
	[[nodiscard]] RenderContext&   Context() const noexcept { return m_context; }
	[[nodiscard]] GraphicContext&  Graphics() const noexcept { return m_graphics; }

private:
	class CommandPool {
	public:
		CommandPool(GraphicContext& graphics, MasterSemaphore& master, uint32_t queue_family,
		            bool use_slots, bool recorded);
		~CommandPool();
		KYTY_CLASS_NO_COPY(CommandPool);

		vk::CommandBuffer Commit();
		void              AdvanceFrameSlot(uint64_t submitted_tick);
		void              MaybeAdvanceSlot(uint64_t submitted_tick);

	private:
		static constexpr size_t GrowStep           = 4;
		static constexpr size_t InitialSlotBuffers = 64;
		static constexpr size_t InitialSlots       = 4;
		static constexpr size_t MaxSlots           = 8;
		static constexpr size_t MaxBuffersPerSlot  = 1024;

		struct PoolSlot {
			vk::CommandPool                pool = nullptr;
			std::vector<vk::CommandBuffer> buffers;
			size_t                         next      = 0;
			uint64_t                       last_tick = 0;
		};

		size_t   Grow();
		PoolSlot CreateSlot(vk::CommandPoolCreateFlags flags);
		void     GrowSlot(PoolSlot& slot);

		GraphicContext&                m_graphics;
		MasterSemaphore&               m_master;
		const uint32_t                 m_queue_family;
		bool                           m_use_slots = false;
		bool                           m_recorded  = false;
		vk::CommandPool                m_pool      = nullptr;
		std::vector<vk::CommandBuffer> m_buffers;
		std::vector<uint64_t>          m_ticks;
		size_t                         m_hint = 0;
		std::vector<PoolSlot>          m_slots;
		size_t                         m_active_slot = 0;
	};

	enum class OperationState { Open, Draining, Closed };

	struct PendingOperation {
		Common::UniqueFunction<void> callback;
		uint64_t                     tick = 0;
	};

	struct AfterOperation: PendingOperation {
		uint64_t compute_tick = 0;
	};

	struct HeldStore {
		Common::UniqueFunction<void>          run;
		uint64_t                              address = 0;
		uint64_t                              size    = 0;
		std::chrono::steady_clock::time_point since;
		std::optional<uint64_t>               value;
	};

	struct SubmitScratch {
		std::vector<vk::CommandBufferSubmitInfo> cmd_infos;
		std::vector<vk::SemaphoreSubmitInfo>     wait_infos;
		std::vector<vk::SemaphoreSubmitInfo>     signal_infos;
	};

	void     BeginNext();
	// KYTY_BURN_ON=card: at the end of a submission's commands.
	void     BurnCard();
	// A new buffer of the graphics queue; with times it starts the submission's timing.
	void     OpenBuffer(bool times);
	// Whether the graphics queue has recorded work that is not submitted.
	[[nodiscard]] bool RecordedGraphics() const noexcept { return m_command.m_touched || !m_placed.empty(); }
	void     WaitTick(uint64_t tick, bool finished);
	void     QueueAfterCompute(Common::UniqueFunction<void>&& operation, bool all_work);
	void     RunHeldStores(uint64_t until);
	void     AfterComputeThread(std::stop_token stop);
	// The command buffer for BarrierFirst and CopyFirst, or null without any.
	[[nodiscard]] vk::CommandBuffer RecordFirst();
	static void QueueSubmit2(const void* data, const vk::CommandBuffer* buffers, uint32_t count);
	void     PriorityOperationsThread(std::stop_token stop);
	void     QueueOperation(Common::UniqueFunction<void>&& operation, bool priority);
	void     RunOperation(Common::UniqueFunction<void>&& operation);
	// With m_retire_mutex: takes the normal operations up to the tick, and runs those taken.
	void     TakeOperations(uint64_t tick);
	void     RunTakenOperations();

	MasterSemaphore                      m_master;
	RenderContext&                       m_context;
	GraphicContext&                      m_graphics;
	bool                                 m_coalesce_submit = false;
	bool                                 m_pool_reuse      = false;
	bool                                 m_early_submit    = false;
	bool                                 m_recorded        = false; // By the CommandRecorder.
	std::vector<vk::ImageMemoryBarrier2> m_first_barriers;
	struct FirstCopy {
		vk::Buffer source, destination;
		uint32_t   first = 0, count = 0; // Of m_first_regions.
		bool       ordered = false;
	};
	std::vector<FirstCopy>               m_first_copies;
	std::vector<vk::BufferCopy>          m_first_regions;
	UploadJobs*                          m_upload_jobs     = nullptr;
	uint64_t                             m_signal_tick     = 0; // Of the last guest signal.
	uint64_t                             m_address_write_tick = 0; // Of the last NoteAddressWrites.
	uint64_t                             m_bind_waited     = 0; // Highest GraphicContext::texture_binds.
	uint64_t                             m_work_tick       = 0; // Tick m_work counts for.
	uint32_t                             m_work            = 0; // Draws and dispatches.
	uint32_t                             m_work_check      = 0; // Of them before the next check.
	uint64_t                             m_work_count          = 0; // Of them since the start.
	uint32_t                             m_pass_change_submits = 0; // Extra pass-change submits in this frame.
	uint64_t                             m_cut_from = 0, m_cut_tick = 0; // See DrawTick.
	uint64_t                             m_idle_from = 0, m_idle_tick = 0; // See BdaTick.
	SubmitTrial                          m_trial;
	bool                                 m_trial_cuts      = false;
	CommandPool                          m_command_pool;
	CommandBuffer                        m_command;
	GpuTimer                             m_gpu_timer;
	std::unique_ptr<CardBurn>            m_card_burn;
	DynamicState                         m_dynamic_state;
	std::vector<vk::CommandBuffer>       m_pending_buffers;
	std::vector<ChunkBuffers::Buffer>    m_placed; // Those of m_pending_buffers that workers recorded.
	bool                                 m_foreign = false; // Placed, and Current() has not been called since.
	bool                                 m_own     = false; // Current() was called since the last placing.
	SubmitScratch                        m_submit_scratch;
	std::queue<PendingOperation>         m_pending_operations;
	std::atomic<uint64_t>                m_first_pending {0}; // The tick of the first of them, or 0.
	uint32_t                             m_pop_calls = 0;     // PopBeforeWork's with an unfinished one.
	std::queue<PendingOperation>         m_priority_operations;
	std::vector<PendingOperation>        m_retire_scratch;
	std::mutex                           m_retire_mutex;
	std::mutex                           m_operation_mutex;
	std::condition_variable              m_operation_available;
	std::jthread                         m_priority_thread;
	uint64_t                             m_priority_active_tick = 0; // 0 while none runs
	OperationState                       m_operation_state      = OperationState::Open;

	// The compute queue. Only the operations are shared with their thread.
	CommandBuffer                        m_async_command;
	std::unique_ptr<CommandPool>         m_async_pool;
	bool                                 m_async_open       = false;
	bool                                 m_hoists           = false; // See HoistScope.
	bool                                 m_prepares_compute = false;
	bool                                 m_follows          = false; // Current has to look for an order.
	uint32_t                             m_guest_queue      = 0;
	uint32_t                             m_async_queue      = 0; // Guest queue of the dispatches.
	uint64_t                             m_async_tick       = 0; // Not yet waited for on graphics, or 0.
	uint64_t                             m_async_last       = 0;
	uint64_t                             m_async_waited     = 0; // Highest the graphics queue waited for.
	uint64_t                             m_graphics_wait    = 0; // For the next graphics submission.
	std::deque<HeldStore>                m_held_stores; // GPU thread only, like the count of those run.
	uint64_t                             m_stores_run       = 0;
	std::mutex                           m_after_mutex;
	std::condition_variable_any          m_after_available;
	std::queue<AfterOperation>           m_after_compute;
	std::atomic<uint32_t>                m_after_count {0}; // Not yet run.
	std::jthread                         m_after_thread;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDSCHEDULER_H_
