#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINECACHE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINECACHE_H_

#include "common/abi.h"
#include "common/assert.h"
#include "common/common.h"
#include "common/file.h"
#include "common/guestPause.h"
#include "common/longFrames.h"
#include "common/uniqueFunction.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/depthRenderTarget.h"
#include "graphics/host_gpu/dispatchFast.h"
#include "graphics/host_gpu/renderer/pipeline/tableReadAhead.h"
#include "graphics/host_gpu/renderer/renderTarget.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/backend/spirv/SpirvEmitter.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/rectListShader.h"
#include "graphics/shader/shader.h"
#include "graphics/shader/shaderCompiler.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <set>
#include <shared_mutex>
#include <span>
#include <stop_token>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Libs::Graphics {

struct GraphicContext;
class CommandBuffer;
class ShaderCompilePool;

namespace DispatchRepeats {
enum class NotNoted : uint8_t;
} // namespace DispatchRepeats

namespace ShaderRecompiler {
struct CompileOptions;
struct ShaderSource;
struct TranslateResult;
} // namespace ShaderRecompiler

namespace ShaderRecompiler::IR {
class ImageHeapSource;
} // namespace ShaderRecompiler::IR

namespace ShaderRecompiler::Spirv {
struct Profile;
} // namespace ShaderRecompiler::Spirv

#pragma pack(push, 1)

struct PipelineStaticParameters {
	bool                       negative_one_to_one      = false;
	bool                       depth_clip_enable        = true;
	vk::PrimitiveTopology      topology                 = vk::PrimitiveTopology::ePointList;
	// 0 without tessellation, 3 for a rectangle list, else the input control points.
	uint32_t                   patch_control_points     = 0;
	bool                       primitive_restart_enable = false;
	uint32_t                   samples                  = 1;
	bool                       sample_shading_enable    = false;
	bool                       alpha_to_coverage_enable = false;
	uint32_t                   color_mask[RENDER_COLOR_ATTACHMENTS_MAX]           = {};
	bool                       provoking_vtx_last                                 = false;
	vk::PolygonMode            polygon_mode                                       = vk::PolygonMode::eFill;
	uint8_t                    color_srcblend[RENDER_COLOR_ATTACHMENTS_MAX]       = {};
	uint8_t                    color_comb_fcn[RENDER_COLOR_ATTACHMENTS_MAX]       = {};
	uint8_t                    color_destblend[RENDER_COLOR_ATTACHMENTS_MAX]      = {};
	uint8_t                    alpha_srcblend[RENDER_COLOR_ATTACHMENTS_MAX]       = {};
	uint8_t                    alpha_comb_fcn[RENDER_COLOR_ATTACHMENTS_MAX]       = {};
	uint8_t                    alpha_destblend[RENDER_COLOR_ATTACHMENTS_MAX]      = {};
	bool                       separate_alpha_blend[RENDER_COLOR_ATTACHMENTS_MAX] = {};
	bool                       blend_enable[RENDER_COLOR_ATTACHMENTS_MAX]         = {};
};

struct PipelineRenderingState {
	std::array<vk::Format, RENDER_COLOR_ATTACHMENTS_MAX> color_formats {};
	vk::Format                                           depth_format   = vk::Format::eUndefined;
	vk::Format                                           stencil_format = vk::Format::eUndefined;
	uint32_t                                             color_count    = 0;
};

struct PipelineVertexInputState {
	struct Binding {
		uint32_t stride   = 0;
		uint8_t  instance = 0;
	};
	struct Attribute {
		uint32_t offset  = 0;
		uint8_t  binding = 0;
		uint8_t  format  = 0; // Guest buffer format.
	};

	std::array<Binding, ShaderVertexInputInfo::RES_MAX>   bindings {};
	std::array<Attribute, ShaderVertexInputInfo::RES_MAX> attributes {};
	uint8_t                                               binding_count   = 0;
	uint8_t                                               attribute_count = 0;
};

// Everything a graphics pipeline is made of besides the stage modules its ids name. Aligned so
// that rendering.color_formats can be passed to Vulkan.
struct alignas(4) GraphicsPipelineKey {
	// VS, LS or mesh; HS; TES; PS. 0 marks an absent stage.
	std::array<uint64_t, 4>  stage_ids {};
	PipelineRenderingState   rendering;
	PipelineVertexInputState vertex_input;
	PipelineStaticParameters static_params;

	bool operator==(const GraphicsPipelineKey& other) const;

	// Ghost of Yotei draws the same materials with and without target 5 of its G-buffer. Names the
	// target in either case, so that one pipeline does both; a target that is not bound takes no
	// writes. Needs GraphicContext::unused_attachments_enabled.
	void NameMotionTarget();
};

#pragma pack(pop)

// Keys are compared and hashed as bytes.
static_assert(std::has_unique_object_representations_v<GraphicsPipelineKey>);

// A compiled stage with what pipeline creation needs from it besides the key.
struct ShaderModule {
	uint64_t                                     id     = 0;
	// Null once a compute module's only pipeline exists.
	mutable vk::ShaderModule                     module = nullptr;
	ShaderRecompiler::IR::CompiledShaderInfo     info;
	ShaderRecompiler::IR::ResourceSpecialization specialization;
	uint64_t                                     specialization_hash = 0; // HashSpecialization
	std::vector<uint32_t>                        function_code;
	uint64_t                                     spirv_words = 0;
	// Rectangle-list PS: the parameters it reads.
	std::vector<RectListParameter>               rect_parameters;
	// Indirect mesh draw: a task shader reads the records and launches the groups.
	bool                                         mesh_task = false;
	// Checked for the shader list this session, so later lookups skip it.
	mutable bool                                 listed = false;
};

// What this build makes of guest shaders. Every start compares it with what the store was made by.
struct ShaderBuild {
	// Stored modules of another contract cannot be used at all, so every shader is built anew before
	// the game starts, which takes many minutes. Another layout of the records changes it by itself.
	// Change it by hand when the emulator would use a stored module wrong though all records read the
	// same: another meaning of the resource plan, the descriptor bindings, the push data or the
	// specialization, or a variant that ServesSpecialization gives only to modules made anew.
	uint64_t contract = 0;
	// Names the sources that make modules. Those of another code are used as they are, and the
	// background work replaces what differs. Nobody has to change this by hand.
	uint64_t code = 0;
	// One line for each change without which a stored module gives a wrong picture: which modules it
	// mends. Those are built anew before the game starts. Only append; the store has the number of
	// lines there were.
	std::vector<bool (*)(const ShaderModule& module)> fixes;
	// For tests: shaders whose hash this divides get other SPIR-V that does the same. 0 for none.
	uint64_t pretend_changed = 0;
	// For tests: opcodes that have other numbers, a driver that refuses renewed pipelines, and a driver
	// cache that lacks what it should have.
	bool     pretend_opcodes = false;
	bool     pretend_refused = false;
	bool     pretend_missing = false;
};
extern ShaderBuild g_shader_build;

struct ShaderManifestExportStats {
	uint32_t modules_total      = 0;
	uint32_t modules_matched    = 0;
	uint32_t modules_unmatched  = 0;
	uint32_t pipelines_exported = 0;
	uint32_t layouts_exported   = 0;
	bool     ok                 = false;
};

// Stored plans have the numbers of opcodes, so they can be read as long as the first ones, as many as
// there were, are the same. New ones at the end do no harm.
struct StoredOpcodes {
	uint32_t count = 0;
	uint64_t hash  = 0;
};
[[nodiscard]] bool MeanTheSame(const StoredOpcodes& stored);
// Of the stores that were written as version 20.
constexpr StoredOpcodes Version20Opcodes {355, 0x86f75fffb110177eull};

// A draw's depth target and its first color_count color targets.
struct DrawTargets {
	RenderDepthInfo depth;
	RenderColorInfo colors[RENDER_COLOR_ATTACHMENTS_MAX];
	uint32_t        color_count = 0;
};

// The guest memory of a draw's vertex buffers, where overlapping and touching ones are one range.
struct VertexRanges {
	struct Range {
		uint64_t begin;
		uint64_t end;
	};

	// Filled only up to the draw's buffers and to count.
	std::array<uint64_t, ShaderVertexInputInfo::RES_MAX> sizes;
	std::array<Range, ShaderVertexInputInfo::RES_MAX>    ranges;
	uint32_t                                             count = 0;
};

enum class TessDropReason : uint8_t {
	None,
	Disabled,
	GeometryShader,
	MissingShader,
	Layout,
	UnsupportedMode,
	Compile,
	NoTarget,
	Other,
	Count,
};
[[nodiscard]] const char* TessDropReasonName(TessDropReason reason);

// A draw's topology and shader stages (from PipelineCache::GetGraphicsPrograms).
struct DrawRenderState {
	// Color targets the pixel program writes.
	uint32_t                             mrt_mask = 0;
	vk::PrimitiveTopology                topology = vk::PrimitiveTopology::ePointList;
	bool                                 primitive_restart_enable = false;
	bool                                 ps_active                = false;
	TessDropReason                       tess_drop                = TessDropReason::None;
	std::array<ShaderVertexInputInfo, 3> vertex_info;
	ShaderPixelInputInfo                 ps_input_info;
	// Input: the user-data slots a GPU-read indirect draw patches.
	ShaderIndirectOffsets                indirect_offsets;
	bool                                 indirect_draw = false;
	// What DescribeVertexBuffers gives, if another thread has called it already.
	const VertexRanges*                  vertex_ranges = nullptr;

	[[nodiscard]] std::span<const ShaderVertexInputInfo> VertexStages() const {
		return {vertex_info.data(), vertex_info[1].stage ? 3u : 1u};
	}
};

// Writes the shader store on its own thread, running jobs in the order they were posted.
class ShaderStoreWriter {
public:
	ShaderStoreWriter();
	// Keeps the first `kept` bytes of the store at `path`, or starts it over with `header`.
	void Open(const std::filesystem::path& path, std::span<const uint8_t> header, uint64_t kept);
	// Whether the store is open.
	explicit operator bool() const { return !m_file.IsInvalid(); }
	// Compresses `record` and appends it on the store thread, in call order.
	// With a module id, ReadSpirv finds the module in the record from then on.
	void Append(std::vector<uint8_t>&& record, uint64_t module = 0);
	// The same for a record that is compressed already.
	void AppendPacked(std::vector<uint8_t>&& packed);
	void Post(Common::UniqueFunction<void>&& job);
	// Waits for what was posted before.
	void Flush();
	// Runs the queued jobs and stops the thread; jobs posted later never run. Safe to call again.
	void Finish() { m_thread = {}; }

	// Any thread may call these. They need no open store, but one to read.
	[[nodiscard]] bool OpenToRead(const std::filesystem::path& path);
	void               NotePlace(uint64_t module, uint64_t offset, size_t size);
	[[nodiscard]] bool Holds(uint64_t module) const;
	// The SPIR-V of a module of so many words. Empty if the store lacks it, or it cannot be read.
	[[nodiscard]] std::vector<uint32_t> ReadSpirv(uint64_t module, uint64_t words) const;

private:
	friend struct PipelineCacheTestAccess;

	Common::File                             m_file;
	std::mutex                               m_mutex;
	std::condition_variable_any              m_ready;
	std::queue<Common::UniqueFunction<void>> m_jobs;
	struct Place {
		uint64_t offset = 0;
		size_t   size   = 0; // With its frame.
	};
	mutable std::mutex                       m_read_mutex; // For the next two.
	mutable Common::File                     m_read_file;
	std::unordered_map<uint64_t, Place>      m_places; // Of the records of modules.
	// Declared last, so it drains the queue and joins before the rest is destroyed.
	std::jthread m_thread;
};

// The registers a draw uses.
struct DrawRegisters {
	HW::Context&    context;
	HW::UserConfig& user_config;
	HW::Shader&     shaders;
};

// The owning renderer serializes access, including saves while the GPU is running. Only
// FindGraphicsPrograms runs beside it.
class PipelineCache {
	struct Program;
	struct ProgramKey;
	// An entry of m_program_cache; it stays where it is.
	using ProgramEntry = std::pair<const ProgramKey, Program>;

public:
	// Without a shader store or shader list path nothing is kept across runs.
	PipelineCache(GraphicContext& graphics, ShaderRecompiler::IR::ImageHeapSource* image_heap,
	              const std::filesystem::path& shader_store = {}, bool run_warmup = true,
	              const std::filesystem::path& shader_list = {});
	~PipelineCache();
	KYTY_CLASS_NO_COPY(PipelineCache);
	// Loads cached shaders from the configured shader store, rebuilds those only the shader list
	// has and compiles the pipelines of both.
	void RunWarmUp(std::stop_token stop = {});
	// Finishes the pipelines being built and the queued writes and stops the store thread, then
	// writes the driver cache if it changed.
	void Save();

	// After the warm-up a worker builds the pipeline itself, while the rest is there at once. So
	// commands can be recorded with it, and only what executes them waits, see Bind.
	struct Pipeline {
		vk::PipelineLayout      pipeline_layout       = nullptr;
		vk::Pipeline            pipeline              = nullptr; // Ready or Wait while it can be built.
		vk::DescriptorSetLayout descriptor_set_layout = nullptr;
		// The push constant range's stages, which every update names.
		vk::ShaderStageFlags    push_stages;
		// The bindings of the descriptor set, by stage and then by binding kind.
		std::vector<CommandRecorder::SetWrite> set_writes;
		bool                    uses_push_descriptors = false;
		bool                    uses_image_heap       = false;
		// Of a live build, for PipelineCache::Await and to decide whether its draws may be left out.
		bool                    awaited               = false;
		bool                    left_out              = false;
		bool                    loading               = false; // Taken from the driver cache: no draw is left out.
		bool                    used                  = false; // PipelineCache::NoteUse
		uint64_t                left_out_since        = 0; // The frame of the first such draw.
		uint64_t                compile               = 0; // GuestPause::BeginCompile
		uint64_t                words                 = 0; // Of all stages; 0 if unknown.
		// Of a compile during play, set before the pipeline is published: who is told that the game was
		// paused while the pipeline was waited for, and the hashes of the shaders.
		PipelineCache*          compiled_by           = nullptr;
		std::array<uint64_t, 4> shaders {};

		// Null while it is built.
		[[nodiscard]] vk::Pipeline Ready() const noexcept {
			return vk::Pipeline {Handle().load(std::memory_order_acquire)};
		}
		vk::Pipeline Wait() const noexcept {
			const Common::LongFrames::Scope waiting(loading ? Common::LongFrames::Part::Load
			                                                : Common::LongFrames::Part::Compile);
			const auto start  = std::chrono::steady_clock::now();
			const auto paused = Common::GuestPause::PausedInAllNs();
			Handle().wait(nullptr, std::memory_order_acquire);
			if (compiled_by != nullptr && Common::GuestPause::PausedInAllNs() > paused) {
				compiled_by->NoteStall(
				    *this, static_cast<uint64_t>((std::chrono::steady_clock::now() - start).count()));
			}
			// With words it was compiled, as the driver cache lacked it.
			if (loading && words == 0) {
				CommandRecorder::NoteLoadWait(
				    static_cast<uint64_t>((std::chrono::steady_clock::now() - start).count()));
			}
			return Ready();
		}
		void Publish(vk::Pipeline built) noexcept {
			Handle().store(static_cast<VkPipeline>(built), std::memory_order_release);
			Handle().notify_all();
		}
		// The pipeline must stay in the cache until the command is executed.
		void Bind(vk::CommandBuffer buffer, vk::PipelineBindPoint point) const {
			if (const auto ready = Ready(); ready != nullptr) [[likely]] {
				buffer.bindPipeline(point, ready);
			} else {
				CommandRecorder::BindWhenReady(
				    buffer, point,
				    [](const void* pipeline) {
					    return static_cast<VkPipeline>(static_cast<const Pipeline*>(pipeline)->Wait());
				    },
				    this);
			}
		}

	private:
		[[nodiscard]] std::atomic_ref<VkPipeline> Handle() const noexcept {
			static_assert(sizeof(vk::Pipeline) == sizeof(VkPipeline));
			return std::atomic_ref<VkPipeline> {
			    reinterpret_cast<VkPipeline&>(const_cast<vk::Pipeline&>(pipeline))};
		}
	};

	// What the stages of a draw read, for a state that FindGraphicsPrograms filled.
	struct DrawTables {
		struct Stage {
			ShaderRecompiler::IR::ResourceSnapshot       resources;
			ShaderRecompiler::IR::ResourceSpecialization specialization;
			TableReadAhead::Origin                       read;
			const ShaderModule*                          module = nullptr; // Null without the rest.
			const ShaderRecompiler::IR::ResourcePlan*    plan   = nullptr;
			DescriptorReader                             reader = DescriptorReader::Helper;
		};
		Stage    vertex, pixel;
		uint64_t shader_map = 0; // ShaderMapVersion() before the shaders were looked up.
		uint32_t mappings   = 0; // LibKernel::Memory::MappingEpoch() then.
		// GPU thread, for a stage that still holds: whether memory was mapped or unmapped since. What was worked
		// out from the memory map beside the tables, as the sizes of buffers, is then to be done again.
		[[nodiscard]] bool MapChanged() const;
	};

	// Reads the shaders and registers bound in `command` into the state's shader stages.
	// Uses the pixel stage of the tables, if there are any and it still holds.
	void GetGraphicsPrograms(const CommandBuffer& command, DrawRenderState& state,
	                         DrawTables* tables = nullptr);

	// What a thread keeps between its calls of FindGraphicsPrograms.
	class Finder;
	[[nodiscard]] std::unique_ptr<Finder> NewFinder() const;
	// As GetGraphicsPrograms for the draw at the place, but on any thread and without changing
	// anything shared. False if only GetGraphicsPrograms can do it, for which the tables may hold the
	// pixel stage all the same. The caller holds Readers shared.
	// The state must be new or filled by this function before.
	[[nodiscard]] bool FindGraphicsPrograms(const DrawRegisters&         registers,
	                                        const TableReadAhead::Place& place, Finder& finder,
	                                        DrawTables& tables, DrawRenderState& state);
	// GPU thread, before the draw is recorded: does what FindGraphicsPrograms had to leave out. False
	// if TableReadAhead::Holds sees that the guest wrote to the tables since, or an image heap has other
	// kinds than expected. Call it after ImageHeap::BeginDraw. The words that describe
	// vertex attributes and buffers are not looked at again: nothing between the draws of a run tells
	// the guest that it may rewrite what they read.
	[[nodiscard]] bool FinishGraphicsPrograms(const CommandBuffer& command, DrawTables& tables,
	                                          DrawRenderState& state);
	// The same for one stage.
	[[nodiscard]] bool FinishStage(const DrawTables& tables, DrawTables::Stage& stage) const;
	// Statistics: why FinishStage has just refused the stage.
	void CountOutdated(const DrawTables& tables, const DrawTables::Stage& stage, bool dispatch) const;
	[[nodiscard]] std::shared_mutex& Readers() const { return m_readers; }
	// GPU thread, while the finder is not in use.
	void AddCounts(Finder& finder);
	// GPU thread, for reports: what the tables of a stage hold now. False if that takes a wait for the
	// GPU or an image heap.
	[[nodiscard]] static bool ReadAgain(const ShaderStageRuntime&               stage,
	                                    ShaderRecompiler::IR::ResourceSnapshot& resources);
	// Null skips the dispatch.
	// With missing, a program known to need GPU-written words may return null and list them there,
	// having changed nothing. The caller tries again once the host can read them.
	const ShaderModule* GetComputeProgram(const HW::ComputeShaderInfo& regs,
	                                      ShaderComputeInputInfo&      input_info,
	                                      std::vector<std::pair<uint64_t, uint64_t>>* missing = nullptr);

	// The same for a direct dispatch as FindGraphicsPrograms and FinishGraphicsPrograms are for a draw,
	// with the vertex stage of the tables. The group counts are in input_info already.
	[[nodiscard]] bool FindComputeProgram(const HW::ComputeShaderInfo& regs,
	                                      const TableReadAhead::Place& place, Finder& finder,
	                                      DrawTables& tables, ShaderComputeInputInfo& input_info);
	[[nodiscard]] bool FinishComputeProgram(const HW::ComputeShaderInfo& regs, DrawTables& tables,
	                                        const ShaderComputeInputInfo& input_info);
	// Whether the dispatch's program was used lately and never waited for GPU-written words, or as
	// g_note_readbacks allows. window and work: the draw window and CommandScheduler::WorkCount.
	[[nodiscard]] bool CanNoteDispatch(const HW::ComputeShaderInfo& regs, uint8_t thread_dimensions,
	                                   uint64_t window = 0, uint64_t work = 0) const;
	// GPU thread, for programs that wait for GPU-written words: after a direct dispatch that was not noted,
	// after one was noted, and after a noted one had to wait for unfinished work.
	void DispatchDone(const HW::ComputeShaderInfo& regs, uint64_t window, uint64_t work);
	void DispatchNoted(const HW::ComputeShaderInfo& regs);
	void DispatchWaited(const HW::ComputeShaderInfo& regs);
	// Statistics: why such a dispatch was not noted.
	[[nodiscard]] DispatchRepeats::NotNoted WhyNotNoted(const HW::ComputeShaderInfo& regs,
	                                                    uint8_t thread_dimensions) const;

	// Null unless KYTY_READ_AHEAD is set.
	[[nodiscard]] TableReadAhead* GetReadAhead() const { return m_read_ahead.get(); }

	Pipeline& GetGraphicsPipeline(const CommandBuffer& command, const DrawRenderState& state,
	                              const DrawTargets& targets);
	Pipeline& GetComputePipeline(const ShaderComputeInputInfo& input_info);
	// GPU thread, for a graphics pipeline that is not ready and whose draw is recorded all the same: its
	// build goes before those of draws that are left out, and it can pause the game.
	void Await(Pipeline& pipeline);
	// A compute module has one pipeline, so it is not needed after that pipeline exists.
	void ReleaseComputeModule(const ShaderModule& module);

	struct TessCompileCounts {
		uint32_t local      = 0;
		uint32_t control    = 0;
		uint32_t evaluation = 0;
		uint32_t pipelines  = 0;
	};
	[[nodiscard]] TessCompileCounts GetTessCompileCounts() const {
		return {
		    m_compiled[static_cast<size_t>(ShaderType::Local)],
		    m_compiled[static_cast<size_t>(ShaderType::TessellationControl)],
		    m_compiled[static_cast<size_t>(ShaderType::TessellationEvaluation)],
		    m_tess_pipelines_created,
		};
	}

private:
	friend struct PipelineCacheTestAccess;

	struct Program {
		std::unique_ptr<ShaderRecompiler::ShaderSource> call_source;
		ShaderRecompiler::IR::ResourcePlan           resource_plan;
		ShaderRecompiler::IR::ResourceSnapshot       resources;
		ShaderRecompiler::IR::ResourceSpecialization specialization;
		std::deque<ShaderModule>                     modules; // They stay where they are.
		bool                                         skip_dispatch = false;
		// Variants whose compile failed a check, see GetProgram. Of tessellation draws only.
		std::vector<uint64_t>                        failed;
		bool                                         needs_readbacks = false; // Seen to wait for them.
		// Of such a program: the draw window of its last dispatch that was not noted, and in how many more
		// windows none is noted, after one that had to wait.
		uint64_t                                     readable_window = UINT64_MAX;
		uint32_t                                     sits_out        = 0;
		// A search for a module that serves another variant, everything it depended on, and the module
		// it found. No module had the variant itself.
		struct Served {
			uint64_t                                     wanted = 0; // HashSpecialization
			std::vector<uint32_t>                        inputs; // ServingInputs
			ShaderRecompiler::IR::PushData::Window       push_data;
			size_t                                       modules = 0; // As many as there were.
			size_t                                       module  = 0;
		};
		// Some shaders take turns between dozens of variants, and a search is dear.
		static constexpr size_t                      MaxServed = 128;
		std::vector<Served>                          served;
		size_t                                       next_served = 0;
		std::vector<uint32_t>                        serving_inputs; // Scratch.
		size_t                                       last_module = 0; // Found last by its own variant.
		uint64_t                                     plan_hash = 0; // Of the saved plan if it was stored.
		bool                                         outdated = false; // Another build made a module.
		// The program of the same shader whose plan comes from another build. It has the variants that
		// are missing here.
		ProgramEntry*                                newer = nullptr;
		// Any thread: the module for a specialization and its hash if that is known, with the snapshot
		// made to fit it. inputs is scratch.
		template <bool HasCalls>
		const ShaderModule*
		FindKnownModule(ShaderRecompiler::IR::PushData::Window                push_data,
		                const ShaderRecompiler::IR::ResourceSpecialization&   wanted, uint64_t hash,
		                ShaderRecompiler::IR::ResourceSnapshot& snapshot, size_t& last,
		                std::vector<uint32_t>& inputs) const;

		[[nodiscard]] std::span<const uint32_t> FunctionCode() const;
		bool RefreshCallSource(const ShaderRecompiler::IR::SrtRuntime& runtime);
		template <bool HasCalls>
		// With a hash, resources and specialization are current already, and it is that of the latter.
		const ShaderModule* FindModule(const ShaderRecompiler::IR::SrtRuntime& runtime,
		                               ShaderRecompiler::IR::PushData::Window  push_data,
		                               std::shared_mutex&                      readers,
		                               std::optional<uint64_t>                 known_hash = {});
		// Whether a module may serve other variants than its own.
		[[nodiscard]] bool SharesModules() const;
		// Makes a new variant's module serve later variants too.
		void GeneralizeSpecialization(bool stand_ins);
	};

	struct ProgramKey {
		ShaderType            stage           = ShaderType::Unknown;
		uint64_t              hash            = 0;
		uint32_t              user_data_count = 0;
		std::vector<uint32_t> static_state;
		// Modules of one program share its plan. 0 for the first program of a shader, else the hash of
		// the plan.
		uint64_t              plan = 0;

		bool operator==(const ProgramKey&) const = default;
	};

	// The pixel stage of the last draw that had one: the registers its input info follows from,
	// compared and copied as bytes, and what they gave. Draws in a row mostly differ in user data.
	struct LastPixel {
		uint64_t                    shader_map     = 0; // ShaderMapVersion(); 0 if there was none.
		uint32_t                    target_mask    = 0;
		ShaderPixelParameterMode    parameter_mode = ShaderPixelParameterMode::FirstVertex;
		HW::PsStageRegisters        stage;
		HW::ShaderRegisters         shader;
		// Of slot 0 and the slots in the target mask.
		struct Target {
			HW::ColorInfo    info;
			HW::BlendControl blend;
			bool             bound = false;
		};
		std::array<Target, RENDER_COLOR_ATTACHMENTS_MAX> targets;

		ShaderParams         params;
		ShaderPixelInputInfo info; // Without its stage.
		ProgramEntry*        program = nullptr; // Null until it is looked up.

		[[nodiscard]] bool Matches(uint64_t version, const HW::Context& context,
		                           const HW::PixelShaderInfo& regs,
		                           ShaderPixelParameterMode   mode) const;
		void Remember(uint64_t version, const HW::Context& context, const HW::PixelShaderInfo& regs,
		              ShaderPixelParameterMode mode);
	};

	// Dispatches of a few shaders take turns. The program of the last one with these registers, in a
	// slot picked by the shader's address.
	struct RecentProgram {
		uint64_t             shader_map        = 0; // ShaderMapVersion(); 0 if there was none.
		HW::CsStageRegisters registers;
		uint8_t              thread_dimensions = 0;
		ProgramEntry*        program           = nullptr; // Null until it is looked up.
	};
	using RecentPrograms = std::array<RecentProgram, 2048>;

public:
	class Finder {
		friend class PipelineCache;

		ProgramKey             key;
		LastPixel              last_pixel;
		std::vector<uint32_t>  serving_inputs;
		TableReadAhead::Taker  taker;
		// The module of a program found last by its own variant, in a slot picked by the program.
		struct Last {
			const Program* program = nullptr;
			size_t         module  = 0;
		};
		std::array<Last, 1024> last;
		RecentPrograms         recent; // As m_recent_programs, for this thread.
	};

private:
	// Variants of one source share a bucket; ProgramKey equality compares the state.
	struct ProgramKeyHash {
		std::size_t operator()(const ProgramKey& key) const { return key.hash; }
	};

	struct GraphicsPipelineKeyHash {
		std::size_t operator()(const GraphicsPipelineKey& key) const;
	};

	using ModuleMap = std::unordered_map<uint64_t, const ShaderModule*>;

	// What a module is compiled from, as the shader list keeps it. The static state, wave size and
	// user data base follow from the input info, of which only the stage's own is kept.
	struct ModuleInputs {
		uint64_t              id              = 0; // Of the module, to check a rebuild against.
		ShaderType            stage           = ShaderType::Unknown;
		uint64_t              hash            = 0;
		uint32_t              user_data_count = 0;
		std::vector<uint32_t> code;
		std::vector<uint32_t> back_code;
		// The plan's buffers, images and samplers, which the specialization's entries index.
		std::array<uint32_t, 3>                      resource_counts {};
		ShaderRecompiler::IR::ResourceSpecialization specialization;
		ShaderRecompiler::IR::PushData::Window       push_data;
		ShaderVertexInputInfo                        vertex {};
		ShaderPixelInputInfo                         pixel;
		ShaderComputeInputInfo                       compute;
	};

	struct ListedSource {
		ProgramKey   key;
		ModuleInputs inputs; // Of any variant.
	};

	struct CompiledModule {
		ShaderModule                       module;
		std::vector<uint32_t>              spirv;
		uint32_t                           compile_ms = 0;
		std::optional<Common::CheckFailed> failed;
	};

	struct RebuiltModule {
		ProgramKey                         key;
		ShaderRecompiler::IR::ResourcePlan resource_plan;
		CompiledModule                     compiled;
	};

	// What the store and the list had of a shader before the game started, whatever its plan.
	struct StoredProgram {
		struct Module {
			uint64_t id     = 0;
			uint64_t record = 0; // Checksum of its record.
			uint64_t plan   = 0; // Program::plan_hash
			bool     broken = false; // See ShaderBuild::fixes.
		};
		std::vector<Module>                    modules;
		std::vector<std::pair<size_t, size_t>> listed; // Offset and size of the records in the list.
		bool                                   outdated = false;
	};

	// Makes what another build stored with this one, while the game runs on the old modules. What is
	// new goes to a file beside the store, which the next start takes over, see WorkInRenewed.
	struct Renewal {
		struct Shader {
			ProgramKey    key;
			StoredProgram stored;
		};
		using Record = std::vector<uint8_t>;
		// The outcome for one shader.
		struct Result {
			std::vector<uint64_t> kept;    // Records of the store that this build makes as well.
			std::vector<uint64_t> dropped; // Records of the store that go.
			// Records that come instead, by module id.
			std::vector<std::pair<uint64_t, Record>>   added;
			std::vector<std::pair<uint64_t, uint64_t>> renamed; // Module ids, old and new.
			std::vector<ShaderModule>                  build;   // Compute modules the driver has not seen.
		};

		std::vector<Shader>              graphics, compute;
		std::vector<uint8_t>             list; // The shader list's bytes.
		std::vector<GraphicsPipelineKey> pipelines;
		ModuleMap                        modules; // The graphics modules in use.
		ShaderStoreWriter                writer;
		std::stop_source                 stop;
		std::atomic_bool                 finished {false}; // Also when it was stopped.

		// Everything below, the writer and the store thread's jobs.
		std::mutex                            mutex;
		bool                                  stopped  = false; // Nothing more may be written.
		uint32_t                              results  = 0; // Written.
		uint32_t                              ready    = 0; // Of these, with all pipelines built.
		uint32_t                              built    = 0; // Pipelines.
		uint32_t                              saved    = 0; // Of these, in the driver cache's file.
		uint32_t                              kept     = 0; // Modules.
		uint32_t                              added    = 0;
		std::chrono::steady_clock::time_point next_save, next_size_check;

		std::jthread thread; // Last, so that it ends before the rest is destroyed.

		Renewal() = default;
		~Renewal() { stop.request_stop(); }
		KYTY_CLASS_NO_COPY(Renewal);
	};

	GraphicContext&                        m_graphics;
	const ShaderRecompiler::Spirv::Profile m_profile;
	ShaderRecompiler::IR::ImageHeapSource* m_image_heap;
	// FindGraphicsPrograms reads the programs with this held shared. The GPU thread, which alone
	// changes them, holds it while it adds a program, a module or a known variant.
	mutable std::shared_mutex              m_readers;
	std::unordered_map<ProgramKey, Program, ProgramKeyHash> m_program_cache;
	// Modules compiled per stage.
	std::array<uint32_t, static_cast<size_t>(ShaderType::TessellationEvaluation) + 1> m_compiled {};
	ProgramKey                             m_lookup_key;
	LastPixel                              m_last_pixel;
	vk::PipelineCache             m_driver_cache = nullptr;
	std::filesystem::path         m_driver_cache_path;
	std::filesystem::path         m_shader_store_path;
	std::filesystem::path         m_shader_list_path;
	std::vector<ListedSource>     m_listed_sources; // Compute programs, until the warm-up is done.
	std::unordered_map<ProgramKey, StoredProgram, ProgramKeyHash> m_stored; // Until then, too.
	std::vector<uint8_t>          m_list_bytes;     // The same, for StoredProgram::listed.
	// Of the modules loaded, for the log.
	uint32_t                      m_current_modules = 0;
	uint32_t                      m_old_modules     = 0;
	uint32_t                      m_broken_modules  = 0;
	uint32_t                      m_rebuilt_now     = 0;
	uint64_t                      m_code            = 0; // ShaderBuild::code with KYTY_SHADER_SWITCHES.
	// What made the records that are read next, or that were written last.
	uint64_t                      m_store_code      = 0;
	uint32_t                      m_store_fixes     = 0;
	bool                          m_store_readable  = false; // MeanTheSame
	// A start discards a driver cache of this size, see InitializeDriverCache.
	uint64_t                      m_driver_cache_limit = 0;
	std::chrono::steady_clock::time_point m_next_driver_cache_save;
	bool                          m_driver_cache_dirty = false;
	bool                          m_names_motion_target = false;
	uint64_t                      m_driver_cache_size  = 0; // Payload bytes in the file.
	std::unordered_map<GraphicsPipelineKey, Pipeline, GraphicsPipelineKeyHash> m_graphics_pipelines;
	// Recent draw pipeline entries (MRU at index 0).
	std::array<std::pair<const GraphicsPipelineKey, Pipeline>*, 4>             m_recent_pipelines {};
	std::unordered_map<uint64_t, Pipeline>                                     m_compute_pipelines;
	// Pipelines are created when the game first needs them, see Config::PipelinesOnDemandEnabled. Needs a
	// driver cache and a store. The modules in the store are freed then.
	bool                                                                       m_on_demand = false;
	// What there was before the game started. With m_on_demand not all of it is in the maps above; an
	// entry there always has its pipeline, or a worker that makes it.
	std::unordered_set<GraphicsPipelineKey, GraphicsPipelineKeyHash>           m_known_graphics;
	std::unordered_set<uint64_t>                                               m_known_compute; // By module id.
	std::unordered_set<uint64_t>                                               m_new_modules; // Until the warm-up is done.
	// Which pipelines the last sessions used, in <store>.used. Only a hint: without it a start makes sure
	// that the driver cache has all of them, and the game loads each when it needs it.
	struct UsedPipelines {
		static constexpr size_t            Sessions = 4; // Of those that used any. More make the start longer and need memory, fewer give more loads during play.
		std::vector<std::vector<uint64_t>> sessions;     // Ids as for NoteUse.
		bool                               baked = false; // The driver cache was seen to have all.
		Common::File                       file; // Of the store thread once the warm-up is done.
	};
	UsedPipelines                                                              m_uses;
	// ShadersId of the pipelines that the game was paused for, the latest last, in <store>.awaited. Every
	// start builds or loads these first and keeps them, however long ago they were used. Only a hint, as
	// above. Of the store thread once the warm-up is done.
	static constexpr size_t                                                    MaxAwaited = 1024;
	std::vector<uint64_t>                                                      m_awaited;
	struct LoadStats {
		struct Load {
			uint64_t                ns      = 0;
			uint64_t                read_ns = 0; // Of these, to read the modules and hand them to the driver.
			uint64_t                id      = 0; // As for NoteUse.
			std::array<uint64_t, 4> shaders {};  // Their hashes, 0 without that stage.
			std::chrono::steady_clock::time_point end;
		};
		std::atomic<uint32_t> loads {0}, misses {0}, over_10_ms {0}, over_50_ms {0};
		std::atomic<uint64_t> ns {0};
		std::mutex            mutex;
		std::array<Load, 5>   slowest {}; // The slowest first. With the mutex held.
		const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();

		void Note(const Load& load);
	};
	LoadStats                                                                  m_load_stats;
	uint32_t                                                                   m_baked = 0; // At the start, and not kept.
	RecentPrograms                                                             m_recent_programs;
	// The program with needs_readbacks that was last dispatched without being noted. Its words could be read
	// then, which holds on while nothing but its own dispatches follows.
	struct Readable {
		const Program* program = nullptr;
		uint64_t       window  = 0;
		uint64_t       work    = 0; // CommandScheduler::WorkCount after it.
		uint32_t       noted   = 0; // Of its dispatches since.
		bool           holds   = false;
	} m_readable;
	[[nodiscard]] size_t RecentProgramSlot(uint64_t address) const {
		return (address >> 8u) % (g_lookup_tables ? m_recent_programs.size() : 256u);
	}
	// Where the program of a dispatch with these registers is kept: null until it is looked up. shader_map
	// is ShaderMapVersion() from before the shader was looked up. Null without KYTY_DISPATCH_FAST.
	[[nodiscard]] ProgramEntry** KnownProgram(RecentPrograms& recents, uint64_t shader_map,
	                                          const HW::ComputeShaderInfo& regs,
	                                          uint8_t                      thread_dimensions) const;
	// Entries of m_compute_pipelines by the module's id.
	std::array<std::pair<const uint64_t, Pipeline>*, 1024>                     m_recent_compute {};
	struct TessLayoutEntry {
		ShaderTessellationInputInfo layout;
		bool                        failed = false;
		Common::CheckFailed         check {}; // Why.
	};
	std::unordered_map<uint64_t, TessLayoutEntry> m_tess_layouts;
	std::unordered_set<uint64_t>                  m_tess_drop_logged;
	std::unordered_set<uint64_t>                  m_tess_code_logged;
	uint32_t                                      m_tess_pipelines_created = 0;
	// Records everything first created if a shader store is open, and writes the driver cache.
	ShaderStoreWriter m_store;
	// Compute shaders whose waves run as two subgroups, to find the one behind a wrong picture.
	std::set<uint64_t> m_split_waves;
	// Null unless a shader list is open.
	std::unique_ptr<ShaderStoreWriter> m_list;
	// What the list holds: module ids, graphics pipeline key hashes and tessellation layout keys.
	std::unordered_set<uint64_t> m_listed;
	// Optional worker pool for KYTY_ASYNC_SHADERS=1 (null when disabled).
	std::unique_ptr<ShaderCompilePool> m_compile_pool;
	// Builds the pipelines that the warm-up lacked; null until there is one.
	std::unique_ptr<ShaderCompilePool> m_build_pool;
	// The same for pipelines that the driver cache has, which never wait for a compile.
	std::unique_ptr<ShaderCompilePool> m_load_pool;
	// Pipelines a worker finished that are not stored yet; null for a compute pipeline, whose module
	// is stored, and for a known one.
	std::mutex                              m_built_mutex;
	std::vector<const GraphicsPipelineKey*> m_built;
	std::atomic<bool>                       m_any_built {false};
	std::unique_ptr<Renewal>                m_renewal; // Null without background work.
	// Reads the plans of m_program_cache, so it goes first.
	std::unique_ptr<TableReadAhead> m_read_ahead;

	// Fills the state from the registers and calls program(params, input info, push data, known, failed)
	// for each stage, which returns its module. False without all of them.
	template <bool GpuThread, typename GetStageProgram>
	bool PrepareGraphicsStages(const DrawRegisters& registers, DrawRenderState& state,
	                           LastPixel& last_pixel, GetStageProgram&& program);
	// KYTY_WORKER_READS=2: counts a draw that differs though none of the stages is outdated.
	void CheckDraw(bool same, const DrawTables::Stage* vertex, const DrawTables::Stage* pixel) const;
	template <typename InputInfo>
	const ShaderModule* FindProgram(const ShaderParams& params, InputInfo& input_info,
	                                ShaderRecompiler::IR::PushData::Window& push_data,
	                                ProgramEntry** known, const TableReadAhead::Place& place,
	                                Finder& finder, DrawTables::Stage& tables);
	// With known, *known is the entry of the same shader and static state, or null, which sets it.
	// With failed, a check that fails gives null instead of ending the emulator, and is told there when
	// it is not known to fail.
	template <typename InputInfo>
	const ShaderModule* GetProgram(const ShaderParams& params, InputInfo& input_info,
	                               ShaderRecompiler::IR::PushData::Window& push_data,
	                               std::vector<std::pair<uint64_t, uint64_t>>* missing = nullptr,
	                               ProgramEntry** known = nullptr,
	                               std::optional<Common::CheckFailed>* failed = nullptr);
	// Null only with failed, as for GetProgram.
	ShaderModule* CompileModule(Program& program, const ProgramKey& key,
	                            ShaderRecompiler::CompileOptions       options,
	                            ShaderRecompiler::TranslateResult      translated,
	                            ShaderRecompiler::IR::PushData::Window push_data,
	                            std::optional<Common::CheckFailed>*    failed);
	void LogTessDropOnce(TessDropReason reason, uint64_t ls_hash, uint64_t hs_hash, uint64_t tes_hash,
	                     uint64_t ps_hash, uint32_t tf_param, const char* detail,
	                     const Common::CheckFailed& check, const DrawRegisters& registers);
	// The code of a shader that was refused, so that it can be put together again from the log.
	void LogRefusedShader(uint64_t address);
	// Compiles without touching the cache, so several threads may call it.
	CompiledModule CompileInputs(const ProgramKey& key, ShaderRecompiler::CompileOptions options,
	                             ShaderRecompiler::TranslateResult&&                 translated,
	                             const ShaderRecompiler::IR::ResourceSpecialization& specialization,
	                             ShaderRecompiler::IR::PushData::Window              push_data,
	                             std::span<const uint32_t> function_code) const;
	// Compiles a listed module, on any thread; nothing if this build or host does not make the
	// same module of it.
	std::optional<RebuiltModule> RebuildModule(ModuleInputs inputs) const;
	// Adds a module to the shader list on its first use if the list lacks it.
	template <typename InputInfo>
	void ListModule(const ShaderParams& params, const InputInfo& input_info,
	                ShaderRecompiler::IR::PushData::Window push_data, const Program& program,
	                const ShaderModule& module);
	// Copies of a pipeline's stages. Load makes the modules that were freed again, from the store, and
	// they go with the copies.
	class Stages {
	public:
		Stages(const PipelineCache& cache, const std::array<const ShaderModule*, 4>& stages);
		~Stages();
		KYTY_CLASS_NO_COPY(Stages);
		void Load();
		[[nodiscard]] std::array<const ShaderModule*, 4> Get() const;

	private:
		const PipelineCache&                       m_cache;
		std::array<std::optional<ShaderModule>, 4> m_stages;
		std::array<vk::ShaderModule, 4>            m_loaded {};
	};
	// Makes the handle of a module that was freed. False if it cannot be read.
	[[nodiscard]] bool RestoreModule(ShaderModule& module) const;
	// Frees the modules that can be read again. Warm-up only: nothing may be using them.
	void ReleaseStoredModules();
	// Creates the layouts of a new pipeline and has a worker build the rest from copies of the stages.
	// key is null for a compute pipeline, else the key in m_graphics_pipelines.
	// known: the driver cache should have it, so it is not a compile that can pause the game.
	void BuildPipeline(Pipeline& pipeline, const GraphicsPipelineKey* key,
	                   const std::array<const ShaderModule*, 4>& stages, bool known);
	// missed: the driver cache lacks a known pipeline.
	void CompilePipeline(Pipeline& pipeline, const GraphicsPipelineKey* key,
	                     std::unique_ptr<Stages> stages, bool missed);
	// Any thread, once the layouts exist. False only with only_cached.
	bool CreatePipeline(Pipeline& pipeline, const GraphicsPipelineKey* key,
	                    const std::array<const ShaderModule*, 4>& stages, bool only_cached) const;
	void DestroyPipeline(const Pipeline& pipeline) const;
	// Has the next starts load the pipeline. id: GraphicsPipelineKeyHash, or that of a compute module.
	void NoteUse(Pipeline& pipeline, uint64_t id);
	// Stores what the workers finished since the last call.
	void StoreBuilt();
	// Waits for the workers, too.
	void FinishBuilds();
	void InitializeDriverCache();
	// Marks the driver cache changed and, once per interval, has the store thread write it.
	// baked: at once, and if the file has the whole cache then, it gets the mark that says so.
	void CheckpointDriverCache(bool baked = false);
	// False if the file does not hold the whole cache now.
	bool WriteDriverCache();
	bool WriteMappedDriverCache();
	void NoteDriverCacheSaved(uint64_t size);
	// Whether most of a driver cache of this size is likely to be of pipelines that nobody needs, and the
	// driver's own cache on the disk has the others, so that making it anew takes seconds. compact is its
	// size after that was done last, 0 if unknown.
	[[nodiscard]] static bool HasLeftovers(uint64_t size, uint64_t compact, uint64_t disk_cache);
	// Whether the next start might discard the driver cache for its size alone if more were added.
	[[nodiscard]] bool IsDriverCacheFull() const;
	// Whether a worker of a pool builds something for the running game, or is about to.
	[[nodiscard]] static bool IsCompilingLive();

	// pipelineSerialization.cpp
	void WarmUp(const std::filesystem::path& path, std::stop_token stop = {});
	// offset: where the records are in the file.
	bool LoadRecord(std::span<const uint8_t>& records, uint64_t offset);
	// The program of the shader that has this saved plan, which is added if there is none. Null if the
	// plan is damaged.
	ProgramEntry* ProgramWithPlan(ProgramKey key, std::span<const uint8_t> plan);
	// Adds a module that the store lacks.
	void AddRebuilt(RebuiltModule&& rebuilt);
	// Appends which code makes the modules that follow, unless the store says so already.
	void StoreCode();
	// Opens the shader list and rebuilds its modules that are not loaded. Returns the keys it added
	// to the graphics pipelines.
	std::vector<const GraphicsPipelineKey*> LoadShaderList(std::stop_token stop);
	std::vector<const GraphicsPipelineKey*> LoadShaderManifest(
	    const std::filesystem::path& manifest_path, std::stop_token stop);
	friend ShaderManifestExportStats ExportShaderManifest(
	    const std::filesystem::path& shader_list_path,
	    const std::filesystem::path& game_root,
	    const std::filesystem::path& update_root,
	    const std::filesystem::path& out_manifest_path,
	    std::span<const std::string> candidate_rel_paths);
	void ListInputs(const ModuleInputs& inputs);
	void ListPipeline(const GraphicsPipelineKey& key);
	void ListLayout(uint64_t key, const ShaderTessellationInputInfo& layout);
	void StoreModule(const ProgramKey& key, const Program& program, const ShaderModule& module,
	                 const std::vector<uint32_t>& spirv);
	void NoteSplitWaves(const ShaderModule& module, std::span<const uint32_t> spirv);
	// These two also add to the shader list.
	void StorePipeline(const GraphicsPipelineKey& key);
	void StoreLayout(uint64_t key, const ShaderTessellationInputInfo& layout);
	// Compiles one module for the listed variants of a compute program that differ only in what a
	// module can serve together.
	void MergeListedModules(std::stop_token stop);
	[[nodiscard]] std::vector<ModuleInputs> MergeVariants(const Program&      program,
	                                                      const ModuleInputs& inputs) const;
	// Forgets the compute modules that another one of their program serves, so that they need no
	// pipeline. They stay in the shader store and the shader list.
	void DropServedModules();
	uint32_t DropServedModules(Program& program) const;
	// Whether another module of the program serves this one's variant.
	[[nodiscard]] static bool IsServed(const Program& program, const ShaderModule& module);

	// Starts the background work if there is any.
	void StartRenewal();
	void Renew(Renewal& renewal, const std::stop_token& stop);
	[[nodiscard]] std::optional<Renewal::Result> RenewShader(const Renewal&         renewal,
	                                                         const Renewal::Shader& shader,
	                                                         std::stop_token        stop) const;
	// Has the driver build the graphics pipelines with added modules. False without all of them.
	bool RenewGraphicsPipelines(Renewal&                                           renewal,
	                            const std::vector<std::optional<Renewal::Result>>& results,
	                            const std::stop_token&                             stop);
	bool RenewComputePipeline(Renewal& renewal, const ShaderModule& module, const std::stop_token& stop);
	// Runs create, which makes the pipeline, and frees it: it stays in the driver cache. False if the
	// driver failed, which is no reason to end the game.
	template <typename Create>
	bool BuildRenewed(Renewal& renewal, Pipeline& pipeline, const Create& create);
	// Until the driver can compile this many words without the game noticing, 0 for a translation.
	// False if it was stopped.
	static bool WaitForRoom(uint64_t words, const std::stop_token& stop);
	// With the mutex held.
	void WriteResult(Renewal& renewal, const Renewal::Result& result);
	void SaveRenewal(Renewal& renewal);
	// Every module by id, with id 0 naming an absent stage.
	[[nodiscard]] ModuleMap MapModules() const;
	// Nothing when a stage id of the key is not in `modules`.
	[[nodiscard]] static std::optional<std::array<const ShaderModule*, 4>>
	FindStages(const GraphicsPipelineKey& key, const ModuleMap& modules);
	// Names a pipeline by the hashes of its shaders, which stay the same when another build gives the
	// modules other ids. Pipelines that differ in state alone have the same one.
	[[nodiscard]] static uint64_t ShadersId(const std::array<uint64_t, 4>& shaders);
	// Any thread: the game was paused while it was waited for this pipeline, which was compiled.
	void NoteStall(const Pipeline& pipeline, uint64_t ns);
	void ReadAwaited(const std::filesystem::path& path);
	// The file of UsedPipelines.
	void ReadUses(const std::filesystem::path& path);
	void WriteUses(const std::filesystem::path& path);
	// Store thread: the driver cache's file has every pipeline.
	void NoteBaked();
};

// The shader store of the running title; empty unless --shader-cache is on in a Release build
// without debug dumps, which change the SPIR-V.
std::filesystem::path ShaderStorePath();
// Shader list format, part of the file name so that a new format leaves old lists alone. Bump it
// whenever a listed struct changes layout or meaning: ModuleInputs and the input infos, push-data
// window and ResourceSpecialization in it, GraphicsPipelineKey, or the reflected
// ShaderTessellationInputInfo. Changes to the recompiler alone do not need it.
constexpr uint32_t kShaderListVersion = 1;
// The shader list of the running title; empty unless --shader-list is on.
std::filesystem::path ShaderListPath();

ShaderManifestExportStats ExportShaderManifest(
    const std::filesystem::path& shader_list_path,
    const std::filesystem::path& game_root,
    const std::filesystem::path& update_root,
    const std::filesystem::path& out_manifest_path,
    std::span<const std::string> candidate_rel_paths = {});
// What GraphicContext::PrepareTextures keeps of the running title; empty without one.
std::filesystem::path TextureLevelsPath();
// Host capabilities that change the emitted SPIR-V.
ShaderRecompiler::Spirv::Profile SpirvProfile(const GraphicContext& graphics);

// Stages are indexed like GraphicsPipelineKey::stage_ids.
// Creates everything but the pipeline itself, for the stages that are not null.
void CreatePipelineLayouts(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                           std::span<const ShaderModule* const> stages);
// Build and publish the pipeline once its layouts exist. Any thread may call these.
// With only_cached they return false instead of compiling. That needs
// GraphicContext::pipeline_cache_control_enabled.
bool CreatePipelineInternal(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                            const GraphicsPipelineKey&                 key,
                            const std::array<const ShaderModule*, 4>& stages,
                            vk::PipelineCache driver_cache, bool only_cached = false);
bool CreatePipelineInternal(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                            const ShaderModule& module, vk::PipelineCache driver_cache,
                            bool only_cached = false);

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINECACHE_H_
