#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"

#include "common/compileLimit.h"
#include "common/logging/log.h"
#include "common/mappedOutput.h"
#include "common/parallelFor.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/presentation/systemOverlay.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/frontend/translate/Translate.h"
#include "graphics/shader/recompiler/ir/Serialize.h"
#include "graphics/shader/recompiler/ir/passes/ActiveValueForwarding.h"
#include "graphics/shader/recompiler/ir/passes/WaveHalves.h"
#include "graphics/shader/shaderCompiler.h"
#include "loader/systemContent.h"
#include "shaderCode.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <fmt/format.h>
#include <functional>
#include <future>
#include <iterator>
#include <limits>
#include <mutex>
#include <new>
#include <optional>
#include <ranges>
#include <spirv/unified1/spirv.hpp>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <xxhash.h>
#include <zstd.h>

// The shader store: a header, then zstd-compressed records of everything a run created first.
// Records are only appended, so a store cut short by a crash keeps every complete record.
// The shader list has the same records without a header, but holds what modules are compiled from
// instead of the modules, so it outlives changes to the recompiler and to the store.
//
// After a change of the recompiler the game starts with the stored modules all the same. Meanwhile a
// thread makes them again from the shader list and compares. What came out the same is kept, the rest
// goes to the driver and then to <store>.new, which the next start works into the store.
namespace Libs::Graphics {

// KYTY_SHADER_LAYOUT of the records of contract 20. Another one gives another contract by itself. Put
// the new value from shaderCode.h here only if old records still read right, or make 20 a 21 with it.
#define KYTY_STORED_LAYOUT 0x97ad899cb44b4e75ull
#if KYTY_SHADER_LAYOUT != KYTY_STORED_LAYOUT
#pragma message("Stored shaders have another layout now: every player's are built anew once, see KYTY_STORED_LAYOUT")
#endif

ShaderBuild g_shader_build {
    .contract = KYTY_SHADER_LAYOUT == KYTY_STORED_LAYOUT ? 20 : KYTY_SHADER_LAYOUT,
    .code     = KYTY_SHADER_CODE,
    .fixes    = {
        [](const ShaderModule& module) {
            return module.info.stage == ShaderType::Local ||
                   module.info.stage == ShaderType::TessellationControl ||
                   module.info.stage == ShaderType::TessellationEvaluation;
        }, // Tessellation layout/lowering fixes, dynamic factors, outer-factor init, and stride folding.
        [](const ShaderModule& module) {
            return ShaderRecompiler::Frontend::RanksLanesInOrder(module.info.shader_hash);
        }, // The radix sorts relied on the order in which the card serves the lanes of a wave.
        [](const ShaderModule& module) {
            return ShaderRecompiler::Frontend::CutsParentWalks(module.info.shader_hash);
        }, // Walks to the root of a broken tree never ended.
        [](const ShaderModule& module) { return module.info.shader_hash == 0xcbe672c242463bc8ull; },
        // The same in this shader, for stores that already have the line above without it.
        [](const ShaderModule& module) {
            return ShaderRecompiler::Frontend::ListedNodesPc(module.info.shader_hash) != UINT32_MAX;
        }, // RTX 50 cards rotated nodes that are not in the list.
        [](const ShaderModule& module) {
            return ShaderRecompiler::IR::SplitsPieceLoops(module.info.shader_hash);
        }, // Not broken, but slow, and so large that the renewal gets to them last.
        [](const ShaderModule& module) {
            return ShaderRecompiler::IR::DropsOverwrittenHalves(module.info.shader_hash);
        }, // Not broken, but slow.
        [](const ShaderModule& module) {
            return ShaderRecompiler::IR::NeedsWaveBarriers(module.info.shader_hash);
        }, // Contact shadows and other 1-wave LDS shaders need barriers on host threads.
        [](const ShaderModule& module) {
            return module.info.stage == ShaderType::Compute;
        }, // RTX 50 cards ran lanes that are done in other compute shaders too, see EmitConditionRef.
    }};

namespace {

// With their results and arguments, which decide how many values follow.
constexpr std::string_view Opcodes[] = {
#define VALUE_OPCODE(name, ...) #name ":" #__VA_ARGS__,
#include "graphics/shader/recompiler/ir/opcodes/ValueOpcodes.inc"
#undef VALUE_OPCODE
};

constexpr StoredOpcodes FirstOpcodes(size_t count) {
	uint64_t hash = 0xcbf29ce484222325ull; // FNV-1a
	for (size_t i = 0; i < count; i++) {
		for (const char c: Opcodes[i]) hash = (hash ^ static_cast<uint8_t>(c)) * 0x100000001b3ull;
		hash = (hash ^ 0xffu) * 0x100000001b3ull;
	}
	return {static_cast<uint32_t>(count), hash};
}

// g_shader_build.code, and another number with other values of the switches that change the SPIR-V.
uint64_t CodeWithSwitches() {
	auto code = g_shader_build.code;
	for (const char* name: {KYTY_SHADER_SWITCHES}) {
		if (const char* value = std::getenv(name); value != nullptr && value[0] != '\0') {
			const auto text = fmt::format("{:016x}{}={}", code, name, value);
			code            = XXH3_64bits(text.data(), text.size());
		}
	}
	return code;
}

using ShaderRecompiler::IR::IoAll;
using ShaderRecompiler::IR::Reader;
using ShaderRecompiler::IR::Writer;

enum class Record : uint8_t {
	Module,
	GraphicsPipeline,
	TessellationLayout,
	ModuleInputs,
	// What made the modules that follow: code, number of fixes, StoredOpcodes. Before the first one it
	// is code 0 of version 20.
	Code,
	Renewed, // Only in <store>.new, for one shader: records of the store kept and dropped, and added.
	Ready,   // The same, how many of the Renewed can be used.
};

constexpr std::array<uint8_t, 8> kShaderManifestMagic = {'K', 'Y', 'T', 'Y', 'S', 'M', '0', '1'};
constexpr uint32_t               kShaderManifestVersion = 1;
constexpr size_t                 kShaderManifestHeaderSize =
    kShaderManifestMagic.size() + sizeof(kShaderManifestVersion);

enum class ManifestRecord : uint8_t {
	ModuleRef          = 1,
	GraphicsPipeline   = 2,
	TessellationLayout = 3,
};

std::filesystem::path ShaderManifestPathFromList(const std::filesystem::path& list_path) {
	if (list_path.empty()) {
		return {};
	}
	const auto                 name    = list_path.filename().string();
	constexpr std::string_view kSuffix = ".shaderlist";
	if (!name.ends_with(kSuffix)) {
		return {};
	}
	auto out_name = name.substr(0, name.size() - kSuffix.size());
	out_name += ".shadermanifest";
	return list_path.parent_path() / out_name;
}

bool IsSafeRelPath(std::string_view rel) {
	if (rel.empty() || rel.front() == '/' || rel.front() == '\\' ||
	    rel.find(':') != std::string_view::npos) {
		return false;
	}
	const std::filesystem::path path(rel);
	if (path.is_absolute() || path.has_root_name() || path.has_root_directory()) {
		return false;
	}
	for (const auto& part: path) {
		if (part == "..") {
			return false;
		}
	}
	return true;
}

template <class S, class Inputs> void IoInputsMeta(S& io, Inputs& inputs) {
	IoAll(io, inputs.id, inputs.stage, inputs.hash, inputs.user_data_count, inputs.resource_counts,
	      inputs.specialization, inputs.push_data);
	switch (inputs.stage) {
		case ShaderType::Pixel: IoAll(io, inputs.pixel); break;
		case ShaderType::Compute: IoAll(io, inputs.compute); break;
		default: IoAll(io, inputs.vertex); break;
	}
}

struct ManifestSliceLoc {
	std::string rel_path;
	uint64_t    file_offset = 0;
	uint32_t    byte_len    = 0;
	uint64_t    hash        = 0;
	bool        matched     = false;
};

// Precedes each record's zstd frame.
struct Frame {
	uint32_t compressed_size = 0;
	uint32_t raw_size        = 0;
	uint64_t checksum        = 0; // XXH3 of the compressed bytes.
};

// What every record depends on besides its own fields.
std::vector<uint8_t> StoreHeader(const GraphicContext& graphics) {
	Writer header;
	IoAll(header, g_shader_build.contract, SpirvProfile(graphics),
	      graphics.GetPhysicalDeviceProperties().limits.maxComputeSharedMemorySize,
	      ShaderRecompiler::Spirv::SplitsWaves());
	return std::move(header.bytes);
}

// Record fields, shared by writing and reading.
template <class S, class Key> void IoKey(S& io, Key& key) {
	auto& [stage, hash, user_data_count, static_state, plan] = key; // The plan itself is stored.
	IoAll(io, stage, hash, user_data_count, static_state);
}

template <class S, class Module> void IoModule(S& io, Module& stage) {
	// The handle and the word count come from the SPIR-V; stored programs have no function code.
	auto& [id, handle, info, specialization, specialization_hash, function_code, spirv_words,
	       rect_parameters, mesh_task, listed] = stage;
	IoAll(io, id, info, specialization, rect_parameters, mesh_task);
}

template <class S, class Inputs> void IoInputs(S& io, Inputs& inputs) {
	IoAll(io, inputs.id, inputs.stage, inputs.hash, inputs.user_data_count, inputs.code,
	      inputs.back_code, inputs.resource_counts, inputs.specialization, inputs.push_data);
	switch (inputs.stage) {
		case ShaderType::Pixel: IoAll(io, inputs.pixel); break;
		case ShaderType::Compute: IoAll(io, inputs.compute); break;
		default: IoAll(io, inputs.vertex); break;
	}
}

// Equal for listed inputs that give interchangeable modules, whatever build listed them under which
// id. Nothing for a record that no build wrote. static_state becomes that of the ProgramKey.
template <class Inputs>
std::optional<uint64_t> InputsIdentity(const Inputs& inputs, std::vector<uint32_t>& static_state) {
	switch (inputs.stage) {
		case ShaderType::Pixel:
			if (inputs.pixel.input_num > std::size(inputs.pixel.interpolator_settings)) return {};
			BuildStageStaticKey(inputs.pixel, static_state);
			break;
		case ShaderType::Compute: BuildStageStaticKey(inputs.compute, static_state); break;
		default:
			if (inputs.vertex.resources_num < 0 ||
			    inputs.vertex.resources_num > ShaderVertexInputInfo::RES_MAX) return {};
			BuildStageStaticKey(inputs.vertex, static_state);
			break;
	}
	Writer bytes;
	IoAll(bytes, inputs.stage, inputs.hash, inputs.user_data_count, static_state, inputs.push_data,
	      ShaderRecompiler::IR::HashSpecialization(inputs.specialization));
	return XXH3_64bits(bytes.bytes.data(), bytes.bytes.size());
}

// Drops what older builds made variants of and this one does not.
void UpdateSpecialization(ShaderRecompiler::IR::ResourceSpecialization& specialization) {
	const auto& native = ShaderRecompiler::IR::g_native_srgb_views;
	for (auto& image: specialization.images) {
		image.skip_degamma = false;
		if ((image.srgb_decode == Prospero::BufferFormat::k8Srgb && native.r8) ||
		    (image.srgb_decode == Prospero::BufferFormat::k8_8Srgb && native.r8g8)) {
			image.srgb_decode = Prospero::BufferFormat::kInvalid;
		}
	}
}

std::vector<uint8_t> PipelineRecord(const GraphicsPipelineKey& key) {
	Writer record;
	IoAll(record, Record::GraphicsPipeline);
	record.Raw(&key, sizeof(key));
	return std::move(record.bytes);
}

std::vector<uint8_t> LayoutRecord(uint64_t key, const ShaderTessellationInputInfo& layout) {
	Writer record;
	IoAll(record, Record::TessellationLayout, key, layout);
	return std::move(record.bytes);
}

// Reads a whole file; a missing one is empty. False if it exists but was not read completely.
bool ReadBytes(const std::filesystem::path& path, std::vector<uint8_t>& bytes) {
	if (!Common::File::IsFileExisting(path)) {
		return true;
	}
	Common::File file;
	if (!file.Open(path, Common::File::Mode::Read)) {
		return false;
	}
	bytes.resize(file.Size());
	uint32_t read = 0;
	file.Read(bytes.data(), static_cast<uint32_t>(bytes.size()), &read);
	const bool complete = read == bytes.size();
	bytes.resize(read);
	return complete;
}

Frame FrameOf(std::span<const uint8_t> packed) {
	Frame frame;
	std::memcpy(&frame, packed.data(), sizeof(frame));
	return frame;
}

// The first record with its frame as it is in the file; empty if it is damaged.
std::span<const uint8_t> FirstPacked(std::span<const uint8_t> records) {
	// Far above any record; bounds what a damaged size can allocate.
	constexpr uint32_t MaxRecordSize = 256u << 20u;
	if (records.size() < sizeof(Frame)) {
		return {};
	}
	const auto frame = FrameOf(records);
	if (records.size() - sizeof(frame) < frame.compressed_size || frame.raw_size > MaxRecordSize) {
		return {};
	}
	const auto compressed = records.subspan(sizeof(frame), frame.compressed_size);
	if (XXH3_64bits(compressed.data(), compressed.size()) != frame.checksum ||
	    ZSTD_getFrameContentSize(compressed.data(), compressed.size()) != frame.raw_size) {
		return {};
	}
	return records.first(sizeof(frame) + compressed.size());
}

// Unpacks the first record into `raw` and returns its size in the file, or 0 if it is damaged.
size_t ReadFrame(std::span<const uint8_t> records, std::vector<uint8_t>& raw) {
	const auto packed = FirstPacked(records);
	if (packed.empty()) {
		return 0;
	}
	raw.resize(FrameOf(packed).raw_size);
	const auto compressed = packed.subspan(sizeof(Frame));
	if (ZSTD_decompress(raw.data(), raw.size(), compressed.data(), compressed.size()) != raw.size()) {
		return 0;
	}
	return packed.size();
}

std::vector<uint8_t> Pack(std::span<const uint8_t> record) {
	std::vector<uint8_t> bytes(sizeof(Frame) + ZSTD_compressBound(record.size()));
	const auto size = ZSTD_compress(bytes.data() + sizeof(Frame), bytes.size() - sizeof(Frame),
	                                record.data(), record.size(), 3);
	EXIT_IF(ZSTD_isError(size));
	const Frame frame {.compressed_size = static_cast<uint32_t>(size),
	                   .raw_size        = static_cast<uint32_t>(record.size()),
	                   .checksum        = XXH3_64bits(bytes.data() + sizeof(Frame), size)};
	std::memcpy(bytes.data(), &frame, sizeof(frame));
	bytes.resize(sizeof(Frame) + size);
	return bytes;
}

std::vector<uint8_t> CodeRecord(uint64_t code) {
	Writer     record;
	const auto opcodes = FirstOpcodes(std::size(Opcodes));
	IoAll(record, Record::Code, code, static_cast<uint32_t>(g_shader_build.fixes.size()), opcodes.count,
	      opcodes.hash);
	return std::move(record.bytes);
}

template <class Key, class Module>
std::vector<uint8_t> ModuleRecord(const Key& key, const ShaderRecompiler::IR::ResourcePlan& plan,
                                  const Module& module, const std::vector<uint32_t>& spirv) {
	Writer record;
	IoAll(record, Record::Module);
	IoKey(record, key);
	IoAll(record, ShaderRecompiler::IR::SaveResourcePlan(plan));
	IoModule(record, module);
	IoAll(record, spirv); // Last, for ShaderStoreWriter::ReadSpirv.
	return std::move(record.bytes);
}

// Reads what follows the type of a ModuleRecord. False if it is damaged.
template <class Key, class Module>
bool ReadModule(Reader& reader, Key& key, std::vector<uint8_t>& plan, Module& module,
                std::vector<uint32_t>& spirv) {
	IoKey(reader, key);
	IoAll(reader, plan);
	IoModule(reader, module);
	IoAll(reader, spirv);
	if (!reader.ok || !reader.bytes.empty()) {
		return false;
	}
	module.spirv_words         = spirv.size();
	module.specialization_hash = ShaderRecompiler::IR::HashSpecialization(module.specialization);
	return true;
}

std::filesystem::path WithSuffix(std::filesystem::path path, const char* suffix) {
	path += suffix;
	return path;
}

// Works what the background work of an earlier start made into the store. The old store stays until
// the new one is complete, and doing it again changes nothing. Returns the number of shaders. A full
// disk only costs what was made.
size_t WorkInRenewed(const std::filesystem::path& path, std::span<const uint8_t> header) {
	struct Shader {
		std::vector<uint64_t> kept, dropped, added;
	};
	Common::MappedInput store, renewed;
	if (!store.Open(path) || !renewed.Open(WithSuffix(path, ".new"))) {
		return 0;
	}
	for (const auto* file: {&store, &renewed}) {
		if (file->Bytes().size() < header.size() ||
		    !std::ranges::equal(file->Bytes().first(header.size()), header)) {
			return 0;
		}
	}
	std::vector<Shader>                                    shaders;
	uint32_t                                               ready = 0;
	std::unordered_map<uint64_t, std::span<const uint8_t>> modules;
	std::span<const uint8_t>                               code;
	std::vector<uint8_t>                                   raw;
	auto                                                   records = renewed.Bytes().subspan(header.size());
	while (const auto size = ReadFrame(records, raw)) {
		const auto packed = records.first(size);
		records           = records.subspan(size);
		Reader reader {raw};
		auto   type = Record::Module;
		IoAll(reader, type);
		if (type == Record::Code) {
			code = packed;
		} else if (type == Record::Module) {
			modules.emplace(FrameOf(packed).checksum, packed);
		} else if (type == Record::Renewed) {
			auto& shader = shaders.emplace_back();
			IoAll(reader, shader.kept, shader.dropped, shader.added);
		} else if (type == Record::Ready) {
			IoAll(reader, ready);
		}
		if (!reader.ok) {
			return 0;
		}
	}
	shaders.resize(std::min<size_t>(shaders.size(), ready));
	if (shaders.empty() || code.empty()) {
		return 0;
	}
	std::unordered_set<uint64_t>          kept, dropped, written;
	std::vector<std::span<const uint8_t>> current; // Made by the code of the renewed file.
	for (const auto& shader: shaders) {
		kept.insert(shader.kept.begin(), shader.kept.end());
		dropped.insert(shader.dropped.begin(), shader.dropped.end());
		for (const auto checksum: shader.added) {
			const auto module = modules.find(checksum);
			if (module == modules.end()) {
				return 0;
			}
			current.push_back(module->second);
		}
	}

	std::error_code error;
	const auto      temp_path = WithSuffix(path, ".tmp");
	Common::File    file;
	if (!file.Create(temp_path)) {
		return 0;
	}
	bool       complete = true;
	const auto write    = [&](std::span<const uint8_t> bytes) {
		uint32_t size = 0;
		file.Write(bytes.data(), static_cast<uint32_t>(bytes.size()), &size);
		complete = complete && size == bytes.size();
	};
	write(header);
	const auto               code_size = FrameOf(code).raw_size;
	std::span<const uint8_t> new_code; // Written with the first record that it is for.
	std::span<const uint8_t> packed;
	for (records = store.Bytes().subspan(header.size()); !(packed = FirstPacked(records)).empty();
	     records = records.subspan(packed.size())) {
		const auto frame = FrameOf(packed);
		if (frame.raw_size == code_size && ReadFrame(packed, raw) != 0 &&
		    raw[0] == static_cast<uint8_t>(Record::Code)) {
			new_code = packed;
		} else if (kept.contains(frame.checksum)) {
			current.push_back(packed);
		} else if (!dropped.contains(frame.checksum)) {
			if (!new_code.empty()) write(std::exchange(new_code, {}));
			write(packed);
			written.insert(frame.checksum);
		}
	}
	write(code);
	for (const auto& record: current) {
		if (written.insert(FrameOf(record).checksum).second) write(record);
	}
	complete = file.Flush() && complete;
	file.Close();
	store.Close();
	if (complete) {
		std::filesystem::rename(temp_path, path, error);
	}
	if (!complete || error) {
		std::filesystem::remove(temp_path, error);
		return 0;
	}
	return shaders.size();
}

// False if there was too little memory for the job. That must not end the game.
template <typename Job>
bool HasMemoryFor(const Job& job) {
	try {
		job();
		return true;
	} catch (const std::bad_alloc&) {
		Log::WriteToConsoleAndLog("Shader cache: too little memory to renew a shader now\n");
		return false;
	}
}

// On few threads that leave the game its cores, however many it uses for its own shaders.
template <typename Job>
void ForEachInBackground(size_t count, const std::stop_token& stop, const Job& job) {
	std::atomic_size_t next = 0;
	const auto         work = [&] {
		Common::Thread::SetCurrentPriorityLowest();
		for (auto i = next++; i < count && !stop.stop_requested(); i = next++) {
			(void)HasMemoryFor([&] { job(i); });
		}
	};
	const auto threads = std::clamp<size_t>(std::thread::hardware_concurrency() / 5u, 1, 3);
	std::vector<std::jthread> helpers;
	for (auto i = std::min(count, threads); i > 1; i--) {
		helpers.emplace_back(work);
	}
	work();
}

// The file of UsedPipelines: 64-bit words. The first names the format; SessionMark begins a session,
// BakedMark says that the driver cache has every pipeline, and any other is the id of a pipeline.
constexpr uint64_t UsesFormat = 0x31'73'65'73'75ull, SessionMark = 0, BakedMark = 1;
// The file of PipelineCache::m_awaited: this word, then the ids.
constexpr uint64_t AwaitedFormat = 0x31'74'69'61'77'61ull;

// KYTY_AWAITED_PIPELINES=0 neither notes nor prefers the pipelines that the game was paused for.
bool PrefersAwaited() {
	const char* env = std::getenv("KYTY_AWAITED_PIPELINES");
	return env == nullptr || std::strcmp(env, "0") != 0;
}

// Checked dynamically so tests can toggle it with ScopedEnv.
bool RebuildOnStartEnabled() noexcept {
	const char* env = std::getenv("KYTY_REBUILD_ON_START");
	return env != nullptr && env[0] != '\0' && std::string_view(env) != "0";
}

// Captures rebuilt module records while WarmUp compacts an outdated store under
// KYTY_REBUILD_ON_START=1 (single-threaded on the WarmUp thread after ParallelFor).
struct RebuildStoreCapture {
	std::unordered_set<uint64_t>                           replaced_ids;
	std::unordered_set<uint64_t>                           written_ids;
	std::vector<std::pair<uint64_t, std::vector<uint8_t>>> records;
};
thread_local RebuildStoreCapture* g_rebuild_capture = nullptr;

struct RebuildStoreCaptureGuard {
	explicit RebuildStoreCaptureGuard(RebuildStoreCapture* capture) : prev(g_rebuild_capture) {
		g_rebuild_capture = capture;
	}
	~RebuildStoreCaptureGuard() { g_rebuild_capture = prev; }
	RebuildStoreCaptureGuard(const RebuildStoreCaptureGuard&)            = delete;
	RebuildStoreCaptureGuard& operator=(const RebuildStoreCaptureGuard&) = delete;
	RebuildStoreCapture* prev = nullptr;
};

struct RewrittenPlace {
	uint64_t module = 0;
	uint64_t offset = 0;
	size_t   size   = 0;
};

// Tracks per-module outdated status and file offsets while WarmUp loads a store under
// KYTY_REBUILD_ON_START=1 so only genuinely outdated listed modules are rebuilt and m_on_demand
// can be restored even when no store rewrite occurs.
struct WarmUpLoadState {
	std::unordered_set<uint64_t> outdated_module_ids;
	std::vector<RewrittenPlace>  loaded_places;
};
thread_local WarmUpLoadState* g_warmup_load = nullptr;

struct WarmUpLoadStateGuard {
	explicit WarmUpLoadStateGuard(WarmUpLoadState* state) : prev(g_warmup_load) {
		g_warmup_load = state;
	}
	~WarmUpLoadStateGuard() { g_warmup_load = prev; }
	WarmUpLoadStateGuard(const WarmUpLoadStateGuard&)            = delete;
	WarmUpLoadStateGuard& operator=(const WarmUpLoadStateGuard&) = delete;
	WarmUpLoadState* prev = nullptr;
};

// Atomically rewrites `path` with non-replaced old records, then `code`, the newly rebuilt
// module records in `capture`, pipeline keys not about to be stored by WarmUp, and tessellation
// layouts. Returns the new file size on success, or std::nullopt on failure (leaving `path` intact).
std::optional<uint64_t> RewriteStoreOnStart(
    const std::filesystem::path& path, std::span<const uint8_t> header,
    std::span<const uint8_t> old_records, const RebuildStoreCapture& capture, uint64_t code,
    const std::function<void(const std::function<void(std::span<const uint8_t>)>&)>&
                                 write_remaining,
    std::vector<RewrittenPlace>& new_places) {
	const auto   temp_path = WithSuffix(path, ".tmp");
	Common::File file;
	if (!file.Create(temp_path)) {
		return std::nullopt;
	}
	bool       complete = true;
	uint64_t   offset   = 0;
	const auto write    = [&](std::span<const uint8_t> bytes) {
		uint32_t size = 0;
		file.Write(bytes.data(), static_cast<uint32_t>(bytes.size()), &size);
		complete = complete && size == bytes.size();
		offset += bytes.size();
	};
	write(header);
	std::span<const uint8_t> pending_code;
	std::vector<uint8_t>     raw;
	std::span<const uint8_t> packed;
	for (auto records = old_records; !(packed = FirstPacked(records)).empty();
	     records      = records.subspan(packed.size())) {
		if (ReadFrame(packed, raw) == 0) {
			break;
		}
		Reader reader {raw};
		auto   type = Record::Module;
		IoAll(reader, type);
		if (!reader.ok) {
			break;
		}
		if (type == Record::Code) {
			pending_code = packed;
		} else if (type == Record::Module) {
			ShaderType            stage           = ShaderType::Unknown;
			uint64_t              hash            = 0;
			uint32_t              user_data_count = 0;
			std::vector<uint32_t> static_state;
			std::vector<uint8_t>  plan;
			uint64_t              id = 0;
			IoAll(reader, stage, hash, user_data_count, static_state, plan, id);
			if (!reader.ok) {
				break;
			}
			if (capture.replaced_ids.contains(id) || capture.written_ids.contains(id)) {
				continue;
			}
			if (!pending_code.empty()) {
				write(std::exchange(pending_code, {}));
			}
			new_places.push_back({id, offset, packed.size()});
			write(packed);
		}
	}
	write(Pack(CodeRecord(code)));
	for (const auto& [id, record]: capture.records) {
		new_places.push_back({id, offset, record.size()});
		write(record);
	}
	write_remaining(write);
	complete = file.Flush() && complete;
	file.Close();
	std::error_code error;
	if (complete) {
		std::filesystem::rename(temp_path, path, error);
	}
	if (!complete || error) {
		std::filesystem::remove(temp_path, error);
		return std::nullopt;
	}
	return offset;
}

std::vector<uint64_t> ReadWords(const std::filesystem::path& path) {
	std::vector<uint8_t> bytes;
	(void)ReadBytes(path, bytes);
	std::vector<uint64_t> words(bytes.size() / sizeof(uint64_t));
	std::memcpy(words.data(), bytes.data(), words.size() * sizeof(uint64_t));
	return words;
}

// Replaces the whole file or leaves it as it was, and then returns false.
bool WriteWords(const std::filesystem::path& path, std::span<const uint64_t> words) {
	const auto      temp_path = WithSuffix(path, ".tmp");
	const auto      bytes     = static_cast<uint32_t>(words.size_bytes());
	uint32_t        written   = 0;
	std::error_code error;
	Common::File    file;
	if (file.Create(temp_path)) {
		file.Write(words.data(), bytes, &written);
		file.Close();
	}
	if (written == bytes) std::filesystem::rename(temp_path, path, error);
	return written == bytes && !error;
}

constexpr auto RenewalSaveInterval = std::chrono::minutes {15}; // It is gigabytes.

void LogDriverCacheFull() {
	Log::WriteToConsoleAndLog(
	    "Shader cache: the driver cache is nearly as large as it may get, so no more shaders are renewed "
	    "and the old ones stay. A start without its .bin file builds all pipelines anew.\n");
}

} // namespace

bool MeanTheSame(const StoredOpcodes& stored) {
	return stored.count <= std::size(Opcodes) &&
	       (FirstOpcodes(stored.count).hash ^ (g_shader_build.pretend_opcodes ? 1u : 0u)) == stored.hash;
}

void ShaderStoreWriter::Open(const std::filesystem::path& path, std::span<const uint8_t> header,
                             uint64_t kept) {
	Common::File::CreateDirectories(path.parent_path());
	if (kept == 0) {
		if (m_file.Create(path)) {
			m_file.Write(header.data(), static_cast<uint32_t>(header.size()));
		}
	} else if (m_file.Open(path, Common::File::Mode::ReadWrite)) {
		m_file.Truncate(kept);
		m_file.Seek(kept);
	}
}

ShaderStoreWriter::ShaderStoreWriter() {
	m_thread = std::jthread([this](std::stop_token stop) {
		std::unique_lock lock(m_mutex);
		// Once stop is requested the wait returns false only when the queue is empty.
		while (m_ready.wait(lock, stop, [this] { return !m_jobs.empty(); })) {
			const auto job = std::move(m_jobs.front());
			m_jobs.pop();
			lock.unlock();
			job();
			lock.lock();
		}
	});
}

void ShaderStoreWriter::Append(std::vector<uint8_t>&& record, uint64_t module) {
	Post([this, module, record = std::move(record)] {
		const auto bytes  = Pack(record);
		const auto offset = m_file.Tell();
		uint32_t   size   = 0;
		// A failed write leaves a partial record; the next run drops it and everything after it.
		m_file.Write(bytes.data(), static_cast<uint32_t>(bytes.size()), &size);
		if (module != 0 && size == bytes.size()) NotePlace(module, offset, size);
	});
}

void ShaderStoreWriter::Flush() {
	std::promise<void> done;
	Post([&done] { done.set_value(); });
	done.get_future().wait();
}

bool ShaderStoreWriter::OpenToRead(const std::filesystem::path& path) {
	const std::scoped_lock lock(m_read_mutex);
	return !m_read_file.IsInvalid() || m_read_file.Open(path, Common::File::Mode::Read);
}

void ShaderStoreWriter::NotePlace(uint64_t module, uint64_t offset, size_t size) {
	const std::scoped_lock lock(m_read_mutex);
	m_places.insert_or_assign(module, Place {offset, size});
}

bool ShaderStoreWriter::Holds(uint64_t module) const {
	const std::scoped_lock lock(m_read_mutex);
	return !m_read_file.IsInvalid() && m_places.contains(module);
}

std::vector<uint32_t> ShaderStoreWriter::ReadSpirv(uint64_t module, uint64_t words) const {
	std::vector<uint8_t> packed, record;
	{
		const std::scoped_lock lock(m_read_mutex);
		const auto             place = m_places.find(module);
		if (place == m_places.end() || m_read_file.IsInvalid()) {
			return {};
		}
		packed.resize(place->second.size);
		uint32_t size = 0;
		m_read_file.Seek(place->second.offset);
		m_read_file.Read(packed.data(), static_cast<uint32_t>(packed.size()), &size);
		packed.resize(size);
	}
	const auto bytes = words * sizeof(uint32_t);
	if (bytes == 0 || ReadFrame(packed, record) == 0 || record.size() < bytes) {
		return {};
	}
	std::vector<uint32_t> spirv(words);
	std::memcpy(spirv.data(), record.data() + record.size() - bytes, bytes); // See ModuleRecord.
	if (spirv[0] != spv::MagicNumber) {
		return {};
	}
	return spirv;
}

void ShaderStoreWriter::AppendPacked(std::vector<uint8_t>&& packed) {
	Post([this, packed = std::move(packed)] {
		m_file.Write(packed.data(), static_cast<uint32_t>(packed.size()));
	});
}

void ShaderStoreWriter::Post(Common::UniqueFunction<void>&& job) {
	{
		std::scoped_lock lock(m_mutex);
		m_jobs.push(std::move(job));
	}
	m_ready.notify_one();
}

void PipelineCache::WarmUp(const std::filesystem::path& path, std::stop_token stop) {
	if (path.empty() && m_shader_list_path.empty()) {
		return;
	}
	struct WarmUpActiveGuard {
		explicit WarmUpActiveGuard(uint32_t threads) { SetShaderWarmUpActive(true, threads); }
		~WarmUpActiveGuard() { SetShaderWarmUpActive(false, 0); }
		WarmUpActiveGuard(const WarmUpActiveGuard&)            = delete;
		WarmUpActiveGuard& operator=(const WarmUpActiveGuard&) = delete;
	};
	const auto threads = static_cast<uint32_t>(Common::ParallelThreads());
	WarmUpActiveGuard active_guard(threads);

	const auto start            = std::chrono::steady_clock::now();
	const bool rebuild_on_start = RebuildOnStartEnabled() && !m_shader_list_path.empty();
	const bool want_on_demand   = Config::PipelinesOnDemandEnabled() && m_driver_cache != nullptr &&
	                              m_graphics.pipeline_cache_control_enabled;
	std::vector<uint8_t> old_store_bytes;
	std::vector<uint8_t> store_header;
	uint64_t             store_kept_bytes = 0;
	bool                 compact_store    = false;
	WarmUpLoadState      warmup_load;
	WarmUpLoadStateGuard load_guard(rebuild_on_start ? &warmup_load : nullptr);
	const auto           restore_on_demand = [&](std::span<const RewrittenPlace> places) {
		m_on_demand = want_on_demand && m_store.OpenToRead(path);
		if (m_on_demand) {
			for (const auto& place: places) {
				m_store.NotePlace(place.module, place.offset, place.size);
			}
		}
	};
	m_code = CodeWithSwitches();
	if (!path.empty()) {
		store_header = StoreHeader(m_graphics);
		SetShaderWarmUpPhase(ShaderWarmUpPhase::ReadingCache);
		if (const auto renewed_path = WithSuffix(path, ".new");
		    Common::File::IsFileExisting(renewed_path)) {
			const auto shaders = WorkInRenewed(path, store_header);
			Log::WriteToConsoleAndLog(fmt::format(
			    "Shader cache: took over {} shaders renewed in the background\n", shaders));
			std::error_code error;
			std::filesystem::remove(renewed_path, error);
		}
		(void)ReadBytes(path, old_store_bytes);
		SetShaderWarmUpFileBytes(old_store_bytes.size());
		Log::WriteToConsoleAndLog(fmt::format(
		    "Shader cache: compiling shaders and pipelines from {} ({:.1f} MB) with {} threads\n",
		    Common::PathToString(path), static_cast<double>(old_store_bytes.size()) / 1'000'000.0,
		    threads));
		auto       records  = std::span<const uint8_t>(old_store_bytes);
		const bool reusable = records.size() >= store_header.size() &&
		                      std::ranges::equal(records.first(store_header.size()), store_header);
		if (!reusable && !old_store_bytes.empty()) {
			Log::WriteToConsoleAndLog(fmt::format(
			    "Shader cache: made for another contract, GPU or setting (contract {:x} here), every shader "
			    "is built anew\n",
			    g_shader_build.contract));
		}
		m_store_readable = MeanTheSame(Version20Opcodes);
		// Defer opening m_store when KYTY_REBUILD_ON_START=1 so an outdated store can be replaced
		// atomically via .tmp + rename without holding open handles to `path`.
		if (!rebuild_on_start) {
			m_on_demand = want_on_demand && (!reusable || m_store.OpenToRead(path));
		}
		if (reusable) {
			SetShaderWarmUpPhase(ShaderWarmUpPhase::LoadingModules);
			records              = records.subspan(store_header.size());
			uint32_t record_step = 0;
			while (!stop.stop_requested() &&
			       LoadRecord(records, old_store_bytes.size() - records.size())) {
				if ((++record_step & 31u) == 0u) {
					SetShaderWarmUpLoadedCounts(static_cast<uint32_t>(m_program_cache.size()),
					                            record_step);
				}
			}
		}
		if (stop.stop_requested()) {
			Log::WriteToConsoleAndLog("Shader cache: warmup cancelled during load\n");
			return;
		}
		// A damaged record ends the store; the records before it stay.
		store_kept_bytes = reusable ? old_store_bytes.size() - records.size() : 0;
		compact_store    = rebuild_on_start && reusable && m_old_modules != 0;
		if (!compact_store) {
			m_store.Open(path, store_header, store_kept_bytes);
			if (rebuild_on_start) {
				restore_on_demand(warmup_load.loaded_places);
			} else {
				m_on_demand = m_on_demand && m_store.OpenToRead(path);
			}
			old_store_bytes.clear();
		}
	}
	RebuildStoreCapture                     capture;
	std::vector<const GraphicsPipelineKey*> listed_pipelines;
	{
		RebuildStoreCaptureGuard guard(compact_store ? &capture : nullptr);
		if (!m_shader_list_path.empty()) {
			listed_pipelines = LoadShaderList(stop);
		}
		if (const auto manifest_path = ShaderManifestPathFromList(m_shader_list_path);
		    !manifest_path.empty() && !stop.stop_requested()) {
			auto manifest_pipelines = LoadShaderManifest(manifest_path, stop);
			listed_pipelines.insert(listed_pipelines.end(), manifest_pipelines.begin(),
			                        manifest_pipelines.end());
		}
		DropServedModules();
		MergeListedModules(stop);
	}
	const std::unordered_set<const GraphicsPipelineKey*> listed(listed_pipelines.begin(),
	                                                            listed_pipelines.end());
	if (compact_store) {
		if (stop.stop_requested()) {
			Log::WriteToConsoleAndLog("Shader cache: warmup cancelled before replacing store\n");
			return;
		}
		if (!capture.records.empty() || !capture.replaced_ids.empty()) {
			std::vector<RewrittenPlace> new_places;
			const auto                  old_records =
			    std::span<const uint8_t>(old_store_bytes)
			        .subspan(store_header.size(), store_kept_bytes - store_header.size());
			const auto write_remaining = [&](const std::function<void(std::span<const uint8_t>)>& write) {
				for (const auto& key: m_known_graphics) {
					if (!listed.contains(&key)) {
						write(Pack(PipelineRecord(key)));
					}
				}
				for (const auto& [key, entry]: m_tess_layouts) {
					if (!entry.failed) {
						write(Pack(LayoutRecord(key, entry.layout)));
					}
				}
			};
			if (const auto new_size = RewriteStoreOnStart(path, store_header, old_records, capture,
			                                              m_code, write_remaining, new_places)) {
				m_store_code  = m_code;
				m_store_fixes = static_cast<uint32_t>(g_shader_build.fixes.size());
				m_store.Open(path, store_header, *new_size);
				m_on_demand = want_on_demand && m_store.OpenToRead(path);
				if (m_on_demand) {
					for (const auto& place: new_places) {
						m_store.NotePlace(place.module, place.offset, place.size);
					}
				}
			} else {
				Log::WriteToConsoleAndLog(
				    "Shader cache: cannot replace outdated store, appending rebuilt modules instead\n");
				m_store.Open(path, store_header, store_kept_bytes);
				m_store_code  = m_code;
				m_store_fixes = static_cast<uint32_t>(g_shader_build.fixes.size());
				m_store.AppendPacked(Pack(CodeRecord(m_code)));
				for (auto& [id, record]: capture.records) {
					m_store.AppendPacked(std::move(record));
				}
			}
		} else {
			m_store.Open(path, store_header, store_kept_bytes);
			restore_on_demand(warmup_load.loaded_places);
		}
		old_store_bytes.clear();
		old_store_bytes.shrink_to_fit();
	}
	Log::WriteToConsoleAndLog(fmt::format(
	    "Shader cache: {} modules are current, {} are of an older build and used all the same, {} are "
	    "rebuilt now, {} were left out for a fix\n",
	    m_current_modules, m_old_modules, m_rebuilt_now, m_broken_modules));
	const auto modules = MapModules();
	SetShaderWarmUpLoadedCounts(static_cast<uint32_t>(m_program_cache.size()),
	                            static_cast<uint32_t>(modules.size() - 1));
	// Names the pipelines that hold up a rebuild. The log takes one writer at a time.
	std::mutex slow_mutex;
	const auto log_slow = [&](std::chrono::steady_clock::time_point job_start, const char* stage,
	                          uint64_t hash, uint64_t id) {
		const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
		                    std::chrono::steady_clock::now() - job_start)
		                    .count();
		if (ms >= 10000) {
			std::scoped_lock lock(slow_mutex);
			Log::WriteToConsoleAndLog(fmt::format(
			    "Shader cache: slow {} pipeline, shader 0x{:016x} module {}, {} ms\n", stage, hash,
			    id, ms));
		}
	};
	// Everything is made sure to be in the driver cache, but only what was used lately stays. Without its
	// file that takes all of them, or the next save would leave out the rest.
	const auto uses_path = WithSuffix(path, ".used");
	bool       bake      = m_on_demand;
	std::unordered_set<uint64_t> used;
	if (m_on_demand) {
		ReleaseStoredModules();
		ReadUses(uses_path);
		if (m_driver_cache_size == 0) m_uses.baked = false;
		bake = !m_uses.baked;
		WriteUses(uses_path);
		for (const auto& session: m_uses.sessions) used.insert(session.begin(), session.end());
	}
	std::unordered_set<uint64_t> awaited;
	if (!path.empty()) {
		ReadAwaited(WithSuffix(path, ".awaited"));
		awaited.insert(m_awaited.begin(), m_awaited.end());
	}
	struct Job {
		const GraphicsPipelineKey*         key = nullptr; // Null for a compute pipeline.
		std::array<const ShaderModule*, 4> stages {};
		Pipeline*                          kept  = nullptr; // Null for one that goes again.
		bool                               fresh = false; // Not in the driver cache, as far as known.
		bool                               made  = false;
		bool                               awaited = false; // The game was paused for one like it.
	};
	std::vector<Job> jobs, others;
	const auto add = [&](const GraphicsPipelineKey* key, const std::array<const ShaderModule*, 4>& stages) {
		const auto id = key != nullptr ? GraphicsPipelineKeyHash {}(*key) : stages[0]->id;
		Job        job {.key = key, .stages = stages};
		job.fresh = listed.contains(key) || std::ranges::any_of(stages, [&](const ShaderModule* stage) {
			            return stage != nullptr && m_new_modules.contains(stage->id);
		            });
		if (!awaited.empty()) {
			std::array<uint64_t, 4> shaders {};
			for (size_t i = 0; i < stages.size(); i++) {
				if (stages[i] != nullptr) shaders[i] = stages[i]->info.shader_hash;
			}
			job.awaited = awaited.contains(ShadersId(shaders));
		}
		if (!m_on_demand || job.awaited || used.contains(id)) {
			job.kept = key != nullptr ? &m_graphics_pipelines[*key] : &m_compute_pipelines[id];
		}
		(job.kept != nullptr || job.fresh || bake ? jobs : others).push_back(job);
	};
	// A key with a stage missing from the store has no pipeline.
	std::erase_if(m_known_graphics, [&](const GraphicsPipelineKey& key) {
		const auto stages = FindStages(key, modules);
		if (stages) add(&key, *stages);
		return !stages;
	});
	// A compute pipeline depends only on its module.
	for (const auto* module: modules | std::views::values) {
		if (module != nullptr && module->info.stage == ShaderType::Compute) {
			m_known_compute.insert(module->id);
			add(nullptr, {module});
		}
	}
	const auto first_others = std::ranges::stable_partition(jobs, &Job::awaited).begin();
	if (!awaited.empty()) {
		Log::WriteToConsoleAndLog(fmt::format(
		    "Shader cache: {} pipelines come first, as the game was paused for {} like them\n",
		    first_others - jobs.begin(), awaited.size()));
	}
	std::atomic_uint32_t missed = 0;
	const auto           run    = [&] {
		SetShaderWarmUpPhase(ShaderWarmUpPhase::CompilingPipelines);
		SetShaderWarmUpPipelineCounts(0, static_cast<uint32_t>(jobs.size()));
		Common::ParallelFor(jobs.size(), [&](size_t i) {
			auto& job = jobs[i];
			if (stop.stop_requested()) {
				return;
			}
			if (job.made) {
				IncrementShaderWarmUpPipelinesDone();
				return;
			}
			const auto job_start = std::chrono::steady_clock::now();
			Pipeline   unused;
			auto&      pipeline = job.kept != nullptr ? *job.kept : unused;
			Stages     stages(*this, job.stages);
			stages.Load();
			CreatePipelineLayouts(m_graphics, pipeline, job.stages);
			const bool cached = m_on_demand && !bake && !job.fresh;
			if (!cached || !CreatePipeline(pipeline, job.key, stages.Get(), true)) {
				missed += cached ? 1u : 0u;
				(void)CreatePipeline(pipeline, job.key, stages.Get(), false);
			}
			DestroyPipeline(unused);
			job.made         = true;
			const auto* last = job.key != nullptr ? job.stages.back() : job.stages[0];
			log_slow(job_start, job.key != nullptr ? "graphics" : "compute",
			         last != nullptr ? last->info.shader_hash : 0, last != nullptr ? last->id : 0);
			IncrementShaderWarmUpPipelinesDone();
		});
	};
	run();
	if (missed != 0 && !stop.stop_requested()) {
		// The driver's own files are gone, or a crash came before they were written.
		Log::WriteToConsoleAndLog(fmt::format(
		    "Shader cache: the driver cache lacks {} pipelines, so all are checked\n", missed.load()));
		bake         = true;
		m_uses.baked = false;
		WriteUses(uses_path);
		jobs.insert(jobs.end(), others.begin(), others.end());
		run();
	}
	m_baked = static_cast<uint32_t>(
	    std::ranges::count_if(jobs, [](const Job& job) { return job.made && job.kept == nullptr; }));
	for (const auto* module: modules | std::views::values) {
		if (module != nullptr && module->info.stage == ShaderType::Compute) {
			if (const auto pipeline = m_compute_pipelines.find(module->id);
			    pipeline != m_compute_pipelines.end() && pipeline->second.pipeline != nullptr) {
				ReleaseComputeModule(*module);
			}
		}
	}
	for (const auto& job: jobs) {
		if (job.made && listed.contains(job.key)) {
			StorePipeline(*job.key);
		}
	}
	// After a cancelled start.
	std::erase_if(m_graphics_pipelines,
	              [](const auto& entry) { return entry.second.pipeline == nullptr; });
	std::erase_if(m_compute_pipelines,
	              [](const auto& entry) { return entry.second.pipeline == nullptr; });
	if (!stop.stop_requested() && !jobs.empty()) {
		SetShaderWarmUpPhase(ShaderWarmUpPhase::SavingCache);
		// Everything was built anew, which can take many minutes: a crash must not cost that again.
		if (m_driver_cache_size == 0) m_next_driver_cache_save = {};
		CheckpointDriverCache(bake);
	} else if (bake && !stop.stop_requested()) {
		m_store.Post([this] { NoteBaked(); }); // There is no pipeline that a save could lack.
	}
	std::string split_waves;
	for (const auto hash: m_split_waves) split_waves += fmt::format(" 0x{:016x}", hash);
	Log::WriteToConsoleAndLog(fmt::format(
	    "Compute waves as two subgroups (KYTY_WAVE32_CS): {}, shader cache {}, {} shaders:{}\n",
	    ShaderRecompiler::Spirv::SplitsWaves() ? "on" : "off", Common::PathToString(path),
	    m_split_waves.size(), split_waves));
	Log::WriteToConsoleAndLog(fmt::format(
	    "Shader cache: {} {} programs, {} modules, {} pipelines in {} ms, {} more are loaded when the game "
	    "needs them\n",
	    stop.stop_requested() ? "cancelled after" : "loaded",
	    m_program_cache.size(), modules.size() - 1,
	    m_graphics_pipelines.size() + m_compute_pipelines.size(),
	    std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() -
	                                                          start)
	        .count(),
	    m_known_graphics.size() + m_known_compute.size() - m_graphics_pipelines.size() -
	        m_compute_pipelines.size()));
	if (RebuildOnStartEnabled()) {
		if (m_store) {
			m_store.Flush();
		}
		if (m_list != nullptr && *m_list) {
			m_list->Flush();
		}
	}
}

std::vector<const GraphicsPipelineKey*> PipelineCache::LoadShaderList(std::stop_token stop) {
	const auto start = std::chrono::steady_clock::now();
	const auto name  = Common::PathToString(m_shader_list_path);
	SetShaderWarmUpPhase(ShaderWarmUpPhase::ReadingCache);
	std::vector<uint8_t> bytes;
	if (!ReadBytes(m_shader_list_path, bytes)) {
		// Opening it for writing would start it over.
		Log::WriteToConsoleAndLog(fmt::format("Shader list: cannot read {}, disabled\n", name));
		return {};
	}
	SetShaderWarmUpFileBytes(bytes.size());
	SetShaderWarmUpPhase(ShaderWarmUpPhase::LoadingModules);
	const bool                                   rebuild_on_start = RebuildOnStartEnabled();
	std::unordered_set<uint64_t>                 outdated_ids;
	std::unordered_map<uint64_t, ProgramEntry*>  outdated_programs;
	if (rebuild_on_start && g_warmup_load != nullptr) {
		for (auto& entry: m_program_cache) {
			if (!entry.second.outdated) {
				continue;
			}
			for (const auto& module: entry.second.modules) {
				if (!g_warmup_load->outdated_module_ids.contains(module.id)) {
					continue;
				}
				outdated_ids.insert(module.id);
				outdated_programs.emplace(module.id, &entry);
			}
		}
	}
	const auto                              loaded = MapModules();
	std::vector<ModuleInputs>               missing;
	std::vector<GraphicsPipelineKey>        listed_keys;
	std::vector<const GraphicsPipelineKey*> pipelines;
	// Another build may give a listed module another id. The pipelines find it by what it was made of:
	// the identity of each listed id, and the module that there is for each identity.
	std::unordered_map<uint64_t, uint64_t>  identities, current;
	std::unordered_set<ProgramKey, ProgramKeyHash> sources;
	uint32_t                                found = 0, cached = 0, skipped = 0;
	auto                                    records = std::span<const uint8_t>(bytes);
	std::vector<uint8_t>                    raw;
	while (const auto size = ReadFrame(records, raw)) {
		if (stop.stop_requested()) {
			return pipelines;
		}
		const auto offset = bytes.size() - records.size();
		records           = records.subspan(size);
		found++;
		Reader     reader {raw};
		auto       type     = Record::Module;
		const auto complete = [&] { return reader.ok && reader.bytes.empty(); };
		IoAll(reader, type);
		// An intact record this build cannot use stays in the file.
		switch (type) {
			case Record::ModuleInputs: {
				ModuleInputs inputs;
				IoInputs(reader, inputs);
				UpdateSpecialization(inputs.specialization);
				ProgramKey key {.stage           = inputs.stage,
				                .hash            = inputs.hash,
				                .user_data_count = inputs.user_data_count};
				const auto identity =
				    complete() ? InputsIdentity(inputs, key.static_state) : std::nullopt;
				if (identity) {
					identities.emplace(inputs.id, *identity);
					if (const auto stored = m_stored.find(key); stored != m_stored.end()) {
						stored->second.listed.emplace_back(offset, size);
					}
					if (inputs.stage == ShaderType::Compute && sources.insert(key).second) {
						m_listed_sources.push_back({std::move(key), inputs});
					}
				}
				if (!identity) {
					skipped++;
				} else if (loaded.contains(inputs.id) && !outdated_ids.contains(inputs.id)) {
					m_listed.insert(inputs.id);
					current.insert_or_assign(*identity, inputs.id);
					cached++;
				} else if (!m_listed.insert(inputs.id).second) {
					cached++;
				} else {
					missing.push_back(std::move(inputs));
				}
				break;
			}
			case Record::GraphicsPipeline: {
				GraphicsPipelineKey key;
				reader.Raw(&key, sizeof(key));
				if (!complete() || key.rendering.color_count > RENDER_COLOR_ATTACHMENTS_MAX ||
				    key.vertex_input.binding_count > ShaderVertexInputInfo::RES_MAX ||
				    key.vertex_input.attribute_count > ShaderVertexInputInfo::RES_MAX) {
					skipped++;
					break;
				}
				m_listed.insert(GraphicsPipelineKeyHash {}(key));
				listed_keys.push_back(key);
				break;
			}
			case Record::TessellationLayout: {
				uint64_t                    key = 0;
				ShaderTessellationInputInfo layout;
				IoAll(reader, key, layout);
				if (!complete()) {
					skipped++;
					break;
				}
				cached++; // Needs no rebuild.
				m_listed.insert(key);
				if (m_tess_layouts.try_emplace(key, TessLayoutEntry {layout, false}).second) {
					StoreLayout(key, layout);
				}
				break;
			}
			default: skipped++; break;
		}
	}
	// A damaged record ends the list; the records before it stay. This is the one file that nothing can
	// make again, so what is cut off stays beside it.
	if (!records.empty()) {
		const auto      kept = WithSuffix(m_shader_list_path, ".bak");
		std::error_code error;
		if (const auto size = std::filesystem::file_size(kept, error); error || size <= bytes.size()) {
			std::filesystem::copy_file(m_shader_list_path, kept,
			                           std::filesystem::copy_options::overwrite_existing, error);
		}
	}
	m_list = std::make_unique<ShaderStoreWriter>();
	m_list->Open(m_shader_list_path, {}, bytes.size() - records.size());
	if (!*m_list) {
		m_list.reset();
		Log::WriteToConsoleAndLog(fmt::format("Shader list: cannot write {}\n", name));
	}
	// Modules from the store join on their first use, which has their guest code.
	for (const auto& key: m_known_graphics) {
		ListPipeline(key);
	}
	for (const auto& [key, entry]: m_tess_layouts) {
		if (!entry.failed) {
			ListLayout(key, entry.layout);
		}
	}

	// Of records with the same identity one is enough.
	std::unordered_set<uint64_t>                  building;
	std::vector<std::pair<uint64_t, uint64_t>>    deduped_outdated;
	cached += static_cast<uint32_t>(std::erase_if(missing, [&](const ModuleInputs& inputs) {
		const auto identity = identities.at(inputs.id);
		const bool drop     = current.contains(identity) || !building.insert(identity).second;
		if (drop && outdated_ids.contains(inputs.id)) {
			deduped_outdated.emplace_back(inputs.id, identity);
		}
		return drop;
	}));

	SetShaderWarmUpPhase(ShaderWarmUpPhase::RebuildingShaders);
	SetShaderWarmUpPipelineCounts(0, static_cast<uint32_t>(missing.size()));
	std::vector<std::optional<RebuiltModule>> results(missing.size());
	Common::ParallelFor(missing.size(), [&](size_t i) {
		if (stop.stop_requested()) {
			return;
		}
		auto inputs = missing[i];
		inputs.id   = 0; // The id may be another one now.
		results[i]  = RebuildModule(std::move(inputs));
		IncrementShaderWarmUpPipelinesDone();
	});
	const auto remove_outdated = [&](uint64_t old_id) {
		const auto found = outdated_programs.find(old_id);
		if (found == outdated_programs.end()) {
			return;
		}
		auto* entry   = found->second;
		auto& modules = entry->second.modules;
		for (size_t idx = 0; idx < modules.size();) {
			if (modules[idx].id != old_id) {
				idx++;
				continue;
			}
			m_graphics.device.destroyShaderModule(modules[idx].module, nullptr);
			modules.erase(modules.begin() + static_cast<ptrdiff_t>(idx));
			if (m_old_modules != 0) {
				m_old_modules--;
			}
			if (g_rebuild_capture != nullptr) {
				g_rebuild_capture->replaced_ids.insert(old_id);
			}
		}
		outdated_programs.erase(found);
		if (g_warmup_load != nullptr) {
			g_warmup_load->outdated_module_ids.erase(old_id);
		}
		if (modules.empty() || std::ranges::none_of(modules, [&](const ShaderModule& module) {
			    return outdated_programs.contains(module.id) ||
			           (g_warmup_load != nullptr &&
			            g_warmup_load->outdated_module_ids.contains(module.id));
		    })) {
			entry->second.outdated = false;
			ProgramKey stored_key  = entry->first;
			stored_key.plan        = 0;
			if (const auto first = m_program_cache.find(stored_key); first != m_program_cache.end()) {
				bool any_outdated = false;
				for (const ProgramEntry* cur = &*first; cur != nullptr; cur = cur->second.newer) {
					any_outdated |= cur->second.outdated;
				}
				if (!any_outdated) {
					if (const auto stored = m_stored.find(stored_key); stored != m_stored.end()) {
						if (std::ranges::none_of(stored->second.modules, &StoredProgram::Module::broken)) {
							stored->second.outdated = false;
						}
					}
				}
			}
		}
	};
	uint32_t                               rebuilt = 0, renamed = 0;
	std::unordered_set<uint64_t>           added;
	std::unordered_map<uint64_t, uint64_t> remapped;
	for (size_t i = 0; i < results.size(); ++i) {
		auto& result = results[i];
		if (!result) {
			skipped++;
			continue;
		}
		rebuilt++;
		auto&      compiled     = result->compiled;
		const auto id           = compiled.module.id;
		const auto old_id       = missing[i].id;
		const bool was_outdated = outdated_ids.contains(old_id);
		current.insert_or_assign(identities.at(old_id), id);
		if (was_outdated) {
			remapped.insert_or_assign(old_id, id);
			remove_outdated(old_id);
			if (id != old_id && outdated_ids.contains(id)) {
				remove_outdated(id);
			}
		}
		if (id != old_id) {
			// Listed under its new id as well, so that the next start finds it in the store.
			renamed++;
			missing[i].id = id;
			m_listed.erase(id); // Two records may become one module; each needs its entry.
			ListInputs(missing[i]);
		}
		if ((loaded.contains(id) && !outdated_ids.contains(id)) || !added.insert(id).second) {
			m_graphics.device.destroyShaderModule(compiled.module.module, nullptr);
			continue;
		}
		AddRebuilt(std::move(*result));
		m_rebuilt_now++;
	}
	for (const auto& [old_id, identity]: deduped_outdated) {
		if (const auto module = current.find(identity); module != current.end()) {
			remapped.insert_or_assign(old_id, module->second);
			remove_outdated(old_id);
		}
	}
	if (!remapped.empty()) {
		std::vector<GraphicsPipelineKey> to_reinsert;
		std::erase_if(m_known_graphics, [&](const GraphicsPipelineKey& key) {
			auto updated = key;
			bool touched = false;
			bool changed = false;
			for (auto& id: updated.stage_ids) {
				if (const auto mapped = remapped.find(id); mapped != remapped.end()) {
					touched = true;
					if (mapped->second != id) {
						id      = mapped->second;
						changed = true;
					}
				}
			}
			if (!touched) {
				return false;
			}
			if (changed) {
				if (m_names_motion_target) updated.NameMotionTarget();
				to_reinsert.push_back(updated);
				return true;
			}
			pipelines.push_back(&key);
			return false;
		});
		for (const auto& key: to_reinsert) {
			const auto [entry, inserted] = m_known_graphics.insert(key);
			pipelines.push_back(&*entry);
			if (inserted) {
				StorePipeline(*entry);
			}
		}
	}
	for (auto& key: listed_keys) {
		bool changed = false;
		for (auto& id: key.stage_ids) {
			if (const auto mapped = remapped.find(id); mapped != remapped.end()) {
				changed |= mapped->second != id;
				id = mapped->second;
				continue;
			}
			const auto identity = (loaded.contains(id) && !outdated_ids.contains(id))
			                          ? identities.end()
			                          : identities.find(id);
			if (identity == identities.end()) continue;
			if (const auto module = current.find(identity->second); module != current.end()) {
				changed |= module->second != id;
				id = module->second;
			}
		}
		if (m_names_motion_target) key.NameMotionTarget();
		const auto [entry, inserted] = m_known_graphics.insert(key);
		if (inserted) {
			pipelines.push_back(&*entry);
			if (changed) {
				StorePipeline(*entry);
			}
		} else {
			cached++;
		}
	}
	Log::WriteToConsoleAndLog(fmt::format(
	    "Shader list: {} records in {}, {} already cached, {} shaders rebuilt ({} under a new id), {} "
	    "skipped, {} pipelines to build, {} ms{}\n",
	    found, name, cached, rebuilt, renamed, skipped, pipelines.size(),
	    std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() -
	                                                          start)
	        .count(),
	    stop.stop_requested() ? " (cancelled)" : ""));
	m_list_bytes = std::move(bytes);
	return pipelines;
}

PipelineCache::ProgramEntry* PipelineCache::ProgramWithPlan(ProgramKey               key,
                                                            std::span<const uint8_t> plan) {
	const auto    hash = XXH3_64bits(plan.data(), plan.size());
	ProgramEntry* last = nullptr;
	key.plan           = 0;
	if (const auto first = m_program_cache.find(key); first != m_program_cache.end()) {
		last = &*first;
		while (last->second.plan_hash != hash && last->second.newer != nullptr) {
			last = last->second.newer;
		}
		if (last->second.plan_hash == hash) return last;
		key.plan = hash;
	}
	const auto added = m_program_cache.try_emplace(std::move(key)).first;
	if (!ShaderRecompiler::IR::LoadResourcePlan(plan, added->second.resource_plan)) {
		m_program_cache.erase(added);
		return nullptr;
	}
	added->second.plan_hash = hash;
	if (last != nullptr) last->second.newer = &*added;
	return &*added;
}

void PipelineCache::AddRebuilt(RebuiltModule&& rebuilt) {
	const auto plan  = ShaderRecompiler::IR::SaveResourcePlan(rebuilt.resource_plan);
	auto*      entry = ProgramWithPlan(std::move(rebuilt.key), plan);
	EXIT_IF(entry == nullptr);
	auto& compiled = rebuilt.compiled;
	m_new_modules.insert(compiled.module.id);
	StoreModule(entry->first, entry->second, compiled.module, compiled.spirv);
	entry->second.modules.push_back(std::move(compiled.module));
}

bool PipelineCache::LoadRecord(std::span<const uint8_t>& records, uint64_t offset) {
	std::vector<uint8_t> raw;
	const auto           size = ReadFrame(records, raw);
	if (size == 0) {
		return false;
	}
	Reader     reader {raw};
	auto       type     = Record::Module;
	const auto complete = [&] { return reader.ok && reader.bytes.empty(); };
	IoAll(reader, type);
	switch (type) {
		case Record::Module: {
			ProgramKey            key;
			std::vector<uint8_t>  plan;
			ShaderModule          module;
			std::vector<uint32_t> spirv;
			// Before the plan is read, whose opcodes may have other numbers now.
			if (!m_store_readable || !ReadModule(reader, key, plan, module, spirv)) {
				return false;
			}
			const bool  old    = m_store_code != m_code;
			const auto& fixes  = g_shader_build.fixes;
			const auto  known  = static_cast<ptrdiff_t>(std::min<size_t>(m_store_fixes, fixes.size()));
			const bool  broken = std::any_of(fixes.begin() + known, fixes.end(),
			                                 [&](const auto& mends) { return mends(module); });
			auto&       stored = m_stored[key];
			stored.modules.push_back({module.id, FrameOf(records).checksum,
			                          XXH3_64bits(plan.data(), plan.size()), broken});
			stored.outdated |= old || broken;
			if (broken) [[unlikely]] {
				m_broken_modules++;
				break;
			}
			auto* entry = ProgramWithPlan(std::move(key), plan);
			if (entry == nullptr) {
				return false;
			}
			(old ? m_old_modules : m_current_modules)++;
			entry->second.outdated |= old;
			if (g_warmup_load != nullptr) {
				if (old) {
					g_warmup_load->outdated_module_ids.insert(module.id);
				} else {
					g_warmup_load->outdated_module_ids.erase(module.id);
				}
				g_warmup_load->loaded_places.push_back({module.id, offset, size});
			}
			if (m_on_demand) {
				m_store.NotePlace(module.id, offset, size);
			} else {
				module.module = CompileSPV(spirv, m_graphics.device);
			}
			NoteSplitWaves(module, spirv);
			entry->second.modules.push_back(std::move(module));
			break;
		}
		case Record::Code: {
			StoredOpcodes opcodes;
			uint64_t      code  = 0;
			uint32_t      fixes = 0;
			IoAll(reader, code, fixes, opcodes.count, opcodes.hash);
			if (!complete() || !MeanTheSame(opcodes)) {
				return false;
			}
			m_store_code     = code;
			m_store_fixes    = fixes;
			m_store_readable = true;
			break;
		}
		case Record::GraphicsPipeline: {
			GraphicsPipelineKey key;
			reader.Raw(&key, sizeof(key));
			if (!complete()) {
				return false;
			}
			if (m_names_motion_target) key.NameMotionTarget();
			m_known_graphics.insert(key);
			break;
		}
		case Record::TessellationLayout: {
			uint64_t                    key = 0;
			ShaderTessellationInputInfo layout;
			IoAll(reader, key, layout);
			if (!complete()) {
				return false;
			}
			m_tess_layouts.try_emplace(key, TessLayoutEntry {layout, false});
			break;
		}
		default: return false;
	}
	records = records.subspan(size);
	return true;
}

// Two halves in one thread always declare the ballot capability, a half of its own never does.
void PipelineCache::NoteSplitWaves(const ShaderModule& module, std::span<const uint32_t> spirv) {
	if (module.info.stage != ShaderType::Compute || module.info.wave_size != 64u ||
	    m_graphics.subgroup_size != 32u) {
		return;
	}
	for (size_t at = 5; at + 1 < spirv.size() && (spirv[at] & spv::OpCodeMask) == spv::OpCapability;
	     at += spirv[at] >> spv::WordCountShift) {
		if (spirv[at + 1] == spv::CapabilityGroupNonUniformBallot) return;
	}
	if (m_split_waves.insert(module.info.shader_hash).second && !IsShaderWarmUpActive()) {
		LOGF("Compute waves as two subgroups: also shader 0x%016" PRIx64 "\n",
		     module.info.shader_hash);
	}
}

// Records are encoded here, since programs and modules change later.
void PipelineCache::StoreModule(const ProgramKey& key, const Program& program,
                                const ShaderModule& module, const std::vector<uint32_t>& spirv) {
	NoteSplitWaves(module, spirv);
	if (g_rebuild_capture != nullptr) {
		g_rebuild_capture->written_ids.insert(module.id);
		g_rebuild_capture->records.emplace_back(
		    module.id, Pack(ModuleRecord(key, program.resource_plan, module, spirv)));
		return;
	}
	if (!m_store) {
		return;
	}
	StoreCode();
	m_store.Append(ModuleRecord(key, program.resource_plan, module, spirv), module.id);
}

void PipelineCache::StoreCode() {
	const auto fixes = static_cast<uint32_t>(g_shader_build.fixes.size());
	if (m_store_code != m_code || m_store_fixes != fixes) [[unlikely]] {
		m_store_code  = m_code;
		m_store_fixes = fixes;
		m_store.Append(CodeRecord(m_code));
	}
}

void PipelineCache::StorePipeline(const GraphicsPipelineKey& key) {
	ListPipeline(key);
	if (m_store) {
		m_store.Append(PipelineRecord(key));
	}
}

void PipelineCache::StoreLayout(uint64_t key, const ShaderTessellationInputInfo& layout) {
	ListLayout(key, layout);
	if (m_store) {
		m_store.Append(LayoutRecord(key, layout));
	}
}

void PipelineCache::ListInputs(const ModuleInputs& inputs) {
	if (m_list != nullptr && m_listed.insert(inputs.id).second) {
		Writer record;
		IoAll(record, Record::ModuleInputs);
		IoInputs(record, inputs);
		m_list->Append(std::move(record.bytes));
	}
}

void PipelineCache::ListPipeline(const GraphicsPipelineKey& key) {
	if (m_list != nullptr && m_listed.insert(GraphicsPipelineKeyHash {}(key)).second) {
		m_list->Append(PipelineRecord(key));
	}
}

void PipelineCache::ListLayout(uint64_t key, const ShaderTessellationInputInfo& layout) {
	if (m_list != nullptr && m_listed.insert(key).second) {
		m_list->Append(LayoutRecord(key, layout));
	}
}

static auto EmptyBuffers(const ShaderRecompiler::IR::ResourceSpecialization& variant) {
	return std::ranges::count_if(variant.buffers, [](const auto& buffer) {
		return buffer.zero_stride_oob || buffer.scalar_empty;
	});
}

// Compiles nothing itself: what the modules that serve several variants of the program are made of.
// None if there are too few variants, or if modules serve them already.
std::vector<PipelineCache::ModuleInputs> PipelineCache::MergeVariants(const Program&      program,
                                                                      const ModuleInputs& inputs) const {
	using Specialization = ShaderRecompiler::IR::ResourceSpecialization;
	const bool knows_buffers = ShaderRecompiler::IR::KnowsBuffers(inputs.hash);
	if (program.modules.size() < (knows_buffers ? 1u : 2u) || program.call_source != nullptr) {
		return {};
	}
	std::vector<const Specialization*> variants;
	for (const auto& module: program.modules) {
		variants.push_back(&module.specialization);
	}
	// Shapes come from the variant with the fewest empty buffers. The order does not depend on
	// that of the records, so that every start gives the same module.
	std::ranges::sort(variants, {}, [&](const Specialization* variant) {
		ShaderRecompiler::IR::Writer bytes;
		IoAll(bytes, *variant);
		return std::pair {EmptyBuffers(*variant), XXH3_64bits(bytes.bytes.data(), bytes.bytes.size())};
	});
	std::vector<ModuleInputs> merges;
	const auto                add = [&](Specialization&& merged) {
		// A module that already serves the merged variant is the merged one of an earlier start.
		const auto serves = [&](const Specialization& other) {
			return ShaderRecompiler::IR::ServesSpecialization(program.resource_plan, other, merged, nullptr);
		};
		if (std::ranges::any_of(variants, [&](const auto* variant) { return serves(*variant); }) ||
		    std::ranges::any_of(merges, serves, &ModuleInputs::specialization)) {
			return;
		}
		auto& merge          = merges.emplace_back(inputs);
		merge.id             = 0;
		merge.specialization = std::move(merged);
	};
	// Only for shaders that select textures by material: the rules for Ghost of Yotei would build
	// others anew without need, some of which take the driver minutes.
	const bool materials =
	    m_shader_list_path.filename().string().starts_with("PPSA26344") && // Named after its game.
	    std::ranges::any_of(variants, [](const Specialization* variant) {
		    return std::ranges::any_of(variant->images, [](const auto& image) {
			    return image.indirect_search_iterations != 0u &&
			           image.indirect_search_iterations != ShaderRecompiler::IR::ImageResource::EitherDimension;
		    });
	    });
	// Two variants are both compiled already; from three on, more combinations are likely.
	if (variants.size() >= 3u || knows_buffers) {
		auto merged = *variants.front();
		ShaderRecompiler::IR::MergeSpecializations(program.resource_plan, std::span(variants).subspan(1),
		                                           nullptr, merged, materials);
		add(std::move(merged));
	}
	// Of shaders that take the driver 10 s and more, those that differ only in strides become one. It
	// does the same work, unlike one with the buffers and tables that a variant leaves empty.
	constexpr uint64_t LongCompileWords = 200'000;
	if (std::ranges::any_of(program.modules, [](const ShaderModule& module) {
		    return module.spirv_words >= LongCompileWords;
	    })) {
		for (const auto* variant: variants) {
			auto merged = *variant;
			bool found  = false;
			for (const auto* other: variants) {
				found |= other != variant &&
				         ShaderRecompiler::IR::MergeStrides(program.resource_plan, *other, merged);
			}
			if (found) add(std::move(merged));
		}
	}
	return merges;
}

void PipelineCache::MergeListedModules(std::stop_token stop) {
	auto                      sources = std::exchange(m_listed_sources, {});
	std::vector<ModuleInputs> merges;
	for (auto& [key, inputs]: sources) {
		const auto found = m_program_cache.find(key);
		// RenewShader merges what another build stored.
		if (found == m_program_cache.end() || found->second.outdated) {
			continue;
		}
		std::ranges::move(MergeVariants(found->second, inputs), std::back_inserter(merges));
	}
	std::vector<std::optional<RebuiltModule>> results(merges.size());
	Common::ParallelFor(merges.size(), [&](size_t i) {
		if (!stop.stop_requested()) results[i] = RebuildModule(merges[i]);
	});
	uint32_t merged = 0;
	for (size_t i = 0; i < merges.size(); ++i) {
		if (!results[i]) {
			continue;
		}
		merges[i].id = results[i]->compiled.module.id;
		ListInputs(merges[i]);
		AddRebuilt(std::move(*results[i]));
		merged++;
	}
	m_rebuilt_now += merged;
	Log::WriteToConsoleAndLog(fmt::format("Shader list: merged variants into {} compute modules\n", merged));
	DropServedModules();
}

bool PipelineCache::IsServed(const Program& program, const ShaderModule& module) {
	return std::ranges::any_of(program.modules, [&](const ShaderModule& other) {
		return &other != &module &&
		       ShaderRecompiler::IR::ServesSpecialization(program.resource_plan, other.specialization,
		                                                  module.specialization, nullptr);
	});
}

void PipelineCache::DropServedModules() {
	uint32_t dropped = 0;
	for (auto& [key, program]: m_program_cache) {
		if (key.stage != ShaderType::Compute || program.call_source != nullptr) {
			continue;
		}
		dropped += DropServedModules(program);
	}
	Log::WriteToConsoleAndLog(
	    fmt::format("Shader cache: {} compute modules are served by others\n", dropped));
}

uint32_t PipelineCache::DropServedModules(Program& program) const {
	uint32_t dropped = 0;
	auto&    modules = program.modules;
	for (size_t i = 0; i < modules.size();) {
		if (!IsServed(program, modules[i])) {
			i++;
			continue;
		}
		m_graphics.device.destroyShaderModule(modules[i].module, nullptr);
		modules.erase(modules.begin() + static_cast<ptrdiff_t>(i));
		dropped++;
	}
	// Of several modules that serve a variant, FindModule takes the first: the one with the most empty
	// buffers does the least work.
	std::ranges::stable_sort(modules, std::greater {}, [](const ShaderModule& module) {
		return EmptyBuffers(module.specialization);
	});
	return dropped;
}

void PipelineCache::StartRenewal() {
	if (!m_store) {
		return;
	}
	auto     renewal  = std::make_unique<Renewal>();
	uint32_t unlisted = 0;
	for (auto& [key, stored]: m_stored) {
		if (!stored.outdated) {
			continue;
		}
		if (stored.listed.empty()) {
			unlisted += static_cast<uint32_t>(stored.modules.size());
			continue;
		}
		auto& shaders = key.stage == ShaderType::Compute ? renewal->compute : renewal->graphics;
		shaders.push_back({key, std::move(stored)});
	}
	if (unlisted != 0) {
		Log::WriteToConsoleAndLog(fmt::format(
		    "Shader cache: {} modules of an older build stay, the shader list lacks them\n", unlisted));
	}
	if (renewal->graphics.empty() && renewal->compute.empty()) {
		return;
	}
	renewal->writer.Open(WithSuffix(m_shader_store_path, ".new"), StoreHeader(m_graphics), 0);
	if (!renewal->writer) {
		Log::WriteToConsoleAndLog("Shader cache: cannot write the renewed shaders, the old ones stay\n");
		return;
	}
	renewal->writer.Append(CodeRecord(m_code));
	renewal->list = std::move(m_list_bytes);
	renewal->pipelines.assign(m_known_graphics.begin(), m_known_graphics.end());
	// Those of compute programs change once the game runs.
	renewal->modules = MapModules();
	std::erase_if(renewal->modules, [](const auto& entry) {
		return entry.second != nullptr && entry.second->info.stage == ShaderType::Compute;
	});
	renewal->next_save = std::chrono::steady_clock::now() + RenewalSaveInterval;
	m_renewal          = std::move(renewal);
	m_renewal->thread  = std::jthread([this, &work = *m_renewal] {
		(void)HasMemoryFor([&] { Renew(work, work.stop.get_token()); });
		work.finished = true;
	});
}

void PipelineCache::Renew(Renewal& renewal, const std::stop_token& stop) {
	const auto start = std::chrono::steady_clock::now();
	if (IsDriverCacheFull()) {
		LogDriverCacheFull();
		return;
	}
	Log::WriteToConsoleAndLog(fmt::format("Shader cache: renewing {} shaders in the background\n",
	                                      renewal.graphics.size() + renewal.compute.size()));
	// A graphics pipeline is of several shaders, so all of them are used together or none.
	std::vector<std::optional<Renewal::Result>> results(renewal.graphics.size());
	ForEachInBackground(results.size(), stop, [&](size_t i) {
		results[i] = RenewShader(renewal, renewal.graphics[i], stop);
	});
	const bool graphics = RenewGraphicsPipelines(renewal, results, stop);
	if (stop.stop_requested()) {
		return;
	}
	if (graphics) {
		const std::scoped_lock lock {renewal.mutex};
		if (renewal.stopped) return;
		for (const auto& result: results) {
			if (result) WriteResult(renewal, *result);
		}
		renewal.ready = renewal.results;
		SaveRenewal(renewal);
	} else {
		Log::WriteToConsoleAndLog(
		    "Shader cache: not every renewed graphics pipeline could be built, the old ones stay\n");
	}
	results = {};

	// Each compute shader counts for itself.
	const auto finish = [&](Renewal::Result& result) {
		bool built = true;
		for (const auto& module: result.build) {
			built = built && RenewComputePipeline(renewal, module, stop);
			ReleaseComputeModule(module);
		}
		const std::scoped_lock lock {renewal.mutex};
		if (built && !renewal.stopped) {
			WriteResult(renewal, result);
			renewal.ready = renewal.results;
		}
	};
	std::vector<std::pair<uint64_t, size_t>> large;
	ForEachInBackground(renewal.compute.size(), stop, [&](size_t i) {
		auto result = RenewShader(renewal, renewal.compute[i], stop);
		if (!result) return;
		uint64_t words = 0;
		for (const auto& module: result->build) words = std::max(words, module.spirv_words);
		if (words <= Common::CompileLimit::BackgroundWords) {
			finish(*result);
			return;
		}
		// Made again when it is its turn: that is cheap, and the results would take much memory.
		for (const auto& module: result->build) ReleaseComputeModule(module);
		const std::scoped_lock lock {renewal.mutex};
		large.emplace_back(words, i);
	});
	// One by one and the smallest first: there may never be enough memory for the largest.
	std::ranges::sort(large);
	for (const auto& [words, i]: large) {
		if (stop.stop_requested()) return;
		(void)HasMemoryFor([&, shader = i] {
			if (auto result = RenewShader(renewal, renewal.compute[shader], stop)) finish(*result);
		});
	}

	const std::scoped_lock lock {renewal.mutex};
	if (renewal.stopped || stop.stop_requested()) return;
	SaveRenewal(renewal);
	Log::WriteToConsoleAndLog(fmt::format(
	    "Shader cache: background work done in {} s, {} modules came out the same, {} are new, {} "
	    "pipelines built; the next start uses them\n",
	    std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - start).count(),
	    renewal.kept, renewal.added, renewal.built));
}

std::optional<PipelineCache::Renewal::Result>
PipelineCache::RenewShader(const Renewal& renewal, const Renewal::Shader& shader,
                           std::stop_token stop) const {
	Renewal::Result                        result;
	Program                                program;
	std::optional<ModuleInputs>            source;   // Of any variant, to merge them.
	std::unordered_map<uint64_t, uint64_t> made;     // Module by identity, 0 if there is none.
	std::unordered_set<uint64_t>           listed;   // Module ids.
	std::unordered_set<uint64_t>           ids;      // Of what was made.
	std::unordered_set<uint64_t>           replaced; // The same, and what the list calls them.
	std::unordered_set<uint64_t>           added;    // Module ids.
	std::unordered_set<uint64_t>           kept;     // Records.
	const auto                             add = [&](RebuiltModule&& rebuilt) {
		auto&      module = rebuilt.compiled.module;
		const auto id     = module.id;
		if (!ids.insert(id).second) {
			m_graphics.device.destroyShaderModule(module.module, nullptr);
			return id;
		}
		replaced.insert(id);
		if (program.modules.empty()) program.resource_plan = std::move(rebuilt.resource_plan);
		auto record =
		    Pack(ModuleRecord(rebuilt.key, program.resource_plan, module, rebuilt.compiled.spirv));
		const auto checksum = FrameOf(record).checksum;
		if (std::ranges::find(shader.stored.modules, checksum, &StoredProgram::Module::record) !=
		    shader.stored.modules.end()) {
			kept.insert(checksum);
		} else {
			added.insert(id);
			result.added.emplace_back(id, std::move(record));
		}
		program.modules.push_back(std::move(module));
		return id;
	};
	const auto release = [&] {
		for (const auto& module: program.modules) {
			m_graphics.device.destroyShaderModule(module.module, nullptr);
		}
	};
	std::vector<uint8_t> raw;
	for (const auto& [offset, size]: shader.stored.listed) {
		if (ReadFrame(std::span<const uint8_t>(renewal.list).subspan(offset, size), raw) == 0) continue;
		Reader       reader {raw};
		auto         type = Record::Module;
		ModuleInputs inputs;
		IoAll(reader, type);
		IoInputs(reader, inputs);
		UpdateSpecialization(inputs.specialization);
		std::vector<uint32_t> static_state;
		const auto            identity = InputsIdentity(inputs, static_state);
		if (!identity) continue;
		const auto listed_id     = std::exchange(inputs.id, 0);
		listed.insert(listed_id);
		const auto [id, missing] = made.try_emplace(*identity, 0);
		if (missing) {
			if (!WaitForRoom(0, stop)) break; // The check below ends it.
			if (auto rebuilt = RebuildModule(inputs)) id->second = add(std::move(*rebuilt));
			if (!source) source = std::move(inputs);
		}
		if (id->second != 0) {
			replaced.insert(listed_id);
			if (id->second != listed_id) result.renamed.emplace_back(listed_id, id->second);
		}
	}
	if (stop.stop_requested()) {
		release();
		return {};
	}
	if (shader.key.stage == ShaderType::Compute && !program.modules.empty()) {
		// As the next start would do it, but that one is not to wait for the driver. A merged module can
		// allow another merge.
		DropServedModules(program);
		for (uint32_t round = 0; round < 4u && !stop.stop_requested(); round++) {
			const auto count = ids.size();
			for (const auto& merge: MergeVariants(program, *source)) {
				if (!WaitForRoom(0, stop)) break;
				if (auto rebuilt = RebuildModule(merge)) (void)add(std::move(*rebuilt));
			}
			if (ids.size() == count) break;
			DropServedModules(program);
		}
		if (stop.stop_requested()) {
			release();
			return {};
		}
	}
	uint64_t plan_hash = 0;
	if (!program.modules.empty()) {
		const auto plan = ShaderRecompiler::IR::SaveResourcePlan(program.resource_plan);
		plan_hash       = XXH3_64bits(plan.data(), plan.size());
	}
	for (const auto& old: shader.stored.modules) {
		// What this build cannot make again is good as long as its plan is. What the list lacks was never
		// used, and must not serve in place of what is new.
		const bool good = !old.broken && !replaced.contains(old.id) &&
		                  (plan_hash == 0 || (old.plan == plan_hash && listed.contains(old.id)));
		(good || kept.contains(old.record) ? result.kept : result.dropped).push_back(old.record);
	}
	if (shader.key.stage != ShaderType::Compute) {
		release();
		return result;
	}
	for (auto& module: program.modules) {
		if (added.contains(module.id)) {
			result.build.push_back(std::move(module));
		} else {
			m_graphics.device.destroyShaderModule(module.module, nullptr);
		}
	}
	return result;
}

template <typename Create>
bool PipelineCache::BuildRenewed(Renewal& renewal, Pipeline& pipeline, const Create& create) {
	const auto failed = Common::FailedCheck([&] {
		create();
		if (g_shader_build.pretend_refused) [[unlikely]] EXIT("refused by a test\n");
	});
	DestroyPipeline(pipeline);
	if (failed) {
		Log::WriteToConsoleAndLog("Shader cache: the driver failed to build a renewed pipeline\n");
		return false;
	}
	const std::scoped_lock lock {renewal.mutex};
	if (renewal.stopped) {
		return true;
	}
	renewal.built++;
	const auto now = std::chrono::steady_clock::now();
	if (now >= renewal.next_save) SaveRenewal(renewal);
	if (now >= renewal.next_size_check) {
		renewal.next_size_check = now + std::chrono::seconds {10};
		if (IsDriverCacheFull() && renewal.stop.request_stop()) {
			LogDriverCacheFull();
			if (renewal.ready != 0) SaveRenewal(renewal);
		}
	}
	return true;
}

bool PipelineCache::RenewGraphicsPipelines(Renewal&                                           renewal,
                                           const std::vector<std::optional<Renewal::Result>>& results,
                                           const std::stop_token&                             stop) {
	std::unordered_map<uint64_t, const Renewal::Record*> added;
	std::unordered_map<uint64_t, uint64_t>               renamed;
	for (const auto& result: results) {
		if (!result) continue; // Stays as it is.
		for (const auto& [id, record]: result->added) added.emplace(id, &record);
		renamed.insert(result->renamed.begin(), result->renamed.end());
	}
	if (added.empty()) {
		return true;
	}
	std::mutex         large;
	std::atomic_size_t missing = 0; // Pipelines the next start would need and not find.
	ForEachInBackground(renewal.pipelines.size(), stop, [&](size_t i) {
		const auto& key     = renewal.pipelines[i];
		auto        ids     = key.stage_ids;
		bool        changed = false;
		for (auto& id: ids) {
			if (const auto found = renamed.find(id); found != renamed.end()) id = found->second;
			changed |= added.contains(id);
		}
		if (!changed) return;
		missing++;
		std::array<ShaderModule, 4>        loaded;
		std::array<const ShaderModule*, 4> stages {};
		uint64_t                           words    = 0;
		bool                               complete = true;
		bool                               failed   = false;
		for (size_t stage = 0; stage < stages.size(); stage++) {
			if (const auto record = added.find(ids[stage]); record != added.end()) {
				std::vector<uint8_t>  raw, plan;
				std::vector<uint32_t> spirv;
				ProgramKey            program;
				(void)ReadFrame(*record->second, raw);
				Reader reader {raw};
				auto   type = Record::Module;
				IoAll(reader, type);
				(void)ReadModule(reader, program, plan, loaded[stage], spirv);
				// Without its module the pipeline fails below, which keeps the old ones.
				failed |= Common::FailedCheck([&] {
					          loaded[stage].module = CompileSPV(spirv, m_graphics.device);
				          }).has_value();
				stages[stage] = &loaded[stage];
			} else if (const auto used = renewal.modules.find(ids[stage]); used != renewal.modules.end()) {
				stages[stage] = used->second; // Null for an absent stage.
				if (stages[stage] != nullptr && stages[stage]->module == nullptr) {
					{
						const std::shared_lock lock {m_readers}; // For ShaderModule::listed.
						loaded[stage] = *stages[stage];
					}
					bool restored = false;
					if (Common::FailedCheck([&] { restored = RestoreModule(loaded[stage]); }) || !restored) {
						failed = true;
					}
					stages[stage] = &loaded[stage];
				}
			} else {
				complete = false; // The next start cannot use this pipeline either.
			}
			if (stages[stage] != nullptr) words += stages[stage]->spirv_words;
		}
		if (!complete) {
			missing--;
		} else if (!failed) {
			std::unique_lock one {large, std::defer_lock};
			if (words > Common::CompileLimit::BackgroundWords) one.lock();
			if (WaitForRoom(words, stop)) {
				Pipeline pipeline;
				const Common::CompileLimit::InBackground running {words};
				if (BuildRenewed(renewal, pipeline, [&] {
					    CreatePipelineLayouts(m_graphics, pipeline, stages);
					    CreatePipelineInternal(m_graphics, pipeline, key, stages, m_driver_cache);
				    })) {
					missing--;
				}
			}
		}
		for (const auto& module: loaded) {
			m_graphics.device.destroyShaderModule(module.module, nullptr);
		}
	});
	return missing == 0 && !stop.stop_requested();
}

bool PipelineCache::RenewComputePipeline(Renewal& renewal, const ShaderModule& module,
                                         const std::stop_token& stop) {
	if (!WaitForRoom(module.spirv_words, stop)) {
		return false;
	}
	Pipeline                                 pipeline;
	const Common::CompileLimit::InBackground running {module.spirv_words};
	return BuildRenewed(renewal, pipeline, [&] {
		const auto* stage = &module;
		CreatePipelineLayouts(m_graphics, pipeline, {&stage, 1});
		CreatePipelineInternal(m_graphics, pipeline, module, m_driver_cache);
	});
}

bool PipelineCache::WaitForRoom(uint64_t words, const std::stop_token& stop) {
	const auto needed = Common::CompileLimit::KeepFreeInBackground +
	                    Common::CompileLimit::BackgroundBytes(words);
	while (!stop.stop_requested()) {
		if (!IsCompilingLive() && Common::FreeMemoryBytes() >= needed) {
			return true;
		}
		std::this_thread::sleep_for(std::chrono::milliseconds {200});
	}
	return false;
}

void PipelineCache::WriteResult(Renewal& renewal, const Renewal::Result& result) {
	if (renewal.stopped) {
		return;
	}
	std::vector<uint64_t> added;
	for (const auto& [id, record]: result.added) {
		added.push_back(FrameOf(record).checksum);
		renewal.writer.AppendPacked(Renewal::Record(record));
	}
	Writer record;
	IoAll(record, Record::Renewed, result.kept, result.dropped, added);
	renewal.writer.Append(std::move(record.bytes));
	renewal.results++;
	renewal.kept += static_cast<uint32_t>(result.kept.size());
	renewal.added += static_cast<uint32_t>(added.size());
}

// The next start must find the pipelines in the driver cache's file, so that one is written first.
void PipelineCache::SaveRenewal(Renewal& renewal) {
	renewal.next_save = std::chrono::steady_clock::now() + RenewalSaveInterval;
	Writer ready;
	IoAll(ready, Record::Ready, renewal.ready);
	if (renewal.built == renewal.saved || m_driver_cache == nullptr) {
		renewal.writer.Append(std::move(ready.bytes));
		return;
	}
	m_store.Post([this, &renewal, built = renewal.built, ready = std::move(ready.bytes)]() mutable {
		if (WriteDriverCache()) {
			const std::scoped_lock lock {renewal.mutex};
			renewal.saved = built;
			renewal.writer.Append(std::move(ready));
		}
	});
}

PipelineCache::ModuleMap PipelineCache::MapModules() const {
	ModuleMap modules {{0, nullptr}};
	for (const auto& program: m_program_cache | std::views::values) {
		for (const auto& module: program.modules) {
			modules.emplace(module.id, &module);
		}
	}
	return modules;
}

std::optional<std::array<const ShaderModule*, 4>>
PipelineCache::FindStages(const GraphicsPipelineKey& key, const ModuleMap& modules) {
	std::array<const ShaderModule*, 4> stages {};
	for (size_t i = 0; i < stages.size(); i++) {
		const auto found = modules.find(key.stage_ids[i]);
		if (found == modules.end()) {
			return {};
		}
		stages[i] = found->second;
	}
	return stages;
}

void PipelineCache::ReadUses(const std::filesystem::path& path) {
	const auto words = ReadWords(path);
	m_uses.sessions.clear();
	m_uses.baked = false;
	if (words.empty() || words[0] != UsesFormat) {
		return;
	}
	for (const auto word: std::span(words).subspan(1)) {
		if (word == BakedMark) {
			m_uses.baked = true;
		} else if (word == SessionMark || m_uses.sessions.empty()) {
			m_uses.sessions.emplace_back();
		} else {
			m_uses.sessions.back().push_back(word);
		}
	}
	std::erase_if(m_uses.sessions, [](const auto& session) { return session.empty(); });
	const auto old = m_uses.sessions.size() - std::min(m_uses.sessions.size(), UsedPipelines::Sessions);
	m_uses.sessions.erase(m_uses.sessions.begin(), m_uses.sessions.begin() + static_cast<ptrdiff_t>(old));
}

uint64_t PipelineCache::ShadersId(const std::array<uint64_t, 4>& shaders) {
	return XXH3_64bits(shaders.data(), sizeof(shaders));
}

void PipelineCache::ReadAwaited(const std::filesystem::path& path) {
	m_store.Flush(); // Its jobs may still add to them.
	m_awaited.clear();
	const auto words = ReadWords(path);
	if (!PrefersAwaited() || words.empty() || words[0] != AwaitedFormat) {
		return;
	}
	const auto ids = std::span(words).subspan(1);
	const auto kept = ids.last(std::min(ids.size(), MaxAwaited));
	m_awaited.assign(kept.begin(), kept.end());
}

void PipelineCache::NoteStall(const Pipeline& pipeline, uint64_t ns) {
	std::string shaders;
	for (const auto hash: pipeline.shaders) {
		if (hash != 0) shaders += fmt::format(" 0x{:016x}", hash);
	}
	Log::WriteToConsoleAndLog(fmt::format(
	    "Shader stall: the game was paused while {:.0f} ms were waited for a pipeline of {} words that {}, "
	    "shaders{}\n",
	    static_cast<double>(ns) / 1e6, pipeline.words,
	    pipeline.loading ? "the driver cache lacked" : "was new", shaders));
	if (m_shader_store_path.empty() || !PrefersAwaited()) {
		return;
	}
	m_store.Post([this, id = ShadersId(pipeline.shaders)] {
		// To the end, so that the oldest go first.
		const bool known = std::erase(m_awaited, id) != 0;
		m_awaited.push_back(id);
		if (known) return; // The file has it; the order there is not worth a write.
		if (m_awaited.size() > MaxAwaited) m_awaited.erase(m_awaited.begin());
		std::vector<uint64_t> words {AwaitedFormat};
		words.insert(words.end(), m_awaited.begin(), m_awaited.end());
		(void)WriteWords(WithSuffix(m_shader_store_path, ".awaited"), words);
	});
}

void PipelineCache::NoteBaked() {
	if (!m_uses.file.IsInvalid()) m_uses.file.Write(&BakedMark, sizeof(BakedMark));
}

void PipelineCache::WriteUses(const std::filesystem::path& path) {
	std::vector<uint64_t> words {UsesFormat};
	if (m_uses.baked) words.push_back(BakedMark);
	for (const auto& session: m_uses.sessions) {
		words.push_back(SessionMark);
		words.insert(words.end(), session.begin(), session.end());
	}
	words.push_back(SessionMark); // Of this session.
	m_uses.file.Close();
	if (!WriteWords(path, words)) {
		std::error_code error;
		std::filesystem::remove(path, error); // It could say that everything is baked.
	} else if (m_uses.file.Open(path, Common::File::Mode::ReadWrite)) {
		m_uses.file.Seek(words.size() * sizeof(uint64_t));
	}
}

std::vector<const GraphicsPipelineKey*> PipelineCache::LoadShaderManifest(
    const std::filesystem::path& manifest_path, std::stop_token stop) {
	if (manifest_path.empty() || !Common::File::IsFileExisting(manifest_path)) {
		return {};
	}
	const auto start = std::chrono::steady_clock::now();
	const auto name  = Common::PathToString(manifest_path);
	std::vector<uint8_t> bytes;
	if (!ReadBytes(manifest_path, bytes)) {
		Log::WriteToConsoleAndLog(fmt::format("Shader manifest: cannot read {}\n", name));
		return {};
	}
	if (bytes.size() < kShaderManifestHeaderSize ||
	    !std::ranges::equal(std::span(bytes).first(kShaderManifestMagic.size()),
	                        kShaderManifestMagic)) {
		Log::WriteToConsoleAndLog(fmt::format("Shader manifest: invalid header in {}\n", name));
		return {};
	}
	uint32_t version = 0;
	std::memcpy(&version, bytes.data() + kShaderManifestMagic.size(), sizeof(version));
	if (version != kShaderManifestVersion) {
		Log::WriteToConsoleAndLog(fmt::format(
		    "Shader manifest: unsupported version {} in {}\n", version, name));
		return {};
	}

	std::unordered_map<std::string, std::optional<std::vector<uint8_t>>> file_cache;
	const auto load_game_file = [&](const std::string& rel_path) -> const std::vector<uint8_t>* {
		if (const auto it = file_cache.find(rel_path); it != file_cache.end()) {
			return it->second ? &*it->second : nullptr;
		}
		if (!IsSafeRelPath(rel_path)) {
			file_cache.emplace(rel_path, std::nullopt);
			return nullptr;
		}
		const auto resolved = Loader::SystemContentResolveGameFile(rel_path);
		if (resolved.empty() || !Common::File::IsFileExisting(resolved)) {
			file_cache.emplace(rel_path, std::nullopt);
			return nullptr;
		}
		std::vector<uint8_t> data;
		if (!ReadBytes(resolved, data) || data.empty()) {
			file_cache.emplace(rel_path, std::nullopt);
			return nullptr;
		}
		auto [inserted, _] = file_cache.emplace(rel_path, std::move(data));
		return &*inserted->second;
	};
	const auto resolve_slice = [&](const std::string& rel_path, uint64_t offset, uint32_t byte_len,
	                               uint64_t expected_hash, std::vector<uint32_t>& out) -> bool {
		if (byte_len == 0 || (byte_len % sizeof(uint32_t)) != 0) {
			return false;
		}
		const auto* file = load_game_file(rel_path);
		if (file == nullptr || offset > file->size() || byte_len > file->size() - offset) {
			return false;
		}
		const uint8_t* ptr = file->data() + offset;
		if (XXH3_64bits(ptr, byte_len) != expected_hash) {
			return false;
		}
		out.resize(byte_len / sizeof(uint32_t));
		std::memcpy(out.data(), ptr, byte_len);
		return true;
	};

	const auto                              loaded = MapModules();
	std::vector<ModuleInputs>               missing;
	std::vector<GraphicsPipelineKey>        listed_keys;
	std::vector<const GraphicsPipelineKey*> pipelines;
	std::unordered_map<uint64_t, uint64_t>  identities;
	std::unordered_map<uint64_t, uint64_t>  current;
	std::unordered_set<uint64_t>            building;
	std::unordered_set<uint64_t>            current_ids;
	uint32_t found = 0, cached = 0, skipped = 0;

	auto                 records = std::span<const uint8_t>(bytes).subspan(kShaderManifestHeaderSize);
	std::vector<uint8_t> raw;
	while (const auto size = ReadFrame(records, raw)) {
		if (stop.stop_requested()) {
			return pipelines;
		}
		records = records.subspan(size);
		found++;
		Reader     reader {raw};
		auto       type     = ManifestRecord::ModuleRef;
		const auto complete = [&] { return reader.ok && reader.bytes.empty(); };
		IoAll(reader, type);
		switch (type) {
			case ManifestRecord::ModuleRef: {
				std::string  rel_path, back_rel_path;
				uint64_t     file_offset = 0, code_hash = 0;
				uint32_t     code_bytes = 0;
				uint64_t     back_offset = 0, back_hash = 0;
				uint32_t     back_bytes = 0;
				ModuleInputs inputs;
				IoAll(reader, rel_path, file_offset, code_bytes, code_hash, back_rel_path,
				      back_offset, back_bytes, back_hash);
				IoInputsMeta(reader, inputs);
				if (!complete()) {
					skipped++;
					break;
				}
				UpdateSpecialization(inputs.specialization);
				ProgramKey key {.stage           = inputs.stage,
				                .hash            = inputs.hash,
				                .user_data_count = inputs.user_data_count};
				const auto identity = InputsIdentity(inputs, key.static_state);
				if (!identity) {
					skipped++;
					break;
				}
				if (loaded.contains(inputs.id)) {
					identities.emplace(inputs.id, *identity);
					current.insert_or_assign(*identity, inputs.id);
					current_ids.insert(inputs.id);
					cached++;
					break;
				}
				if (current.contains(*identity) || building.contains(*identity)) {
					identities.emplace(inputs.id, *identity);
					cached++;
					break;
				}
				if (!resolve_slice(rel_path, file_offset, code_bytes, code_hash, inputs.code)) {
					skipped++;
					break;
				}
				if (back_bytes > 0 && !resolve_slice(back_rel_path, back_offset, back_bytes,
				                                     back_hash, inputs.back_code)) {
					skipped++;
					break;
				}
				identities.emplace(inputs.id, *identity);
				building.insert(*identity);
				missing.push_back(std::move(inputs));
				break;
			}
			case ManifestRecord::GraphicsPipeline: {
				GraphicsPipelineKey key;
				reader.Raw(&key, sizeof(key));
				if (!complete() || key.rendering.color_count > RENDER_COLOR_ATTACHMENTS_MAX ||
				    key.vertex_input.binding_count > ShaderVertexInputInfo::RES_MAX ||
				    key.vertex_input.attribute_count > ShaderVertexInputInfo::RES_MAX) {
					skipped++;
					break;
				}
				listed_keys.push_back(key);
				break;
			}
			case ManifestRecord::TessellationLayout: {
				uint64_t                    key = 0;
				ShaderTessellationInputInfo layout;
				IoAll(reader, key, layout);
				if (!complete()) {
					skipped++;
					break;
				}
				cached++;
				if (m_tess_layouts.try_emplace(key, TessLayoutEntry {layout, false}).second) {
					StoreLayout(key, layout);
				}
				break;
			}
			default: skipped++; break;
		}
	}

	uint32_t rebuilt = 0;
	if (!missing.empty()) {
		SetShaderWarmUpPhase(ShaderWarmUpPhase::RebuildingShaders);
		SetShaderWarmUpPipelineCounts(0, static_cast<uint32_t>(missing.size()));
		std::vector<std::optional<RebuiltModule>> results(missing.size());
		Common::ParallelFor(missing.size(), [&](size_t i) {
			if (stop.stop_requested()) {
				return;
			}
			auto inputs = missing[i];
			inputs.id   = 0;
			results[i]  = RebuildModule(std::move(inputs));
			IncrementShaderWarmUpPipelinesDone();
		});
		std::unordered_set<uint64_t> added;
		for (size_t i = 0; i < results.size(); ++i) {
			auto& result = results[i];
			if (!result) {
				skipped++;
				continue;
			}
			rebuilt++;
			const auto id     = result->compiled.module.id;
			const auto old_id = missing[i].id;
			current.insert_or_assign(identities.at(old_id), id);
			current_ids.insert(id);
			if (loaded.contains(id) || !added.insert(id).second) {
				m_graphics.device.destroyShaderModule(result->compiled.module.module, nullptr);
				continue;
			}
			AddRebuilt(std::move(*result));
			m_rebuilt_now++;
		}
	}

	for (auto& key: listed_keys) {
		bool changed = false;
		bool ok      = true;
		for (auto& id: key.stage_ids) {
			if (id == 0) {
				continue;
			}
			if (loaded.contains(id)) {
				continue;
			}
			const auto identity = identities.find(id);
			if (identity == identities.end()) {
				ok = false;
				break;
			}
			const auto module = current.find(identity->second);
			if (module == current.end()) {
				ok = false;
				break;
			}
			changed |= module->second != id;
			id = module->second;
		}
		if (!ok) {
			skipped++;
			continue;
		}
		if (m_names_motion_target) key.NameMotionTarget();
		const auto [entry, inserted] = m_known_graphics.insert(key);
		if (inserted) {
			pipelines.push_back(&*entry);
			if (changed) {
				StorePipeline(*entry);
			}
		} else {
			cached++;
		}
	}

	Log::WriteToConsoleAndLog(fmt::format(
	    "Shader manifest: {} records in {}, {} already cached, {} shaders rebuilt, {} skipped, {} "
	    "pipelines to build, {} ms{}\n",
	    found, name, cached, rebuilt, skipped, pipelines.size(),
	    std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() -
	                                                          start)
	        .count(),
	    stop.stop_requested() ? " (cancelled)" : ""));
	return pipelines;
}

ShaderManifestExportStats ExportShaderManifest(
    const std::filesystem::path& shader_list_path,
    const std::filesystem::path& game_root,
    const std::filesystem::path& update_root,
    const std::filesystem::path& out_manifest_path,
    std::span<const std::string> candidate_rel_paths) {
	ShaderManifestExportStats stats;
	if (shader_list_path.empty() || !Common::File::IsFileExisting(shader_list_path) ||
	    out_manifest_path.empty()) {
		return stats;
	}
	std::vector<uint8_t> bytes;
	if (!ReadBytes(shader_list_path, bytes)) {
		return stats;
	}

	struct ListedModule {
		PipelineCache::ModuleInputs inputs;
		size_t                      code_target = std::numeric_limits<size_t>::max();
		size_t                      back_target = std::numeric_limits<size_t>::max();
	};
	struct SliceTarget {
		const uint8_t*   ptr  = nullptr;
		size_t           size = 0;
		uint64_t         hash = 0;
		ManifestSliceLoc loc;
	};
	struct SliceKey {
		size_t   size = 0;
		uint64_t hash = 0;
		bool     operator==(const SliceKey& other) const = default;
	};
	struct SliceKeyHash {
		size_t operator()(const SliceKey& k) const {
			return k.hash ^ (k.size * 0x9e3779b97f4a7c15ull);
		}
	};

	std::vector<ListedModule>                                           modules;
	std::unordered_set<uint64_t>                                        seen_ids;
	std::vector<GraphicsPipelineKey>                                    pipelines;
	std::vector<std::pair<uint64_t, ShaderTessellationInputInfo>>       layouts;
	std::unordered_map<SliceKey, size_t, SliceKeyHash>                  target_index;
	std::vector<SliceTarget>                                            targets;

	const auto add_target = [&](const std::vector<uint32_t>& words) -> size_t {
		if (words.empty()) {
			return std::numeric_limits<size_t>::max();
		}
		const size_t   size = words.size() * sizeof(uint32_t);
		const uint8_t* ptr  = reinterpret_cast<const uint8_t*>(words.data());
		const uint64_t hash = XXH3_64bits(ptr, size);
		const SliceKey key {.size = size, .hash = hash};
		if (const auto it = target_index.find(key); it != target_index.end()) {
			return it->second;
		}
		const size_t idx = targets.size();
		targets.push_back({.ptr = ptr, .size = size, .hash = hash});
		target_index.emplace(key, idx);
		return idx;
	};

	auto                 records = std::span<const uint8_t>(bytes);
	std::vector<uint8_t> raw;
	while (const auto size = ReadFrame(records, raw)) {
		records = records.subspan(size);
		Reader     reader {raw};
		auto       type     = Record::Module;
		const auto complete = [&] { return reader.ok && reader.bytes.empty(); };
		IoAll(reader, type);
		switch (type) {
			case Record::ModuleInputs: {
				PipelineCache::ModuleInputs inputs;
				IoInputs(reader, inputs);
				if (!complete() || !seen_ids.insert(inputs.id).second) {
					break;
				}
				modules.push_back({.inputs = std::move(inputs)});
				break;
			}
			case Record::GraphicsPipeline: {
				GraphicsPipelineKey key;
				reader.Raw(&key, sizeof(key));
				if (!complete() || key.rendering.color_count > RENDER_COLOR_ATTACHMENTS_MAX ||
				    key.vertex_input.binding_count > ShaderVertexInputInfo::RES_MAX ||
				    key.vertex_input.attribute_count > ShaderVertexInputInfo::RES_MAX) {
					break;
				}
				pipelines.push_back(key);
				break;
			}
			case Record::TessellationLayout: {
				uint64_t                    key = 0;
				ShaderTessellationInputInfo layout;
				IoAll(reader, key, layout);
				if (!complete()) {
					break;
				}
				layouts.emplace_back(key, layout);
				break;
			}
			default: break;
		}
	}

	for (auto& module: modules) {
		module.code_target = add_target(module.inputs.code);
		module.back_target = add_target(module.inputs.back_code);
	}

	constexpr size_t                                  kPrefixLen = 16;
	std::unordered_map<uint64_t, std::vector<size_t>> by_prefix;
	std::vector<size_t>                               short_targets;
	for (size_t i = 0; i < targets.size(); ++i) {
		if (targets[i].size >= kPrefixLen) {
			const auto prefix_hash = XXH3_64bits(targets[i].ptr, kPrefixLen);
			by_prefix[prefix_hash].push_back(i);
		} else {
			short_targets.push_back(i);
		}
	}

	static const std::array<std::string, 1> kDefaultCandidates = {"cache_ps5/all_shaders.xpps"};
	const std::span<const std::string> candidates =
	    candidate_rel_paths.empty() ? std::span<const std::string>(kDefaultCandidates)
	                                : candidate_rel_paths;

	for (const auto& rel_path: candidates) {
		if (!IsSafeRelPath(rel_path)) {
			continue;
		}
		const auto resolved = Common::File::PreferUpdate(update_root, game_root, rel_path);
		if (resolved.empty() || !Common::File::IsFileExisting(resolved)) {
			continue;
		}
		std::vector<uint8_t> data;
		if (!ReadBytes(resolved, data) || data.empty()) {
			continue;
		}
		if (!by_prefix.empty() && data.size() >= kPrefixLen) {
			for (size_t off = 0; off + kPrefixLen <= data.size(); off += sizeof(uint32_t)) {
				const auto prefix_hash = XXH3_64bits(data.data() + off, kPrefixLen);
				const auto it          = by_prefix.find(prefix_hash);
				if (it == by_prefix.end()) {
					continue;
				}
				for (const size_t idx: it->second) {
					auto& target = targets[idx];
					if (target.loc.matched || off + target.size > data.size()) {
						continue;
					}
					if (std::memcmp(data.data() + off, target.ptr, target.size) == 0) {
						target.loc = {
						    .rel_path    = rel_path,
						    .file_offset = off,
						    .byte_len    = static_cast<uint32_t>(target.size),
						    .hash        = target.hash,
						    .matched     = true,
						};
					}
				}
			}
		}
		for (const size_t idx: short_targets) {
			auto& target = targets[idx];
			if (target.loc.matched || target.size > data.size()) {
				continue;
			}
			for (size_t off = 0; off + target.size <= data.size(); off += sizeof(uint32_t)) {
				if (std::memcmp(data.data() + off, target.ptr, target.size) == 0) {
					target.loc = {
					    .rel_path    = rel_path,
					    .file_offset = off,
					    .byte_len    = static_cast<uint32_t>(target.size),
					    .hash        = target.hash,
					    .matched     = true,
					};
					break;
				}
			}
		}
	}

	if (const auto parent = out_manifest_path.parent_path(); !parent.empty()) {
		Common::File::CreateDirectories(parent);
	}
	const auto   temp_path = WithSuffix(out_manifest_path, ".tmp");
	Common::File out;
	if (!out.Create(temp_path)) {
		return stats;
	}
	bool       complete = true;
	const auto write    = [&](std::span<const uint8_t> chunk) {
		uint32_t written = 0;
		out.Write(chunk.data(), static_cast<uint32_t>(chunk.size()), &written);
		complete = complete && written == chunk.size();
	};
	write(kShaderManifestMagic);
	write(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(&kShaderManifestVersion),
	                                 sizeof(kShaderManifestVersion)));

	std::unordered_set<uint64_t> matched_ids;
	stats.modules_total = static_cast<uint32_t>(modules.size());
	for (const auto& module: modules) {
		const bool has_code =
		    module.code_target < targets.size() && targets[module.code_target].loc.matched;
		const bool has_back = module.back_target == std::numeric_limits<size_t>::max() ||
		                      targets[module.back_target].loc.matched;
		if (!has_code || !has_back) {
			stats.modules_unmatched++;
			continue;
		}
		const auto& code_loc = targets[module.code_target].loc;
		static const ManifestSliceLoc kEmptyLoc {};
		const auto& back_loc = module.back_target == std::numeric_limits<size_t>::max()
		                           ? kEmptyLoc
		                           : targets[module.back_target].loc;
		Writer record;
		IoAll(record, ManifestRecord::ModuleRef, code_loc.rel_path, code_loc.file_offset,
		      code_loc.byte_len, code_loc.hash, back_loc.rel_path, back_loc.file_offset,
		      back_loc.byte_len, back_loc.hash);
		IoInputsMeta(record, module.inputs);
		write(Pack(record.bytes));
		matched_ids.insert(module.inputs.id);
		stats.modules_matched++;
	}

	for (const auto& [key, layout]: layouts) {
		Writer record;
		IoAll(record, ManifestRecord::TessellationLayout, key, layout);
		write(Pack(record.bytes));
		stats.layouts_exported++;
	}

	for (const auto& key: pipelines) {
		const bool all_matched = std::ranges::all_of(key.stage_ids, [&](uint64_t id) {
			return id == 0 || matched_ids.contains(id);
		});
		if (!all_matched) {
			continue;
		}
		Writer record;
		IoAll(record, ManifestRecord::GraphicsPipeline);
		record.Raw(&key, sizeof(key));
		write(Pack(record.bytes));
		stats.pipelines_exported++;
	}

	complete = out.Flush() && complete;
	out.Close();
	std::error_code error;
	if (complete) {
		std::filesystem::rename(temp_path, out_manifest_path, error);
	}
	if (!complete || error) {
		std::filesystem::remove(temp_path, error);
		return stats;
	}
	stats.ok = true;
	return stats;
}

} // namespace Libs::Graphics
