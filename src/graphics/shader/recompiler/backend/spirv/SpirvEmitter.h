#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SPIRVEMITTER_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SPIRVEMITTER_H_

#include "common/common.h"
#include "common/stringUtils.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <string>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::Spirv {

// Host device capabilities and user options that change the emitted SPIR-V. Built once per device.
struct Profile {
	bool maintenance8         = false; // Dynamic texel offsets on image samples.
	bool native_float_min_max = false; // NMin/NMax give the guest's NaN and signed-zero results.
	// OpReadClockKHR Device tick in picoseconds; 0 without shaderDeviceClock.
	uint32_t device_clock_period_ps = 0;
	// Storage buffer elements past the descriptor range, to the byte, read zero and drop writes.
	bool robust_buffer_access = false;
	// 8 and 8_8 sRGB textures sample through sRGB views; without one the shader decodes them.
	bool r8_srgb_views   = false;
	bool r8g8_srgb_views = false;
	// Native float ops: NaN, signed-zero and denormal results may differ from the guest.
	bool relaxed_float = false;
	// f32 arithmetic and compares flush denormals by themselves, except in modules with f64.
	bool flushes_f32_denorms = false;
	// f16 add, multiply, FMA, min and max run as f16vec2 (shaderFloat16 and its rounding mode).
	bool native_f16 = false;
	// Ray queries: recognized traversal loops trace the dispatch's host TLAS.
	bool ray_query = false;
	// Vulkan memory model with device scope: loads can name who must see a store.
	bool vulkan_memory_model = false;

	bool operator==(const Profile& other) const = default;
};

inline constexpr Profile DefaultProfile {};

// Whether compute shaders with 64-lane waves may run each half as a subgroup of 32. KYTY_WAVE32_CS=0
// keeps both halves in one thread; the shader store has a file for each setting.
bool SplitsWaves();
// What keeps the halves of a compute shader's waves from running as subgroups of their own, or nothing if they
// do. Of a program that is ready to be emitted.
std::string WhyWholeWaves(const IR::Program& program, const ShaderWorkgroupInputInfo* workgroup);
// Whether f16 maths may run in f16. KYTY_NATIVE_F16=0 keeps it in f32, with its own store file too.
bool AllowsNativeF16();

// These place particles on a mesh. Their EXEC at entry is (srt[1] + id < srt[0]) && (id < srt[2]) and
// never grows; then every lane walks the mesh's triangles four times to find its own.
constexpr bool PlacesMeshParticles(uint64_t shader_hash) {
	return shader_hash == 0x9ef8d7490c3c2086ull || shader_hash == 0x2c38c3b24c35f102ull ||
	       shader_hash == 0xc5423e10d3225ce2ull || shader_hash == 0x3c1ecbf1eaf43cf7ull;
}

// How often a shader walks the triangles of a mesh as above, or 0 for all others.
constexpr uint32_t MeshWalkCount(uint64_t shader_hash) {
	// Of 02.002.000. Not in PlacesMeshParticles: where their srt words lie was not checked.
	switch (shader_hash) {
		case 0x85345fc443c5178full:
		case 0x73b6a2fc1ccbbf27ull:
		case 0x1644eb398013a14eull:
		case 0x88ed2a5653800e9cull: return 4u;
		case 0xd7587a2c21acb403ull:
		case 0xfabe2a67e496929aull:
		case 0xa893be6e5bb32506ull:
		case 0x503a70b8f33a55bbull:
		case 0xe61c8f3963243550ull:
		case 0x3abc17d816d88696ull:
		case 0x44da548ff7af7310ull:
		case 0x4d48fdfdfeff638full: return 5u;
		default: return PlacesMeshParticles(shader_hash) ? 4u : 0u;
	}
}

// Resets and writes backend IDs and descriptor indices; do not emit the same program concurrently.
std::vector<uint32_t> EmitProgram(IR::Program& program, ShaderStageInputInfo input_info,
                                  IR::PushData::Window push_data       = {},
                                  const Profile&       profile         = DefaultProfile,
                                  bool                 emit_debug_info = false);

} // namespace Libs::Graphics::ShaderRecompiler::Spirv

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SPIRVEMITTER_H_ */
