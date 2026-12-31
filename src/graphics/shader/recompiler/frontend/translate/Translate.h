#pragma once

#include "graphics/shader/recompiler/frontend/cfg/ShaderCFG.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <cstdint>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::Frontend {

struct EmbeddedFetchLoad {
	uint32_t              pc         = 0;
	int                   attrib_id  = -1;
	uint32_t              components = 0;
};

struct EmbeddedFetchPlan {
	std::vector<EmbeddedFetchLoad> loads;
	int32_t                        vertex_offset_sgpr   = -1;
	int32_t                        instance_offset_sgpr = -1;
};

struct TranslateOptions {
	ShaderType                    stage               = ShaderType::Unknown;
	uint32_t                      wave_size           = 64;
	uint64_t                      shader_hash         = 0;
	uint32_t                      user_data_base      = 0;
	uint32_t                      user_data_count     = 64;
	ShaderStageInputInfo          input_info;
	const EmbeddedFetchPlan*      embedded_fetch = nullptr;
	bool                          native_f16     = false; // HalfPk opcodes for f16 maths.
};

// The passes of the game's radix sorts that move the keys. Each byte of their DS_ADD_RTN_U32 counters
// belongs to one wave and starts at zero, and what a lane gets back is its place among the equal digits of
// its wave. The sort is only stable, as each pass needs it, because the console's shared memory serves the
// lanes in ascending order. Vulkan leaves that order open. Keys out of order give trees with nodes that are
// their own ancestors, see CutsParentWalks.
constexpr bool RanksLanesInOrder(uint64_t shader_hash) {
	return shader_hash == 0xe3b01d60469434edull || shader_hash == 0xf2b8714061a64874ull;
}

// Shaders for those trees that go from every node up to the root. A node that is its own ancestor keeps
// the card in the loop until the device is lost, so walks end after as many steps as there are nodes.
constexpr bool CutsParentWalks(uint64_t shader_hash) {
	return shader_hash == 0xcbe672c242463bc8ull || shader_hash == 0xf0e29b98215b1f52ull ||
	       shader_hash == 0xd43528010570ce1bull;
}

// Where the shaders that rotate the nodes of one level of those trees read how many nodes are in their list.
// A lane below that number takes a node from the list, and the others are done. NVIDIA's RTX 50 cards run
// the others too, on the node of their own that they still hold. It is on the wrong level, and can become
// its own ancestor. So from here on they hold UnlistedNode.
constexpr uint32_t ListedNodesPc(uint64_t shader_hash) {
	switch (shader_hash) {
		case 0xcbe672c242463bc8ull: return 264;
		case 0xf0e29b98215b1f52ull: return 528;
		default: return UINT32_MAX;
	}
}

// Past the end of every buffer of nodes, also times their 64 bytes. It reads as a node without children,
// for which the shaders only store one word at the same index, and that is dropped.
constexpr uint32_t UnlistedNode = 0x00ffffff;

IR::Program TranslateProgram(const Decoder::Program& decoded, const CFG::Graph& cfg,
                             const TranslateOptions& options);

} // namespace Libs::Graphics::ShaderRecompiler::Frontend
