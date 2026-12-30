#pragma once

#include "graphics/shader/recompiler/ir/Block.h"

#include <cstdint>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::IR {

struct Program;

// Whether every lane ends with the same values and writes however the lanes of a wave are grouped.
// Expects a program without operations between lanes other than branch votes. A vote is fine if all
// lanes agree on it, or if a lane that votes no gets nothing out of the code the vote runs: it writes
// nothing there and arrives at the skip target with the values it would have had by skipping.
bool LanesIgnoreGrouping(const BlockList& blocks);

// Whether threads that part in a loop are sure to go on together after it: the device has
// VK_KHR_shader_maximal_reconvergence. Set once, before the first shader is compiled.
inline bool g_threads_reconverge = false;

// Of 02.002.000: skinning, which serves one piece of a mesh per round. Only a gate, SplitPieceLoops
// judges each loop by its shape; without the gate more shaders would get other SPIR-V.
constexpr bool SplitsPieceLoops(uint64_t shader_hash) {
	switch (shader_hash) {
		case 0x3cfd6dedf0856e00ull:
		case 0xb308d10b60a20d6aull:
		case 0x0c90949edd154e7bull:
		case 0x34039394b5884c9aull:
		case 0xd695197c25fb798aull:
		case 0x7f9445ed2207a3efull:
		case 0x0734648114135342ull:
		case 0x599118e2cdbfffdbull:
		case 0xa4c38e81e8043cd7ull:
		case 0xc2bf8069153c6232ull:
		// These also place particles on a mesh, see MeshWalkCount.
		case 0xd7587a2c21acb403ull:
		case 0xfabe2a67e496929aull:
		case 0x9ef8d7490c3c2086ull:
		case 0x2c38c3b24c35f102ull:
		case 0xc5423e10d3225ce2ull:
		case 0x3c1ecbf1eaf43cf7ull:
		case 0x85345fc443c5178full:
		case 0x73b6a2fc1ccbbf27ull:
		case 0x1644eb398013a14eull:
		case 0x88ed2a5653800e9cull:
		case 0xa893be6e5bb32506ull:
		case 0x503a70b8f33a55bbull:
		case 0xe61c8f3963243550ull:
		case 0x3abc17d816d88696ull:
		case 0x44da548ff7af7310ull:
		case 0x4d48fdfdfeff638full: return true;
		default: return false;
	}
}

struct PieceLoops {
	uint32_t                 split = 0;
	std::vector<const char*> refused; // Why, for each loop that stays as it is.
};

// Finds the loops that serve in each round the lanes with the same piece as the first lane left, and
// lets each thread take the pieces of its own lanes instead of waiting for those of all others. The
// loops then hold no operation between threads, but what follows needs the threads together again.
PieceLoops SplitPieceLoops(Program& program);

} // namespace Libs::Graphics::ShaderRecompiler::IR
