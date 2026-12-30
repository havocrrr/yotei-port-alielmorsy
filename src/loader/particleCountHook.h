#ifndef KYTY_LOADER_PARTICLE_COUNT_HOOK_H_
#define KYTY_LOADER_PARTICLE_COUNT_HOOK_H_

#include "common/abi.h"
#include "common/particleCounts.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

namespace Loader {

// Where Ghost of Yotei 1.512 takes the particle count of an emitter (see ParticleCounts), and where it
// clears the record of its next step. Without a read before it, that record often lies on a page with
// GPU-written bytes, where each of the game's eleven stores would fault. So it is stored at once.
class ParticleCountHook final {
public:
	struct Host {
		bool (*closed)(uint64_t vaddr); // Whether a load of the word there would fault.
		void (*store)(uint64_t vaddr, const void* data, size_t size);
	};

	static constexpr uint64_t ReadOffset  = 0x11e0442;
	static constexpr uint64_t SetUpOffset = 0x11dc02a;
	static constexpr uint64_t SetUpEnd    = 0x11da5f9; // Where the game goes on.
	// First slot of the emitter in a table all share, and an empty bounding box.
	static constexpr uint64_t FirstOffset = 0x6aac24c, LowOffset = 0x6fc8260, HighOffset = 0x6fc8270;

	// mov rax, [rdi+0x120]; test rax, rax; je +0x2a
	// mov r15d, [rax+4]; mov rcx, [rbx+0x118]; mov [rcx+0x30], r15d
	// mov rax, [rbx+0xc0]
	static constexpr size_t                  ReadStart = 12, ReadLength = 15;
	static constexpr std::array<uint8_t, 34> Read {
	    0x48, 0x8b, 0x87, 0x20, 0x01, 0x00, 0x00, 0x48, 0x85, 0xc0, 0x74, 0x2a, 0x44, 0x8b, 0x78, 0x04, 0x48,
	    0x8b, 0x8b, 0x18, 0x01, 0x00, 0x00, 0x44, 0x89, 0x79, 0x30, 0x48, 0x8b, 0x83, 0xc0, 0x00, 0x00, 0x00};
	// All 64 bytes of the record at [rbx+0x120], with its table size in r14d; jmp SetUpEnd
	static constexpr std::array<uint8_t, 125> SetUp {
	    0x48, 0x8b, 0x83, 0x20, 0x01, 0x00, 0x00, 0x48, 0xc7, 0x00, 0x00, 0x00, 0x00, 0x00, 0x8b, 0x0d,
	    0x0e, 0x02, 0x8d, 0x05, 0x89, 0x48, 0x08, 0x44, 0x01, 0xf1, 0x89, 0x0d, 0x02, 0x02, 0x8d, 0x05,
	    0x44, 0x89, 0x70, 0x30, 0xc7, 0x40, 0x0c, 0x00, 0x00, 0x00, 0x00, 0x48, 0x8b, 0x0d, 0x04, 0xc2,
	    0xde, 0x05, 0x48, 0x89, 0x48, 0x10, 0x8b, 0x0d, 0x02, 0xc2, 0xde, 0x05, 0x89, 0x48, 0x18, 0x48,
	    0x8b, 0x83, 0x20, 0x01, 0x00, 0x00, 0x8b, 0x0d, 0x02, 0xc2, 0xde, 0x05, 0x89, 0x48, 0x2c, 0x48,
	    0x8b, 0x0d, 0xf0, 0xc1, 0xde, 0x05, 0x48, 0x89, 0x48, 0x24, 0x48, 0x8b, 0x83, 0x20, 0x01, 0x00,
	    0x00, 0x48, 0xc7, 0x40, 0x1c, 0x00, 0x00, 0x00, 0x00, 0x48, 0xc7, 0x40, 0x34, 0x00, 0x00, 0x00,
	    0x00, 0xc7, 0x40, 0x3c, 0x00, 0x00, 0x00, 0x00, 0xe9, 0x52, 0xe5, 0xff, 0xff};

	// Later in the same step, with a count that is not 0: the box around the particles, for what is
	// attached to the emitter. The game loads both corners, its definition stays in rax, and adds them.
	// mov rcx, [rbx+0x120]; test rcx, rcx; je +0x20; from BoxStart on the corners into xmm0 and xmm1;
	// jmp BoxEnd; the empty box instead; at BoxEnd vaddps xmm1, xmm1, xmm0
	static constexpr uint64_t                BoxOffset = 0x11e066c;
	static constexpr size_t                  BoxStart = 12, BoxLength = 32, BoxEnd = 60;
	static constexpr std::array<uint8_t, 64> Box {
	    0x48, 0x8b, 0x8b, 0x20, 0x01, 0x00, 0x00, 0x48, 0x85, 0xc9, 0x74, 0x20, 0xc5, 0xfb, 0x10, 0x41,
	    0x10, 0xc5, 0xfa, 0x10, 0x49, 0x18, 0xc5, 0xfa, 0x10, 0x51, 0x2c, 0xc5, 0xf8, 0xc6, 0xc1, 0x04,
	    0xc5, 0xfb, 0x10, 0x49, 0x24, 0xc5, 0xf0, 0xc6, 0xca, 0x04, 0xeb, 0x10, 0xc5, 0xf8, 0x10, 0x05,
	    0xc0, 0x7b, 0xde, 0x05, 0xc5, 0xf8, 0x10, 0x0d, 0xc8, 0x7b, 0xde, 0x05, 0xc5, 0xf0, 0x58, 0xc8};

	// 02.002.000: the same three places. It keeps the emitter in r15 and the table size in r12d where it sets
	// the record up, and needs xmm4 to stay 0 there. Nothing else a call may change is in use at any of them.
	static constexpr uint64_t ReadOffset2002 = 0x1259cb3, SetUpOffset2002 = 0x1252efb, SetUpEnd2002 = 0x12513ab;
	static constexpr uint64_t BoxOffset2002 = 0x1259ecc;
	static constexpr uint64_t FirstOffset2002 = 0x6b76d6c, LowOffset2002 = 0x717cb20, HighOffset2002 = 0x717cb30;
	// mov rax, [rdi+0x120]; test rax, rax; je +0x2d
	// mov r15d, [rax+4]; mov rcx, [rbx+0x118]; mov [rcx+0xa8], r15d
	// mov rax, [rbx+0xc0]
	static constexpr size_t ReadLength2002 = 18;
	static constexpr std::array<uint8_t, 37> Read2002 {
	    0x48, 0x8b, 0x87, 0x20, 0x01, 0x00, 0x00, 0x48, 0x85, 0xc0, 0x74, 0x2d, 0x44, 0x8b, 0x78, 0x04,
	    0x48, 0x8b, 0x8b, 0x18, 0x01, 0x00, 0x00, 0x44, 0x89, 0xb9, 0xa8, 0x00, 0x00, 0x00, 0x48, 0x8b,
	    0x83, 0xc0, 0x00, 0x00, 0x00};
	static constexpr std::array<uint8_t, 125> SetUp2002 {
	    0x49, 0x8b, 0x87, 0x20, 0x01, 0x00, 0x00, 0x48, 0xc7, 0x00, 0x00, 0x00, 0x00, 0x00, 0x8b, 0x0d,
	    0x5d, 0x3e, 0x92, 0x05, 0x89, 0x48, 0x08, 0x44, 0x01, 0xe1, 0x89, 0x0d, 0x51, 0x3e, 0x92, 0x05,
	    0x44, 0x89, 0x60, 0x30, 0xc7, 0x40, 0x0c, 0x00, 0x00, 0x00, 0x00, 0x48, 0x8b, 0x0d, 0xf3, 0x9b,
	    0xf2, 0x05, 0x48, 0x89, 0x48, 0x10, 0x8b, 0x0d, 0xf1, 0x9b, 0xf2, 0x05, 0x89, 0x48, 0x18, 0x49,
	    0x8b, 0x87, 0x20, 0x01, 0x00, 0x00, 0x8b, 0x0d, 0xf1, 0x9b, 0xf2, 0x05, 0x89, 0x48, 0x2c, 0x48,
	    0x8b, 0x0d, 0xdf, 0x9b, 0xf2, 0x05, 0x48, 0x89, 0x48, 0x24, 0x49, 0x8b, 0x87, 0x20, 0x01, 0x00,
	    0x00, 0x48, 0xc7, 0x40, 0x1c, 0x00, 0x00, 0x00, 0x00, 0x48, 0xc7, 0x40, 0x34, 0x00, 0x00, 0x00,
	    0x00, 0xc7, 0x40, 0x3c, 0x00, 0x00, 0x00, 0x00, 0xe9, 0x33, 0xe4, 0xff, 0xff};
	static constexpr std::array<uint8_t, 64> Box2002 {
	    0x48, 0x8b, 0x8b, 0x20, 0x01, 0x00, 0x00, 0x48, 0x85, 0xc9, 0x74, 0x20, 0xc5, 0xfb, 0x10, 0x41,
	    0x10, 0xc5, 0xfa, 0x10, 0x49, 0x18, 0xc5, 0xfa, 0x10, 0x51, 0x2c, 0xc5, 0xf8, 0xc6, 0xc1, 0x04,
	    0xc5, 0xfb, 0x10, 0x49, 0x24, 0xc5, 0xf0, 0xc6, 0xca, 0x04, 0xeb, 0x10, 0xc5, 0xf8, 0x10, 0x05,
	    0x20, 0x2c, 0xf2, 0x05, 0xc5, 0xf8, 0x10, 0x0d, 0x28, 0x2c, 0xf2, 0x05, 0xc5, 0xf0, 0x58, 0xc8};
	[[nodiscard]] static bool Is2002(std::string_view version) noexcept { return version == "02.002.000"; }

	// `memory` is the main program as loaded, from its address 0.
	[[nodiscard]] static bool Matches(std::string_view title_id, std::string_view version,
	                                  const uint8_t* memory, uint64_t size) noexcept {
		if (Is2002(version)) {
			return title_id == "PPSA26344" && size >= HighOffset2002 + 12 &&
			       std::memcmp(memory + ReadOffset2002, Read2002.data(), Read2002.size()) == 0 &&
			       std::memcmp(memory + SetUpOffset2002, SetUp2002.data(), SetUp2002.size()) == 0;
		}
		return title_id == "PPSA26344" && version == "01.512.000" && size >= HighOffset + 12 &&
		       std::memcmp(memory + ReadOffset, Read.data(), Read.size()) == 0 &&
		       std::memcmp(memory + SetUpOffset, SetUp.data(), SetUp.size()) == 0;
	}

	// For a program that Matches(). Without this its emitters with something attached wait.
	[[nodiscard]] static bool MatchesBox(const uint8_t* memory, std::string_view version = {}) noexcept {
		if (Is2002(version)) {
			return std::memcmp(memory + BoxOffset2002, Box2002.data(), Box2002.size()) == 0;
		}
		return std::memcmp(memory + BoxOffset, Box.data(), Box.size()) == 0;
	}

	// Only for code that Matches(), before it can run. At both places the game keeps nothing in a
	// register that a call may change, and its stack is aligned for one.
	static void Install(uint8_t* memory, const Host& host) noexcept {
		s_host   = host;
		s_memory = reinterpret_cast<uint64_t>(memory);
		s_first  = FirstOffset;
		s_low    = LowOffset;
		s_high   = HighOffset;
		// mov rax, TakeCount; call rax; mov r15d, eax. The emitter is still in rdi.
		constexpr std::array<uint8_t, 5> behind {0xff, 0xd0, 0x41, 0x89, 0xc7};
		auto*                            read = memory + ReadOffset + ReadStart;
		static_assert(10 + behind.size() == ReadLength);
		MovRax(read, reinterpret_cast<uint64_t>(&TakeCount));
		std::memcpy(read + 10, behind.data(), behind.size());
		// mov rdi, rbx; mov esi, r14d; mov rax, SetUpRecord; call rax; jmp SetUpEnd
		constexpr std::array<uint8_t, 6> before {0x48, 0x89, 0xdf, 0x44, 0x89, 0xf6};
		constexpr std::array<uint8_t, 3> after {0xff, 0xd0, 0xe9};
		constexpr size_t                 length = 23;
		constexpr auto distance = static_cast<int32_t>(static_cast<int64_t>(SetUpEnd) -
		                                               static_cast<int64_t>(SetUpOffset + length));
		static_assert(before.size() + 10 + after.size() + sizeof(distance) == length &&
		              length <= SetUp.size());
		auto* set_up = memory + SetUpOffset;
		std::memcpy(set_up, before.data(), before.size());
		MovRax(set_up + 6, reinterpret_cast<uint64_t>(&SetUpRecord));
		std::memcpy(set_up + 16, after.data(), after.size());
		std::memcpy(set_up + 19, &distance, sizeof(distance));
	}
	static void Install2002(uint8_t* memory, const Host& host) noexcept {
		s_host   = host;
		s_memory = reinterpret_cast<uint64_t>(memory);
		s_first  = FirstOffset2002;
		s_low    = LowOffset2002;
		s_high   = HighOffset2002;
		// mov rax, TakeCount; call rax; mov r15d, eax; nop of 3 bytes. The emitter is still in rdi.
		constexpr std::array<uint8_t, 8> behind {0xff, 0xd0, 0x41, 0x89, 0xc7, 0x0f, 0x1f, 0x00};
		static_assert(10 + behind.size() == ReadLength2002);
		auto* read = memory + ReadOffset2002 + ReadStart;
		MovRax(read, reinterpret_cast<uint64_t>(&TakeCount));
		std::memcpy(read + 10, behind.data(), behind.size());
		// mov rdi, r15; mov esi, r12d; mov rax, SetUpRecord; call rax; vxorps xmm4, xmm4, xmm4; jmp SetUpEnd
		constexpr std::array<uint8_t, 6> before {0x4c, 0x89, 0xff, 0x44, 0x89, 0xe6};
		constexpr std::array<uint8_t, 7> after {0xff, 0xd0, 0xc5, 0xd8, 0x57, 0xe4, 0xe9};
		constexpr size_t                 length = 27;
		constexpr auto distance = static_cast<int32_t>(static_cast<int64_t>(SetUpEnd2002) -
		                                               static_cast<int64_t>(SetUpOffset2002 + length));
		static_assert(before.size() + 10 + after.size() + sizeof(distance) == length &&
		              length <= SetUp2002.size());
		auto* set_up = memory + SetUpOffset2002;
		std::memcpy(set_up, before.data(), before.size());
		MovRax(set_up + 6, reinterpret_cast<uint64_t>(&SetUpRecord));
		std::memcpy(set_up + 16, after.data(), after.size());
		std::memcpy(set_up + 23, &distance, sizeof(distance));
	}
	// Only for code that MatchesBox(), after ParticleCounts::Start. No xmm register is in use there.
	static void InstallBox(uint8_t* memory, std::string_view version = {}) noexcept {
		auto* box = memory + (Is2002(version) ? BoxOffset2002 : BoxOffset) + BoxStart;
		// mov rdi, rbx; mov rax, TakeBox; call rax; vmovups xmm0, [rax]; vxorps xmm1, xmm1, xmm1;
		// mov rax, [rbx+0x30]; jmp BoxEnd
		constexpr std::array<uint8_t, 3>  before {0x48, 0x89, 0xdf};
		constexpr size_t                  length = 29;
		constexpr std::array<uint8_t, 16> after {
		    0xff, 0xd0, 0xc5, 0xf8, 0x10, 0x00, 0xc5, 0xf0, 0x57, 0xc9, 0x48, 0x8b, 0x43, 0x30,
		    0xeb, static_cast<uint8_t>(BoxEnd - BoxStart - length)};
		static_assert(before.size() + 10 + after.size() == length && length <= BoxLength);
		std::memcpy(box, before.data(), before.size());
		MovRax(box + before.size(), reinterpret_cast<uint64_t>(&TakeBox));
		std::memcpy(box + before.size() + 10, after.data(), after.size());
		ParticleCounts::g_gives_boxes = true;
	}

private:
	struct Record {
		uint32_t                spawned = 0, alive = 0, first = 0, at_0c = 0;
		std::array<uint32_t, 3> low {};
		uint32_t                at_1c = 0, at_20 = 0;
		std::array<uint32_t, 3> high {};
		uint32_t                table = 0;
		std::array<uint32_t, 3> rest {};
	};
	static_assert(sizeof(Record) == 64 && offsetof(Record, low) == 0x10 &&
	              offsetof(Record, high) == 0x24 && offsetof(Record, table) == 0x30);

	static void MovRax(uint8_t* code, uint64_t value) noexcept {
		code[0] = 0x48;
		code[1] = 0xb8;
		std::memcpy(code + 2, &value, sizeof(value));
	}

	static uint32_t KYTY_SYSV_ABI TakeCount(uint64_t emitter) {
		const auto count = ParticleCounts::Take(emitter, s_host.closed);
		*reinterpret_cast<uint32_t*>(ParticleCounts::At<uint64_t>(emitter + 0x118) +
		                             ParticleCounts::g_layout.count) = count;
		return count;
	}

	// Both corners added up. Valid until the next call; only the game's one thread comes here.
	static const float* KYTY_SYSV_ABI TakeBox(uint64_t emitter) {
		s_box = ParticleCounts::BoxSum(emitter);
		return s_box.data();
	}

	static void KYTY_SYSV_ABI SetUpRecord(uint64_t emitter, uint32_t table) {
		using ParticleCounts::At;
		auto*  first = reinterpret_cast<uint32_t*>(s_memory + s_first);
		Record record;
		record.first = *first;
		record.low   = At<std::array<uint32_t, 3>>(s_memory + s_low);
		record.high  = At<std::array<uint32_t, 3>>(s_memory + s_high);
		record.table = table;
		*first += table;
		s_host.store(At<uint64_t>(emitter + 0x120), &record, sizeof(record));
	}

	inline static Host     s_host {};
	inline static uint64_t s_memory = 0, s_first = FirstOffset, s_low = LowOffset, s_high = HighOffset;

	inline static std::array<float, 4> s_box {};
};

} // namespace Loader

#endif // KYTY_LOADER_PARTICLE_COUNT_HOOK_H_
