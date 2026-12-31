#include "graphics/shader/recompiler/ir/passes/WaveHalves.h"

#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <gtest/gtest.h>
#include <array>
#include <initializer_list>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace Libs::Graphics::ShaderRecompiler;
using namespace Libs::Graphics::ShaderRecompiler::IR;
using Op = ValueOpcode;

// Head votes on a lane's own predicate and runs body or skips to after.
class WaveHalves: public testing::Test {
protected:
	~WaveHalves() override {
		// Values cross blocks, so detach them before any block is destroyed.
		for (auto* block: blocks)
			for (auto& inst: *block)
				inst.DropArgs();
	}

	Block& Add() {
		return *blocks.emplace_back(storage.emplace_back(std::make_unique<Block>()).get());
	}

	static Value Emit(Block& block, Op op, std::initializer_list<Value> args, uint64_t flags = 0) {
		return Value(&block.AppendNewInst(op, args, flags));
	}
	// A value of its own in every lane.
	static Value LaneValue(Block& block) {
		return Emit(block, Op::LoadAddressU32, {Value(0u), Value(0u), Value(0u), Value(true)});
	}
	static Value LaneBool(Block& block) {
		return Emit(block, Op::INotEqual32, {LaneValue(block), Value(0u)});
	}
	// The same value in all lanes.
	static Value SharedBool(Block& block) {
		const auto user = Emit(block, Op::GetUserData, {Value(static_cast<ScalarReg>(0))});
		return Emit(block, Op::INotEqual32, {user, Value(0u)});
	}
	static void Store(Block& block, Value data, Value exec) {
		block.AppendNewInst(Op::StoreAddressU32, {Value(0u), Value(0u), Value(0u), data, exec});
	}
	static void Vote(Block& block, Value predicate, Block& yes, Block& no) {
		block.SetCondition(Emit(block, Op::ConditionRef, {predicate},
		                        static_cast<uint64_t>(CFG::BranchCondition::ExecNonZero)));
		block.terminator = {
		    .kind = CFG::TerminatorKind::ConditionalBranch, .true_block = &yes, .false_block = &no};
		block.AddBranch(&yes);
		block.AddBranch(&no);
	}
	static void Jump(Block& block, Block& to) {
		block.terminator = {.kind = CFG::TerminatorKind::Branch, .true_block = &to};
		block.AddBranch(&to);
	}
	static Inst& Phi(Block& block, std::initializer_list<std::pair<Block*, Value>> arms) {
		auto& phi = block.AppendNewInst(Op::Phi);
		phi.SetFlags(Type::U32);
		for (const auto& [from, value]: arms)
			phi.AddPhiOperand(from, value);
		return phi;
	}

	std::vector<std::unique_ptr<Block>> storage;
	BlockList                           blocks;
	Block&                              head  = Add();
	Block&                              body  = Add();
	Block&                              after = Add();
	Value                               exec  = LaneBool(head);
	Value                               other = LaneBool(head);
	Value                               old   = LaneValue(head);
};

TEST_F(WaveHalves, WritesUnderExecAreLeftOut) {
	const auto fresh  = LaneValue(body);
	const auto masked = Emit(body, Op::SelectU32, {exec, fresh, old});
	Store(body, fresh, Emit(body, Op::LogicalAnd, {other, exec}));
	Vote(head, exec, body, after);
	Jump(body, after);
	Store(after, Value(&Phi(after, {{&head, old}, {&body, masked}})), Value(true));
	EXPECT_TRUE(LanesIgnoreGrouping(blocks));
}

TEST_F(WaveHalves, RestoredExecNeedsTheWholeWave) {
	Store(body, old, Value(true));
	head.start_pc = 12u;
	Vote(head, exec, body, after);
	Jump(body, after);
	EXPECT_FALSE(LanesIgnoreGrouping(blocks));
	EXPECT_TRUE(WhyGroupingMatters(blocks).starts_with("guest code 12 to ")) << WhyGroupingMatters(blocks);
}

TEST_F(WaveHalves, WidenedExecNeedsTheWholeWave) {
	Store(body, old, Emit(body, Op::LogicalOr, {exec, other}));
	Vote(head, exec, body, after);
	Jump(body, after);
	EXPECT_FALSE(LanesIgnoreGrouping(blocks));
}

TEST_F(WaveHalves, ScalarSetUnderTheBranchNeedsTheWholeWave) {
	Vote(head, exec, body, after);
	Jump(body, after);
	Store(after, Value(&Phi(after, {{&head, Value(1u)}, {&body, Value(2u)}})), Value(true));
	EXPECT_FALSE(LanesIgnoreGrouping(blocks));
}

// The body can leave past the skip target, where a skipping lane would still
// have code to run.
TEST_F(WaveHalves, BranchPastTheSkipTargetNeedsTheWholeWave) {
	auto& exit = Add();
	Vote(head, exec, body, after);
	Vote(body, SharedBool(body), after, exit);
	Store(after, old, Value(true));
	Jump(after, exit);
	EXPECT_FALSE(LanesIgnoreGrouping(blocks));
}

TEST_F(WaveHalves, UniformConditionMaySetScalars) {
	Vote(head, SharedBool(head), body, after);
	Store(body, old, Value(true));
	Jump(body, after);
	Store(after, Value(&Phi(after, {{&head, Value(1u)}, {&body, Value(2u)}})), Value(true));
	EXPECT_TRUE(LanesIgnoreGrouping(blocks));
}

// The body repeats while any lane is live. A lane that is done keeps its masked
// value, but not a counter that all lanes share. The result is used right after
// the loop or only after an outer one.
TEST_F(WaveHalves, LoopKeepsMaskedValuesOnly) {
	for (const auto [masked, nested]:
	     {std::pair {true, false}, std::pair {false, false}, std::pair {true, true},
	      std::pair {false, true}}) {
		SCOPED_TRACE(testing::Message() << "masked " << masked << ", nested " << nested);
		BlockList list;
		auto&     entry      = Add();
		auto&     outer      = Add();
		auto&     loop       = Add();
		auto&     next_outer = Add();
		auto&     exit       = Add();
		list                 = {&entry, &outer, &loop, &next_outer, &exit};
		const auto start     = LaneBool(outer);
		Jump(entry, outer);
		Jump(outer, loop);
		auto& count = loop.AppendNewInst(Op::Phi);
		auto& live  = loop.AppendNewInst(Op::Phi);
		count.SetFlags(Type::U32);
		live.SetFlags(Type::U1);
		const auto more = Emit(loop, Op::IAdd32, {Value(&count), Value(1u)});
		const auto next =
		    masked ? Emit(loop, Op::SelectU32, {Value(&live), more, Value(&count)}) : more;
		const auto rest = Emit(loop, Op::LogicalAnd, {Value(&live), LaneBool(loop)});
		count.AddPhiOperand(&outer, Value(0u));
		count.AddPhiOperand(&loop, next);
		live.AddPhiOperand(&outer, start);
		live.AddPhiOperand(&loop, rest);
		Vote(loop, rest, loop, next_outer);
		if (nested) {
			Vote(next_outer, SharedBool(next_outer), outer, exit);
		} else {
			Jump(next_outer, exit);
		}
		Store(exit, next, Value(true));
		EXPECT_EQ(LanesIgnoreGrouping(list), masked);
	}
}

// The step of the clouds' march: live lanes agree on a compare that the guest votes on, and the vote of the
// other arm is a flag, as that arm leaves through the middle of this one.
TEST_F(WaveHalves, AgreedVoteAndFlagMayStand) {
	enum class Flaw { None, OwnCompare, NoLiveLane, StoreForAll, ScalarSet, FlagUsed };
	const auto fits = [&](Flaw flaw) {
		BlockList list;
		auto &    start = Add(), &live = Add(), &other = Add(), &join = Add(), &work = Add(), &done = Add(),
		     &end = Add();
		list        = {&start, &live, &other, &join, &work, &done, &end};
		const auto on     = LaneBool(start);
		const auto before = LaneValue(start);
		const auto same   = flaw == Flaw::OwnCompare ? LaneBool(start) : SharedBool(start);
		if (flaw == Flaw::NoLiveLane) {
			Jump(start, live);
		} else {
			Vote(start, on, live, end);
		}
		const auto votes = static_cast<uint64_t>(CFG::BranchCondition::VccNonZero);
		const auto agree = Emit(live, Op::ConditionRef, {Emit(live, Op::LogicalAnd, {on, same})}, votes);
		live.SetCondition(Emit(live, Op::LogicalNot, {agree}));
		live.terminator = {
		    .kind = CFG::TerminatorKind::ConditionalBranch, .true_block = &other, .false_block = &join};
		live.AddBranch(&other);
		live.AddBranch(&join);
		const auto left  = Emit(other, Op::LogicalAnd, {on, LaneBool(other)});
		const auto reset = Emit(other, Op::SelectU32, {on, Value(0u), before});
		const auto go    = Emit(other, Op::ConditionRef, {left}, votes);
		const auto stop  = Emit(other, Op::LogicalNot, {go});
		Jump(other, join);
		const auto phi = [](Block& block, Type type, std::initializer_list<std::pair<Block*, Value>> arms) {
			auto& inst = Phi(block, arms);
			inst.SetFlags(type);
			return Value(&inst);
		};
		const auto flag  = phi(join, Type::U1, {{&live, Value(true)}, {&other, stop}});
		const auto exec  = phi(join, Type::U1, {{&live, on}, {&other, left}});
		const auto value = phi(join, Type::U32, {{&live, before}, {&other, reset}});
		join.SetCondition(Emit(join, Op::LogicalOr, {agree, Emit(join, Op::LogicalNot, {flag})}));
		join.terminator = {
		    .kind = CFG::TerminatorKind::ConditionalBranch, .true_block = &work, .false_block = &done};
		join.AddBranch(&work);
		join.AddBranch(&done);
		const auto fresh = Emit(work, Op::SelectU32, {exec, LaneValue(work), value});
		Store(work, before, flaw == Flaw::StoreForAll ? Value(true) : exec);
		Jump(work, done);
		const auto last  = phi(done, Type::U32, {{&join, value}, {&work, fresh}});
		const auto count = flaw == Flaw::ScalarSet
		                       ? phi(done, Type::U32, {{&join, Value(1u)}, {&work, Value(2u)}})
		                       : last;
		if (flaw == Flaw::FlagUsed) Store(done, Emit(done, Op::SelectU32, {stop, last, before}), on);
		Store(done, count, on);
		Jump(done, end);
		return LanesIgnoreGrouping(list);
	};
	EXPECT_TRUE(fits(Flaw::None));
	for (const auto flaw: {Flaw::OwnCompare, Flaw::NoLiveLane, Flaw::StoreForAll, Flaw::ScalarSet, Flaw::FlagUsed}) {
		EXPECT_FALSE(fits(flaw)) << static_cast<int>(flaw);
	}
}

enum class Flaw { None, WayPast, NoMergeBlock, MergeBlockLater, LoopBeside, DivisionBeside };

// Rounds that add the piece's square to the lanes with the piece of the first lane left, and one flaw.
std::string SplitResult(Flaw flaw) {
	Program program;
	const auto add = [&]() -> Block& {
		return *program.blocks.emplace_back(
		    program.block_storage.emplace_back(std::make_unique<Block>()).get());
	};
	auto &entry = add(), &header = add(), &head = add(), &branch = add(), &work = add(), &skip = add(),
	     &latch = add(), &after = add(), &last = add();
	program.stage     = Libs::Graphics::ShaderType::Compute;
	program.wave_size = 64u;
	const auto emit = [](Block& block, Op op, std::initializer_list<Value> args, uint64_t flags = 0) {
		return Value(&block.AppendNewInst(op, args, flags));
	};
	const auto jump = [](Block& from, Block& to) {
		from.terminator = {.kind = CFG::TerminatorKind::Branch, .true_block = &to};
		from.AddBranch(&to);
	};
	const auto vote = [&](Block& block, Value predicate, CFG::BranchCondition kind, Block& yes, Block& no) {
		block.SetCondition(emit(block, Op::ConditionRef, {predicate}, static_cast<uint64_t>(kind)));
		block.terminator = {
		    .kind = CFG::TerminatorKind::ConditionalBranch, .true_block = &yes, .false_block = &no};
		block.AddBranch(&yes);
		block.AddBranch(&no);
	};
	const auto phi = [](Block& block, Type type) -> Inst& {
		auto& result = block.AppendNewInst(Op::Phi);
		result.SetFlags(type);
		return result;
	};
	const auto lane  = emit(entry, Op::LaneId, {});
	const auto piece = emit(entry, Op::BitwiseAnd32, {lane, Value(7u)});
	const auto exec  = emit(entry, Op::ULessThan32, {lane, Value(40u)});
	const auto all   = emit(entry, Op::Ballot, {exec});
	const std::array start {emit(entry, Op::CompositeExtractU32x4, {all, Value(0u)}),
	                        emit(entry, Op::CompositeExtractU32x4, {all, Value(1u)})};
	jump(entry, header);

	auto &low = phi(header, Type::U32), &high = phi(header, Type::U32), &sum = phi(header, Type::U32);
	jump(header, head);
	header.terminator.loop_header    = flaw != Flaw::NoMergeBlock;
	header.terminator.continue_block = &latch;
	header.terminator.merge_block    = flaw == Flaw::MergeBlockLater ? &last : &after;

	const auto above = emit(head, Op::BitwiseOr32, {emit(head, Op::FindILsb32, {Value(&high)}), Value(32u)});
	const auto first = emit(head, Op::UMin32, {emit(head, Op::FindILsb32, {Value(&low)}), above});
	const auto key =
	    emit(head, Op::ReadLane, {piece, emit(head, Op::BitwiseAnd32, {first, Value(63u)})});
	const auto served = emit(head, Op::LogicalAnd, {exec, emit(head, Op::IEqual32, {key, piece})});
	const auto mask   = emit(head, Op::Ballot, {served});
	if (flaw == Flaw::WayPast) {
		vote(head, emit(head, Op::INotEqual32, {key, Value(0u)}), CFG::BranchCondition::SccNonZero, branch,
		     skip);
	} else if (flaw == Flaw::LoopBeside) {
		auto& counts = add(); // To the key, which may be anything in a thread without a lane.
		jump(head, counts);
		auto&      count = phi(counts, Type::U32);
		const auto one   = emit(counts, Op::IAdd32, {Value(&count), Value(1u)});
		count.AddPhiOperand(&head, Value(0u));
		count.AddPhiOperand(&counts, one);
		vote(counts, emit(counts, Op::ULessThan32, {one, key}), CFG::BranchCondition::SccNonZero, counts,
		     branch);
		counts.terminator.loop_header    = true;
		counts.terminator.continue_block = &counts;
		counts.terminator.merge_block    = &branch;
	} else {
		jump(head, branch);
	}
	const auto square = emit(flaw == Flaw::DivisionBeside ? branch : work,
	                         flaw == Flaw::DivisionBeside ? Op::UDiv32 : Op::IMul32, {key, key});
	vote(branch, served, CFG::BranchCondition::ExecNonZero, work, skip);
	const auto added = emit(work, Op::SelectU32,
	                        {served, emit(work, Op::IAdd32, {Value(&sum), square}), Value(&sum)});
	jump(work, skip);

	auto& merged = phi(skip, Type::U32);
	merged.AddPhiOperand(&branch, Value(&sum));
	merged.AddPhiOperand(&work, added);
	if (flaw == Flaw::WayPast) merged.AddPhiOperand(&head, Value(99u));
	std::array<Value, 2> next;
	for (uint32_t half = 0; half < 2u; half++) {
		const auto word = emit(skip, Op::CompositeExtractU32x4, {mask, Value(half)});
		next[half]      = emit(skip, Op::BitwiseAnd32,
		                       {Value(half == 0u ? &low : &high), emit(skip, Op::BitwiseNot32, {word})});
	}
	const auto more =
	    emit(skip, Op::INotEqual32, {emit(skip, Op::BitwiseOr32, {next[0], next[1]}), Value(0u)});
	jump(skip, latch);
	vote(latch, more, CFG::BranchCondition::SccNonZero, header, after);
	low.AddPhiOperand(&entry, start[0]);
	low.AddPhiOperand(&latch, next[0]);
	high.AddPhiOperand(&entry, start[1]);
	high.AddPhiOperand(&latch, next[1]);
	sum.AddPhiOperand(&entry, Value(0u));
	sum.AddPhiOperand(&latch, Value(&merged));
	jump(after, last);
	last.AppendNewInst(Op::StoreAddressU32, {Value(0u), Value(0u), Value(0u), Value(&merged), exec});

	const auto result = SplitPieceLoops(program);
	EXPECT_EQ(result.split + result.refused.size(), 1u);
	return result.refused.empty() ? "split" : result.refused.front();
}

TEST(PieceLoops, RefusesWhatThreadsMayNotDoAlone) {
	EXPECT_EQ(SplitResult(Flaw::None), "split");
	EXPECT_EQ(SplitResult(Flaw::WayPast), "a way past the branch around the work");
	EXPECT_EQ(SplitResult(Flaw::NoMergeBlock), "the loop has no merge block at its end");
	EXPECT_EQ(SplitResult(Flaw::MergeBlockLater), "the loop has no merge block at its end");
	EXPECT_EQ(SplitResult(Flaw::LoopBeside), "a loop beside the work");
	EXPECT_EQ(SplitResult(Flaw::DivisionBeside), "a division beside the work");
}

// What comes before a load, by the kind of memory. Images: 0 is written, 1 only read, 2 both.
TEST(LoadFollowsStore, TellsMemoriesApart) {
	enum Step { StoreBuffer, LoadBuffer, LoadAddress, AddBuffer, StoreImage0, StoreImage2, ReadImage1, ReadImage2 };
	const auto follows = [](std::initializer_list<Step> steps, bool in_loop = false) {
		Program program;
		program.stage = Libs::Graphics::ShaderType::Compute;
		program.info.images.resize(3u);
		program.info.images[0].written = program.info.images[2].written = true;
		program.memory_info.resize(5u);
		for (uint32_t image = 0; image < 3u; ++image) {
			program.memory_info[image].kind     = ResourceKind::Image;
			program.memory_info[image].resource = image;
		}
		program.memory_info[3].kind = ResourceKind::Buffer;
		program.memory_info[4].kind = ResourceKind::ScalarAddress;
		auto& block = *program.blocks.emplace_back(
		    program.block_storage.emplace_back(std::make_unique<Block>()).get());
		const auto emit = [&](Op op, std::initializer_list<Value> args, uint32_t memory = 0) {
			auto& inst = block.AppendNewInst(op, args);
			if (memory != 0u || op == Op::ImageWrite) inst.SetFlags(MemoryFlags {.index = memory});
			return Value(&inst);
		};
		const Value zero(0u), active(true);
		const auto  buffer  = emit(Op::GetBufferResource, {zero, zero, zero, zero});
		const auto  pointer = emit(Op::GetAddressResource, {zero, zero});
		const auto  image   = emit(Op::GetImageResource, {zero, zero, zero, zero, zero, zero, zero, zero});
		const auto  address = emit(Op::MakeImageAddress, {zero, zero, zero, zero, zero, zero, zero, zero, zero,
		                                                  zero, zero, zero, zero});
		const auto  texel   = emit(Op::CompositeConstructU32x4, {zero, zero, zero, zero});
		for (const auto step: steps) {
			switch (step) {
				case StoreBuffer: emit(Op::StoreBufferU32, {buffer, zero, zero, zero, zero, active}, 3u); break;
				case LoadBuffer: emit(Op::LoadBufferU32, {buffer, zero, zero, zero, active}, 3u); break;
				case AddBuffer: emit(Op::BufferAtomicIAdd32, {buffer, zero, zero, zero, zero, active}, 3u); break;
				case LoadAddress: emit(Op::LoadAddressU32, {pointer, zero, zero, active}, 4u); break;
				case StoreImage0: emit(Op::ImageWrite, {image, address, texel, active}, 0u); break;
				case StoreImage2: emit(Op::ImageWrite, {image, address, texel, active}, 2u); break;
				case ReadImage1: emit(Op::ImageRead, {image, address, active}, 1u); break;
				case ReadImage2: emit(Op::ImageRead, {image, address, active}, 2u); break;
			}
		}
		if (in_loop) block.AddBranch(&block);
		return LoadFollowsStore(program);
	};
	EXPECT_FALSE(follows({StoreImage0, ReadImage1, LoadAddress, LoadBuffer}));
	EXPECT_TRUE(follows({StoreImage0, ReadImage2})); // Written elsewhere, maybe the same memory.
	EXPECT_TRUE(follows({StoreImage2, ReadImage2}));
	EXPECT_FALSE(follows({ReadImage2, StoreImage2}));
	EXPECT_TRUE(follows({ReadImage2, StoreImage2}, true));
	EXPECT_FALSE(follows({StoreBuffer, ReadImage2}));
	EXPECT_TRUE(follows({StoreBuffer, LoadAddress}));
	EXPECT_TRUE(follows({AddBuffer, AddBuffer}));
	EXPECT_FALSE(follows({LoadBuffer, LoadAddress, AddBuffer}));
}

// S_WQM of a compare, then the bit of the lane, as the translator writes it, with one thing changed.
TEST(LaneMoves, StayInHalvesOnlyAsMasksOfQuads) {
	enum class Flaw { None, OtherWord, WordUsed, LaneUsed, RowMask, Scan };
	const auto stays = [](Flaw flaw) {
		Program program;
		program.stage = Libs::Graphics::ShaderType::Compute;
		auto& block   = *program.blocks.emplace_back(
		    program.block_storage.emplace_back(std::make_unique<Block>()).get());
		const auto emit = [&](Op op, std::initializer_list<Value> args) {
			return Value(&block.AppendNewInst(op, args));
		};
		const auto lane = emit(Op::LaneId, {});
		const auto mask = emit(Op::Ballot, {Value(true)});
		const auto low  = emit(Op::CompositeExtractU32x4, {mask, Value(0u)});
		const auto high = emit(Op::CompositeExtractU32x4, {mask, Value(flaw == Flaw::OtherWord ? 2u : 1u)});
		if (flaw == Flaw::Scan) emit(Op::FindILsb32, {low});
		const auto wqm  = emit(Op::WqmU64, {emit(Op::CompositeConstructU64, {low, high})});
		const auto word = emit(Op::SelectU32, {emit(Op::ULessThan32, {lane, Value(32u)}),
		                                       emit(Op::CompositeExtractU64, {wqm, Value(0u)}),
		                                       emit(Op::CompositeExtractU64, {wqm, Value(1u)})});
		if (flaw == Flaw::WordUsed) emit(Op::BitCount32, {emit(Op::CompositeExtractU64, {wqm, Value(0u)})});
		const auto bit = emit(Op::ShiftRightLogical32, {word, emit(Op::BitwiseAnd32, {lane, Value(31u)})});
		if (flaw == Flaw::LaneUsed) emit(Op::IAdd32, {lane, bit});
		DppMoveFlags flags {.control = 0x128u};
		if (flaw == Flaw::RowMask) flags.row_mask = 1u;
		block.AppendNewInst(Op::DppMoveU32, {bit, Value(true)}).SetFlags(flags);
		return LaneMovesStayInHalves(program);
	};
	EXPECT_TRUE(stays(Flaw::None));
	for (const auto flaw: {Flaw::OtherWord, Flaw::WordUsed, Flaw::LaneUsed, Flaw::RowMask, Flaw::Scan}) {
		EXPECT_FALSE(stays(flaw)) << static_cast<int>(flaw);
	}
}

TEST(WaveBarriers, StandBetweenAccessesOfDifferentLanes) {
	Program program;
	program.stage     = Libs::Graphics::ShaderType::Compute;
	program.wave_size = 64u;
	program.memory_info.resize(1u);
	program.memory_info[0].kind = ResourceKind::Lds;
	const auto add = [&]() -> Block& {
		program.block_storage.push_back(std::make_unique<Block>());
		program.blocks.push_back(program.block_storage.back().get());
		return *program.blocks.back();
	};
	const auto store = [](Block& block, Value address) -> const Inst* {
		return &block.AppendNewInst(Op::WriteSharedU32, {address, Value(1u), Value(true)});
	};
	const auto load = [](Block& block, Value address) -> const Inst* {
		return &block.AppendNewInst(Op::LoadSharedU32, {address, Value(true)});
	};
	auto &entry = add(), &loop = add(), &after = add();
	const auto lane = Value(&entry.AppendNewInst(Op::LaneId));
	const auto slot = Value(&entry.AppendNewInst(Op::ShiftLeftLogical32, {lane, Value(2u)}));
	const auto high = Value(&entry.AppendNewInst(Op::IAdd32, {slot, Value(256u)}));
	// A spill, then a store and a load of the same block.
	store(entry, slot);
	load(entry, slot);
	store(entry, Value(0u));
	const auto* same_block = load(entry, Value(4u));
	store(entry, Value(8u));
	entry.AddBranch(&loop);
	// The barrier for these loads comes before the loop, and spills need none.
	load(loop, Value(8u));
	store(loop, high);
	load(loop, high);
	loop.AddBranch(&loop);
	loop.AddBranch(&after);
	const auto* overwrites = store(after, Value(8u));
	after.AppendNewInst(Op::Barrier);
	load(after, Value(8u));
	const auto barriers = FindWaveBarriers(program);
	EXPECT_TRUE(barriers.at_end == std::unordered_set<const Block*>({&entry}));
	EXPECT_EQ(barriers.before.size(), 3u);
	EXPECT_TRUE(barriers.before.contains(same_block));
	EXPECT_TRUE(barriers.before.contains(overwrites));
}

} // namespace

int main(int argc, char** argv) {
	testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
