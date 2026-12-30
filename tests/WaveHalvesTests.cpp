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
	Vote(head, exec, body, after);
	Jump(body, after);
	EXPECT_FALSE(LanesIgnoreGrouping(blocks));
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

} // namespace

int main(int argc, char** argv) {
	testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
