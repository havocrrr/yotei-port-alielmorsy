#include "graphics/shader/recompiler/ir/passes/WaveHalves.h"

#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <algorithm>
#include <array>
#include <initializer_list>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::IR {
namespace {

constexpr uint32_t None = UINT32_MAX;

// Constant for one lane during the whole dispatch.
bool IsInput(const Inst& inst) {
	switch (inst.GetOpcode()) {
		case ValueOpcode::GetUserData:
		case ValueOpcode::GetDispatchThreadExtent:
		case ValueOpcode::GetShaderBase:
		case ValueOpcode::GetBuiltin:
		case ValueOpcode::GetSrtResource:
		case ValueOpcode::ReadConst: return true;
		default: return false;
	}
}

// Follows from the operands alone.
bool IsPure(ValueOpcode op) {
	// From BitCastU16F16 to FPFract64 the opcode list holds only arithmetic, apart from these.
	return (op >= ValueOpcode::BitCastU16F16 && op <= ValueOpcode::FPFract64 &&
	        op != ValueOpcode::DppMoveU32 && op != ValueOpcode::DppUpdateU32 &&
	        op != ValueOpcode::WqmU64) ||
	       op == ValueOpcode::SelectU32 || op == ValueOpcode::Identity;
}

bool IsSelect(ValueOpcode op) {
	return op == ValueOpcode::SelectU1 || op == ValueOpcode::SelectU32 ||
	       op == ValueOpcode::SelectF32 || op == ValueOpcode::SelectF64;
}

bool IsLogic(ValueOpcode op) {
	return op == ValueOpcode::LogicalAnd || op == ValueOpcode::LogicalOr ||
	       op == ValueOpcode::LogicalNot || op == ValueOpcode::LogicalXor || IsSelect(op);
}

// What a lane knows of a value: not computed yet, equal to `value`, or anything.
struct Fact {
	enum class Kind : uint8_t { Unreached, Known, Any } kind = Kind::Unreached;
	Value value;

	static Fact Of(Value value) { return {Kind::Known, value}; }
	static Fact Anything() { return {Kind::Any, {}}; }
	[[nodiscard]] bool Is(bool expected) const {
		return kind == Kind::Known && value == Value(expected);
	}
	bool operator==(const Fact& other) const {
		return kind == other.kind && (kind != Kind::Known || value == other.value);
	}
};

Fact Meet(const Fact& a, const Fact& b) {
	if (a.kind == Fact::Kind::Unreached) return b;
	if (b.kind == Fact::Kind::Unreached) return a;
	return a == b ? a : Fact::Anything();
}

// The result of a logic operation or select, or `other` if the facts do not decide it.
template <typename Arg> Fact Fold(ValueOpcode op, Arg&& arg, const Fact& other) {
	using Kind   = Fact::Kind;
	const auto a = arg(0);
	if (op == ValueOpcode::LogicalNot) {
		if (a.Is(false)) return Fact::Of(Value(true));
		if (a.Is(true)) return Fact::Of(Value(false));
		return a.kind == Kind::Unreached ? a : other;
	}
	const auto b = arg(1);
	if (IsSelect(op)) {
		const auto c = arg(2);
		if (a.kind == Kind::Unreached) return a;
		if (a.Is(true)) return b;
		if (a.Is(false)) return c;
		if (b.kind == Kind::Unreached || c.kind == Kind::Unreached) return {};
		return b == c && b.kind == Kind::Known ? b : other;
	}
	if (op != ValueOpcode::LogicalXor) {
		const bool absorbing = op == ValueOpcode::LogicalOr;
		if (a.Is(absorbing) || b.Is(absorbing)) return Fact::Of(Value(absorbing));
		if (a.Is(!absorbing)) return b;
		if (b.Is(!absorbing)) return a;
		if (a.kind != Kind::Unreached && a == b && a.kind == Kind::Known) return a;
	} else {
		if (a.Is(false)) return b;
		if (b.Is(false)) return a;
	}
	return a.kind == Kind::Unreached || b.kind == Kind::Unreached ? Fact {} : other;
}

// The same in every lane of the wave, whatever the operands are.
bool IsOfWholeWave(ValueOpcode op) {
	return op == ValueOpcode::ReadFirstLane || op == ValueOpcode::ReadLane ||
	       op == ValueOpcode::Ballot || op == ValueOpcode::SubgroupReduceU32;
}

bool IsHandle(ValueOpcode op) {
	return op == ValueOpcode::GetBufferResource || op == ValueOpcode::GetBufferResourceIndex ||
	       op == ValueOpcode::GetAddressResource || op == ValueOpcode::GetImageResource ||
	       op == ValueOpcode::GetSamplerResource;
}

class Graph {
public:
	// `waves`: the program of the blocks, if operations on whole waves count as equal in all lanes.
	// `agreed`: votes that all live lanes agree on.
	explicit Graph(const BlockList& list, const Program* waves = nullptr,
	               std::unordered_set<const Inst*> agreed = {})
	    : blocks(list), m_waves(waves), m_agreed(std::move(agreed)) {
		for (uint32_t i = 0; i < blocks.size(); i++) {
			m_index.emplace(blocks[i], i);
			for (const auto& inst: *blocks[i]) {
				m_insts.emplace(&inst, static_cast<uint32_t>(m_insts.size()));
			}
		}
		FindDominators();
		FindVarying();
	}

	[[nodiscard]] uint32_t Index(const Block* block) const { return m_index.at(block); }
	[[nodiscard]] uint32_t Index(const Inst* inst) const { return m_insts.at(inst); }
	[[nodiscard]] size_t   InstCount() const { return m_insts.size(); }
	[[nodiscard]] uint32_t Order(uint32_t block) const { return m_order[block]; }
	[[nodiscard]] uint32_t Dominator(uint32_t block) const { return m_idom[block]; }

	[[nodiscard]] bool Dominates(uint32_t dominator, uint32_t block) const {
		while (m_order[block] != None && m_order[block] > m_order[dominator]) block = m_idom[block];
		return block == dominator;
	}

	// Whether lanes of one wave can hold different values.
	[[nodiscard]] bool Varies(Value value) const {
		value = value.Resolve();
		return !value.IsImmediate() && m_varying[Index(value.TryInstruction())];
	}

	const BlockList& blocks;

private:
	void FindDominators() {
		m_order.assign(blocks.size(), None);
		m_idom.assign(blocks.size(), None);
		std::vector<uint32_t>                    postorder;
		std::vector<std::pair<uint32_t, size_t>> path {{0u, 0u}};
		std::vector<bool>                        seen(blocks.size());
		seen[0] = true;
		while (!path.empty()) {
			auto& [block, next]   = path.back();
			const auto successors = blocks[block]->ImmSuccessors();
			if (next == successors.size()) {
				postorder.push_back(block);
				path.pop_back();
				continue;
			}
			const auto successor = Index(successors[next++]);
			if (!seen[successor]) {
				seen[successor] = true;
				path.emplace_back(successor, 0u);
			}
		}
		std::ranges::reverse(postorder);
		for (uint32_t i = 0; i < postorder.size(); i++) m_order[postorder[i]] = i;
		m_idom[0] = 0;
		for (bool changed = true; changed;) {
			changed = false;
			for (const auto block: postorder) {
				if (block == 0) continue;
				uint32_t dominator = None;
				for (const auto* predecessor: blocks[block]->ImmPredecessors()) {
					auto other = Index(predecessor);
					if (m_idom[other] == None) continue;
					if (dominator == None) dominator = other;
					while (dominator != other) {
						auto& later = m_order[dominator] > m_order[other] ? dominator : other;
						later       = m_idom[later];
					}
				}
				changed |= std::exchange(m_idom[block], dominator) != dominator;
			}
		}
	}

	// Equal in all lanes if the operands are.
	[[nodiscard]] bool FollowsScalars(const Inst& inst) const {
		const auto op = inst.GetOpcode();
		return IsHandle(op) || op == ValueOpcode::ReadConstBuffer ||
		       (op == ValueOpcode::LoadAddressU32 &&
		        m_waves->memory_info[inst.Flags<MemoryFlags>().index].kind ==
		            ResourceKind::ScalarAddress);
	}

	void FindVarying() {
		m_varying.assign(m_insts.size(), false);
		std::vector<const Inst*> pending;
		const auto               mark = [&](const Inst* inst) {
			auto varying = m_varying[Index(inst)];
			if (!varying) {
				varying = true;
				pending.push_back(inst);
			}
		};
		for (const auto* block: blocks) {
			for (const auto& inst: *block) {
				const auto op     = inst.GetOpcode();
				bool       shared = IsPure(op) || op == ValueOpcode::Phi ||
				              op == ValueOpcode::ConditionRef || IsInput(inst);
				if (op == ValueOpcode::GetBuiltin) {
					const auto kind = inst.Arg(0).Resolve();
					shared = kind.IsImmediate() &&
					         (kind.U32() == static_cast<uint32_t>(StageInputKind::WorkgroupId) ||
					          kind.U32() == static_cast<uint32_t>(StageInputKind::NumWorkgroups));
				}
				if (m_waves != nullptr) shared |= IsOfWholeWave(op) || FollowsScalars(inst);
				if (!shared) mark(&inst);
			}
		}
		// The vote of a varying predicate depends on who takes part, so it varies as well.
		while (!pending.empty()) {
			const auto* inst = pending.back();
			pending.pop_back();
			for (const auto& use: inst->Uses()) {
				if (m_waves != nullptr && IsOfWholeWave(use.user->GetOpcode())) continue;
				if (m_agreed.contains(use.user)) continue;
				if (m_insts.contains(use.user)) mark(use.user);
			}
		}
	}

	const Program*                             m_waves;
	std::unordered_set<const Inst*>            m_agreed;
	std::unordered_map<const Block*, uint32_t> m_index;
	std::unordered_map<const Inst*, uint32_t>  m_insts;
	std::vector<uint32_t>                      m_order; // Reverse postorder; None if unreachable.
	std::vector<uint32_t>                      m_idom;
	std::vector<bool>                          m_varying;
};

// Follows a lane whose own `predicate` is false from `branch` through the code behind `target` until
// it reaches `skip`. A value from before the branch stands for what it held at the branch. If the branch does
// not lead to `skip` itself, the lane must arrive with the same values on all ways there.
class Bystander {
public:
	Bystander(const Graph& graph, uint32_t branch, uint32_t target, uint32_t skip, Value predicate)
	    : m_graph(graph), m_branch(branch), m_target(target), m_skip(skip),
	      m_inside(graph.blocks.size()) {
		Assume(predicate, false);
	}

	bool GetsNothing() { return WhyNot() == nullptr; }

	// What the lane gets after all, or null.
	const char* WhyNot() {
		m_arrives = FindRegion();
		if (!m_arrives) return "the code can end without coming to where a lane goes that skips it";
		m_facts.resize(m_graph.InstCount());
		for (bool changed = true; changed;) {
			changed = false;
			for (const auto block: m_region) {
				for (const auto& inst: *m_graph.blocks[block]) {
					auto&      fact = m_facts[m_graph.Index(&inst)];
					const auto next = Meet(fact, Evaluate(inst, block));
					if (next == fact) continue;
					fact    = next;
					changed = true;
				}
			}
		}
		if (std::ranges::any_of(m_region, [&](auto block) { return Writes(block); })) {
			return "a lane that skips the code writes in it";
		}
		return ArrivesUnchanged() ? nullptr : "a value differs for a lane that skips the code";
	}

	// Whether all ways through the code lead to `skip`. After GetsNothing.
	[[nodiscard]] bool Arrives() const { return m_arrives; }
	// Whether the block is behind `target` and in front of `skip`. After GetsNothing.
	[[nodiscard]] bool Inside(uint32_t block) const { return m_inside[block]; }

private:
	void Assume(Value value, bool is) {
		value            = value.Resolve();
		const auto* inst = value.TryInstruction();
		if (inst == nullptr || !m_known.emplace(inst, is).second) return;
		const auto op = inst->GetOpcode();
		if (op == ValueOpcode::LogicalNot) Assume(inst->Arg(0), !is);
		if (op == (is ? ValueOpcode::LogicalAnd : ValueOpcode::LogicalOr)) {
			Assume(inst->Arg(0), is);
			Assume(inst->Arg(1), is);
		}
	}

	// The blocks between target and skip in reverse postorder, the branch included if it is in a loop.
	bool FindRegion() {
		std::vector<uint32_t> pending {m_target};
		m_inside[m_target] = true;
		while (!pending.empty()) {
			const auto block = pending.back();
			pending.pop_back();
			m_region.push_back(block);
			const auto successors = m_graph.blocks[block]->ImmSuccessors();
			if (successors.empty()) return false; // The skipping lane would go on.
			for (const auto* successor: successors) {
				const auto next = m_graph.Index(successor);
				if (next == m_skip || m_inside[next]) continue;
				m_inside[next] = true;
				pending.push_back(next);
			}
		}
		std::ranges::sort(m_region, {}, [&](auto block) { return m_graph.Order(block); });
		return true;
	}

	// The value held at the branch.
	Value AtBranch(Value value) {
		value            = value.Resolve();
		const auto* inst = value.TryInstruction();
		if (inst == nullptr) return value;
		if (const auto known = m_known.find(inst); known != m_known.end()) return Value(known->second);
		if (const auto found = m_at_branch.find(inst); found != m_at_branch.end()) return found->second;
		if (IsLogic(inst->GetOpcode())) {
			const auto fact = Fold(
			    inst->GetOpcode(), [&](size_t i) { return Fact::Of(AtBranch(inst->Arg(i))); },
			    Fact::Of(value));
			value = fact.value;
		}
		return m_at_branch[inst] = value;
	}

	// Whether the start of `block` can still see what `definition` computed before the branch.
	bool SeesOld(uint32_t definition, uint32_t block) {
		const auto [found, inserted] = m_sees_old.try_emplace(definition);
		auto& reached                = found->second;
		if (inserted) {
			reached.resize(m_graph.blocks.size());
			std::vector<uint32_t> pending;
			const auto            visit = [&](uint32_t next) {
				if (next == definition || !m_inside[next] || reached[next]) return;
				reached[next] = true;
				pending.push_back(next);
			};
			visit(m_target);
			while (!pending.empty()) {
				const auto* from = m_graph.blocks[pending.back()];
				pending.pop_back();
				for (const auto* successor: from->ImmSuccessors()) visit(m_graph.Index(successor));
			}
		}
		return reached[block];
	}

	// The value as `block` of the region sees it.
	Fact Seen(Value value, uint32_t block) {
		value            = value.Resolve();
		const auto* inst = value.TryInstruction();
		if (inst == nullptr) return Fact::Of(value);
		const auto definition = m_graph.Index(inst->Parent());
		if (!m_inside[definition]) return Fact::Of(AtBranch(value));
		const auto& fact = m_facts[m_graph.Index(inst)];
		return definition != block && m_graph.Dominates(definition, m_branch) &&
		               SeesOld(definition, block)
		           ? Meet(fact, Fact::Of(AtBranch(value)))
		           : fact;
	}

	Fact Evaluate(const Inst& inst, uint32_t block) {
		const auto op = inst.GetOpcode();
		if (op == ValueOpcode::Phi) {
			Fact result;
			for (size_t i = 0; i < inst.NumArgs(); i++) {
				const auto from = m_graph.Index(inst.PhiBlock(i));
				if (from == m_branch && block == m_target) {
					result = Meet(result, Fact::Of(AtBranch(inst.Arg(i))));
				}
				if (m_inside[from]) result = Meet(result, Seen(inst.Arg(i), from));
			}
			return result;
		}
		const auto arg = [&](size_t i) { return Seen(inst.Arg(i), block); };
		if (IsLogic(op)) {
			const auto fact = Fold(op, arg, Fact::Anything());
			if (fact.kind != Fact::Kind::Any) return fact;
		}
		// The same operands give the value the lane already had.
		bool same = (IsPure(op) || IsInput(inst)) && m_graph.Dominates(block, m_branch);
		for (size_t i = 0; i < inst.NumArgs(); i++) {
			const auto fact = arg(i);
			if (fact.kind == Fact::Kind::Unreached) return fact;
			same = same && fact == Fact::Of(AtBranch(inst.Arg(i)));
		}
		return same ? Fact::Of(AtBranch(Value(const_cast<Inst*>(&inst)))) : Fact::Anything();
	}

	bool Writes(uint32_t block) {
		return std::ranges::any_of(*m_graph.blocks[block], [&](const Inst& inst) {
			const auto op = inst.GetOpcode();
			if (!inst.MayHaveSideEffects() || op == ValueOpcode::Reference ||
			    op == ValueOpcode::ReferenceU32 || op == ValueOpcode::StoreCompletion) {
				return false;
			}
			// Memory operations take the lane's EXEC last.
			const auto last = inst.NumArgs();
			return last == 0 || inst.Arg(last - 1).GetType() != Type::U1 ||
			       !Seen(inst.Arg(last - 1), block).Is(false);
		});
	}

	bool ArrivesUnchanged() {
		std::vector<uint32_t> exits;
		for (const auto block: m_region) {
			for (const auto* successor: m_graph.blocks[block]->ImmSuccessors()) {
				if (m_graph.Index(successor) == m_skip) exits.push_back(block);
			}
		}
		const auto unchanged = [&](Value value, Value expected, uint32_t exit) {
			const auto fact = Seen(value, exit);
			return fact.kind == Fact::Kind::Unreached || fact == Fact::Of(AtBranch(expected));
		};
		for (const auto& phi: *m_graph.blocks[m_skip]) {
			if (phi.GetOpcode() != ValueOpcode::Phi) break;
			Fact arrived;
			for (size_t i = 0; i < phi.NumArgs(); i++) {
				const auto from = m_graph.Index(phi.PhiBlock(i));
				if (from == m_branch) arrived = Meet(arrived, Fact::Of(AtBranch(phi.Arg(i))));
				if (m_inside[from]) arrived = Meet(arrived, Seen(phi.Arg(i), from));
			}
			if (arrived.kind == Fact::Kind::Any) return false;
		}
		const auto ways  = m_graph.blocks[m_branch]->ImmSuccessors();
		const bool skips = std::ranges::find(ways, m_graph.blocks[m_skip]) != ways.end();
		// Values that are used after the code, which are those of a loop around the branch if the lane can skip.
		for (const auto block: m_region) {
			if (skips && !m_graph.Dominates(block, m_branch)) continue;
			for (const auto& inst: *m_graph.blocks[block]) {
				const bool leaves = std::ranges::any_of(inst.Uses(), [&](const Use& use) {
					const auto* user = use.user;
					const auto* at   = user->GetOpcode() == ValueOpcode::Phi
					                       ? user->PhiBlock(use.operand)
					                       : user->Parent();
					return at != nullptr && !m_inside[m_graph.Index(at)];
				});
				const Value value(const_cast<Inst*>(&inst));
				if (leaves && !std::ranges::all_of(exits, [&](auto exit) {
					    return skips ? unchanged(value, value, exit) : Seen(value, exit).kind != Fact::Kind::Any;
				    })) {
					return false;
				}
			}
		}
		return true;
	}

	const Graph&                                      m_graph;
	uint32_t                                          m_branch;
	uint32_t                                          m_target;
	uint32_t                                          m_skip;
	bool                                              m_arrives = false;
	std::vector<bool>                                 m_inside;
	std::vector<uint32_t>                             m_region;
	std::vector<Fact>                                 m_facts; // By instruction, for the region.
	std::unordered_map<const Inst*, bool>             m_known;
	std::unordered_map<const Inst*, Value>            m_at_branch;
	std::unordered_map<uint32_t, std::vector<bool>>   m_sees_old;
};

bool IsVote(const Inst& inst) {
	if (inst.GetOpcode() != ValueOpcode::ConditionRef) return false;
	const auto kind = inst.Flags<CFG::BranchCondition>();
	return kind == CFG::BranchCondition::ExecNonZero || kind == CFG::BranchCondition::VccNonZero ||
	       kind == CFG::BranchCondition::SccNonZero;
}

// A vote that decides a branch, and where the wave goes after a yes and after a no.
struct Vote {
	Inst*    inst   = nullptr;
	uint32_t target = None;
	uint32_t skip   = None;
};

std::optional<Vote> VoteOf(const Graph& graph, const Block& block) {
	const auto& terminator = block.terminator;
	if (terminator.true_block == nullptr || terminator.false_block == nullptr) return {};
	Vote vote {block.Condition().Resolve().TryInstruction(), graph.Index(terminator.true_block),
	           graph.Index(terminator.false_block)};
	while (vote.inst != nullptr && vote.inst->GetOpcode() == ValueOpcode::LogicalNot) {
		std::swap(vote.target, vote.skip);
		vote.inst = vote.inst->Arg(0).Resolve().TryInstruction();
	}
	if (vote.inst == nullptr || !IsVote(*vote.inst)) return {};
	return vote;
}

const char* WhyNotNothing(const Graph& graph, uint32_t branch, const Vote& vote) {
	return Bystander(graph, branch, vote.target, vote.skip, vote.inst->Arg(0)).WhyNot();
}
bool GetsNothing(const Graph& graph, uint32_t branch, const Vote& vote) {
	return WhyNotNothing(graph, branch, vote) == nullptr;
}

bool DecidesOnlyBranches(const Inst& vote) {
	std::vector<const Inst*> flags {&vote};
	for (size_t i = 0; i < flags.size(); i++) {
		for (const auto& use: flags[i]->Uses()) {
			const auto op = use.user->GetOpcode();
			if (op == ValueOpcode::Reference) continue;
			if (op != ValueOpcode::LogicalNot && op != ValueOpcode::Identity && op != ValueOpcode::Phi &&
			    op != ValueOpcode::LogicalAnd && op != ValueOpcode::LogicalOr) {
				return false;
			}
			if (std::ranges::find(flags, use.user) == flags.end()) flags.push_back(use.user);
		}
	}
	return true;
}

// Whether a lane in which `value` is true is sure to have been one in which `condition` was.
class Implication {
public:
	Implication(const Graph& graph, const Inst& condition)
	    : m_graph(graph), m_condition(condition), m_from(graph.Index(condition.Parent())) {}

	bool Holds(Value value) {
		value            = value.Resolve();
		const auto* inst = value.TryInstruction();
		if (inst == nullptr) return value == Value(false);
		if (inst == &m_condition) return true;
		// Past its block, no value is left of an earlier round in which the condition was another one.
		if (!m_graph.Dominates(m_from, m_graph.Index(inst->Parent()))) return false;
		if (inst->GetOpcode() == ValueOpcode::LogicalAnd) return Holds(inst->Arg(0)) || Holds(inst->Arg(1));
		if (inst->GetOpcode() != ValueOpcode::Phi || std::ranges::find(m_refuted, inst) != m_refuted.end()) {
			return false;
		}
		if (std::ranges::find(m_assumed, inst) != m_assumed.end()) return true; // By the round before.
		const auto size = m_assumed.size();
		m_assumed.push_back(inst);
		for (size_t i = 0; i < inst->NumArgs(); i++) {
			if (Holds(inst->Arg(i))) continue;
			m_assumed.resize(size);
			m_refuted.push_back(inst);
			return false;
		}
		return true;
	}

private:
	const Graph&             m_graph;
	const Inst&              m_condition;
	uint32_t                 m_from;
	std::vector<const Inst*> m_assumed;
	std::vector<const Inst*> m_refuted;
};

// Whether the lanes in which `live` is true all have the same `value`, if any of them has it.
bool AgreesWhereLive(const Graph& waves, Value live, Value value) {
	value            = value.Resolve();
	const auto* inst = value.TryInstruction();
	if (inst == nullptr || !waves.Varies(value) || Implication(waves, *inst).Holds(live)) return true;
	return inst->GetOpcode() == ValueOpcode::LogicalAnd && AgreesWhereLive(waves, live, inst->Arg(0)) &&
	       AgreesWhereLive(waves, live, inst->Arg(1));
}

// The votes on a condition that is the same in all live lanes, where a vote before made sure that there are
// some. S_CBRANCH_VCCNZ on a compare of scalars, which the guest made with a vector instruction.
std::unordered_set<const Inst*> FindAgreedVotes(const Graph& waves) {
	const auto agreed = [&](uint32_t block, const Inst& vote) {
		while (waves.Dominator(block) != None && waves.Dominator(block) != block) {
			const auto before = waves.Dominator(block);
			const auto live   = VoteOf(waves, *waves.blocks[before]);
			if (live && live->target == block && live->skip != block &&
			    waves.blocks[block]->ImmPredecessors().size() == 1u &&
			    AgreesWhereLive(waves, live->inst->Arg(0), vote.Arg(0))) {
				return true;
			}
			block = before;
		}
		return false;
	};
	std::unordered_set<const Inst*> result;
	for (uint32_t i = 0; i < waves.blocks.size(); i++) {
		for (const auto& inst: *waves.blocks[i]) {
			if (IsVote(inst) && waves.Varies(inst.Arg(0)) && agreed(i, inst)) result.insert(&inst);
		}
	}
	return result;
}

// The condition of the branch of `at` if control comes from `from`, where the votes of the guest have become
// flags that are tested later.
class Arrival {
public:
	Arrival(const Graph& graph, const Block& at, const Block& from) : m_graph(graph), m_at(at), m_from(from) {
		const auto& terminator = from.terminator;
		if (terminator.kind != CFG::TerminatorKind::ConditionalBranch ||
		    terminator.true_block == terminator.false_block) {
			return;
		}
		m_is_decided = terminator.true_block == &at;
		m_decided    = from.Condition().Resolve().TryInstruction();
		while (m_decided != nullptr && m_decided->GetOpcode() == ValueOpcode::LogicalNot) {
			m_is_decided = !m_is_decided;
			m_decided    = m_decided->Arg(0).Resolve().TryInstruction();
		}
	}

	// Whether the wave takes the same way however its lanes are grouped, as far as lanes notice.
	bool IsHarmless() {
		if (&m_at == &m_from) return false;
		if (Is(m_at.Condition(), false)) return true;
		if (!m_fits) return false;
		if (m_votes.empty()) return true;
		if (m_from.terminator.kind != CFG::TerminatorKind::Branch ||
		    std::ranges::any_of(m_votes, [&](const Inst* vote) { return vote != m_votes[0]; })) {
			return false;
		}
		// Up to the first block that all ways lead to.
		const auto            branch = m_graph.Index(&m_from), target = m_graph.Index(&m_at);
		std::vector<uint32_t> later;
		for (uint32_t block = 0; block < m_graph.blocks.size(); block++) {
			if (m_graph.Order(block) != None && m_graph.Order(block) > m_graph.Order(target)) later.push_back(block);
		}
		std::ranges::sort(later, {}, [&](uint32_t block) { return m_graph.Order(block); });
		for (const auto skip: later) {
			Bystander lane(m_graph, branch, target, skip, m_votes[0]->Arg(0));
			if (lane.GetsNothing()) return true;
			if (lane.Arrives()) return false;
		}
		return false;
	}

private:
	// The value if it is known, else notes the votes it depends on. `before`: at the end of `from`.
	std::optional<bool> Is(Value value, bool before) {
		value            = value.Resolve();
		const auto* inst = value.TryInstruction();
		if (inst == nullptr) return value.U1();
		if (inst == m_decided) return m_is_decided;
		const auto op = inst->GetOpcode();
		if (op == ValueOpcode::Phi && !before && inst->Parent() == &m_at) {
			for (size_t i = 0; i < inst->NumArgs(); i++) {
				if (inst->PhiBlock(i) == &m_from) return Is(inst->Arg(i), true);
			}
		} else if (op == ValueOpcode::LogicalNot) {
			const auto is = Is(inst->Arg(0), before);
			return is ? std::optional(!*is) : std::nullopt;
		} else if (op == ValueOpcode::LogicalAnd || op == ValueOpcode::LogicalOr) {
			const bool absorbing = op == ValueOpcode::LogicalOr;
			const auto votes     = m_votes.size();
			const bool fits      = m_fits;
			const auto a = Is(inst->Arg(0), before), b = Is(inst->Arg(1), before);
			if (a == absorbing || b == absorbing) {
				m_votes.resize(votes);
				m_fits = fits;
				return absorbing;
			}
			return a && b ? std::optional(!absorbing) : std::nullopt;
		}
		if (!m_graph.Varies(value) || op == ValueOpcode::UndefU1) return std::nullopt;
		if (IsVote(*inst) && inst->Parent() == &m_from) {
			m_votes.push_back(inst);
		} else {
			m_fits = false;
		}
		return std::nullopt;
	}

	const Graph&             m_graph;
	const Block&             m_at;
	const Block&             m_from;
	const Inst*              m_decided    = nullptr; // What the branch of `from` tells.
	bool                     m_is_decided = false;
	std::vector<const Inst*> m_votes;
	bool                     m_fits = true;
};

Inst* Producer(Value value, ValueOpcode op) {
	auto* inst = value.Resolve().TryInstruction();
	return inst != nullptr && inst->GetOpcode() == op ? inst : nullptr;
}

// Whether `value` is `truth` in every lane in which `given` is `is`.
bool Follows(Value given, bool is, Value value, bool truth) {
	given            = given.Resolve();
	const auto* inst = given.TryInstruction();
	if (inst == nullptr) return false;
	if (given == value.Resolve()) return is == truth;
	const auto op = inst->GetOpcode();
	if (op == ValueOpcode::LogicalNot) return Follows(inst->Arg(0), !is, value, truth);
	return op == (is ? ValueOpcode::LogicalAnd : ValueOpcode::LogicalOr) &&
	       (Follows(inst->Arg(0), is, value, truth) || Follows(inst->Arg(1), is, value, truth));
}

Block::iterator PlaceOf(Inst& inst) {
	return std::ranges::find_if(*inst.Parent(), [&](const Inst& other) { return &other == &inst; });
}

// left = EXEC
// do {
//     key    = piece[first lane of left]
//     served = EXEC && piece == key
//     if (any lane served) { ... }
//     left  &= ~served
// } while (left != 0)
//
// Every lane is served once, in the round whose key is its own piece. It ends with the same values in
// any order of rounds if the others leave it as it is, and if its own depends only on the key, on the
// lane and on what was there before the loop.
//
// A thread that has no lane left, as none was in EXEC, still runs the first round up to the branch
// around the work, with a key that may be anything. Threads leave the loop after different rounds and
// are together again only at its merge block, so no operation between them may come before that.
class PieceLoop {
public:
	PieceLoop(const Graph& graph, Inst& key): m_graph(graph), m_key(key) {}

	// Whether the key comes from the first lane of a mask that changes in a loop.
	bool Found() {
		const auto* lane  = Producer(m_key.Arg(1), ValueOpcode::BitwiseAnd32);
		const auto* first = lane != nullptr ? Producer(lane->Arg(0), ValueOpcode::UMin32) : nullptr;
		if (first == nullptr || lane->Arg(1).Resolve() != Value(63u)) return false;
		const auto* low   = Producer(first->Arg(0), ValueOpcode::FindILsb32);
		const auto* above = Producer(first->Arg(1), ValueOpcode::BitwiseOr32);
		const auto* high = above != nullptr ? Producer(above->Arg(0), ValueOpcode::FindILsb32) : nullptr;
		if (low == nullptr || high == nullptr || above->Arg(1).Resolve() != Value(32u)) return false;
		m_left = {Producer(low->Arg(0), ValueOpcode::Phi), Producer(high->Arg(0), ValueOpcode::Phi)};
		if (m_left[0] == nullptr || m_left[1] == nullptr ||
		    m_left[0]->Parent() != m_left[1]->Parent()) {
			return false;
		}
		m_mask = {lane, first, low, above, high, m_left[0], m_left[1]};
		return FindBlocks();
	}

	// Why the loop has to stay as it is, or nothing.
	const char* Refusal() {
		if (!ServesEqualPieces()) return "another mask or compare";
		if (!StartsWithExec()) return "the mask may differ from EXEC at the start";
		if (!EndsWithMask()) return "the mask has another use";
		if (!FindBranch()) return "no branch around the work";
		Bystander work(m_graph, m_branch, m_work.target, m_work.skip, m_work.inst->Arg(0));
		if (!work.GetsNothing()) return "the work changes lanes of other pieces";
		for (uint32_t i = 0; i < m_inside.size(); i++) {
			if (!work.Inside(i) && i != m_work.skip) continue;
			if (!m_inside[i] || i == m_header || i == m_branch) return "the work leaves the loop";
			for (const auto* predecessor: m_graph.blocks[i]->ImmPredecessors()) {
				const auto from = m_graph.Index(predecessor);
				if (from != m_branch && !work.Inside(from)) return "a way past the branch around the work";
			}
		}
		if (!RoundsKeepOthers()) return "a round changes lanes of other pieces";
		for (uint32_t i = 0; i < m_inside.size(); i++) {
			if (!m_inside[i]) continue;
			if (m_graph.blocks[i]->terminator.loop_header && i != m_header && !work.Inside(i)) {
				return "a loop beside the work";
			}
			for (const auto& inst: *m_graph.blocks[i]) {
				if (const auto* why = Refusal(inst, work.Inside(i)); why != nullptr) return why;
			}
			if (const auto* why = BranchRefusal(i); why != nullptr) return why;
		}
		return nullptr;
	}

	void Split() {
		auto& left = *m_left[0]->Parent()->PrependNewInst(m_left[0]->Parent()->begin(), ValueOpcode::Phi);
		left.SetFlags(Type::U1);
		const auto at      = PlaceOf(*m_next[0]);
		auto&      block   = *m_next[0]->Parent();
		auto&      others  = *block.PrependNewInst(at, ValueOpcode::LogicalNot, {m_served});
		auto&      next    = *block.PrependNewInst(at, ValueOpcode::LogicalAnd,
		                                           {Value(&left), Value(&others)});
		for (size_t i = 0; i < m_left[0]->NumArgs(); i++) {
			auto* from = m_left[0]->PhiBlock(i);
			left.AddPhiOperand(from, m_graph.Index(from) == m_latch ? Value(&next) : m_exec);
		}
		std::vector<Inst*> votes;
		for (uint32_t i = 0; i < m_inside.size(); i++) {
			if (!m_inside[i]) continue;
			for (auto& inst: *m_graph.blocks[i]) {
				if (inst.GetOpcode() == ValueOpcode::ConditionRef) votes.push_back(&inst);
			}
		}
		const auto replace = [](Inst& inst, ValueOpcode op, std::initializer_list<Value> args) {
			inst.ReplaceUsesWith(Value(&*inst.Parent()->PrependNewInst(PlaceOf(inst), op, args)));
		};
		for (auto* vote: votes) {
			replace(*vote, ValueOpcode::ThreadVote, {vote == m_end ? Value(&next) : vote->Arg(0)});
		}
		replace(m_key, ValueOpcode::ThreadPiece, {m_key.Arg(0), Value(&left)});
	}

private:
	[[nodiscard]] bool IsInside(Value value) const {
		const auto* inst = value.Resolve().TryInstruction();
		return inst != nullptr && m_inside[m_graph.Index(inst->Parent())];
	}

	[[nodiscard]] bool IsOfMask(const Inst* inst) const {
		return std::ranges::find(m_mask, inst) != m_mask.end();
	}

	bool FindBlocks() {
		m_header = m_graph.Index(m_left[0]->Parent());
		std::vector<uint32_t> pending;
		for (const auto* from: m_graph.blocks[m_header]->ImmPredecessors()) {
			const auto block = m_graph.Index(from);
			if (m_graph.Dominates(m_header, block)) pending.push_back(block);
		}
		if (pending.size() != 1u) return false;
		m_latch = pending.front();
		m_inside.assign(m_graph.blocks.size(), false);
		m_inside[m_header] = m_inside[m_latch] = true;
		while (!pending.empty()) {
			const auto block = pending.back();
			pending.pop_back();
			if (block == m_header) continue;
			for (const auto* predecessor: m_graph.blocks[block]->ImmPredecessors()) {
				const auto from = m_graph.Index(predecessor);
				if (m_inside[from]) continue;
				m_inside[from] = true;
				pending.push_back(from);
			}
		}
		return true;
	}

	[[nodiscard]] Value FromLatch(const Inst& phi) const {
		for (size_t i = 0; i < phi.NumArgs(); i++) {
			if (m_graph.Index(phi.PhiBlock(i)) == m_latch) return phi.Arg(i).Resolve();
		}
		return {};
	}

	// Whether the value is the piece in every lane of `exec`. The compare may take what its lanes have
	// loaded, where the key, which any lane may give, needs a select (ForwardActiveValues).
	[[nodiscard]] bool IsPieceIn(Value value, Value exec) const {
		for (auto piece = m_key.Arg(0).Resolve();;) {
			if (piece == value.Resolve()) return true;
			const auto* select = Producer(piece, ValueOpcode::SelectU32);
			if (select == nullptr) return false;
			const bool taken = Follows(exec, true, select->Arg(0), true);
			if (!taken && !Follows(exec, true, select->Arg(0), false)) return false;
			piece = select->Arg(taken ? 1u : 2u).Resolve();
		}
	}

	[[nodiscard]] bool ComparesKey(Value value, Value exec) const {
		const auto* equal = Producer(value, ValueOpcode::IEqual32);
		if (equal == nullptr) return false;
		for (size_t i = 0; i < 2u; i++) {
			if (equal->Arg(i).Resolve().TryInstruction() == &m_key && IsPieceIn(equal->Arg(1u - i), exec)) {
				return true;
			}
		}
		return false;
	}

	bool ServesEqualPieces() {
		for (uint32_t half = 0; half < 2u; half++) {
			auto* next = Producer(FromLatch(*m_left[half]), ValueOpcode::BitwiseAnd32);
			if (next == nullptr || next->Arg(0).Resolve().TryInstruction() != m_left[half]) return false;
			const auto* others = Producer(next->Arg(1), ValueOpcode::BitwiseNot32);
			const auto* word =
			    others != nullptr ? Producer(others->Arg(0), ValueOpcode::CompositeExtractU32x4) : nullptr;
			const auto* ballot = word != nullptr ? Producer(word->Arg(0), ValueOpcode::Ballot) : nullptr;
			if (ballot == nullptr || word->Arg(1).Resolve() != Value(half)) return false;
			const auto served = ballot->Arg(0).Resolve();
			if (half != 0u && served != m_served) return false;
			m_served     = served;
			m_next[half] = next;
			m_mask.insert(m_mask.end(), {next, others, word, ballot});
		}
		if (ComparesKey(m_served, Value(true))) {
			m_exec = Value(true);
		} else if (const auto* both = Producer(m_served, ValueOpcode::LogicalAnd); both != nullptr) {
			for (size_t i = 0; i < 2u; i++) {
				const auto exec = both->Arg(1u - i).Resolve();
				if (ComparesKey(both->Arg(i), exec)) m_exec = exec;
			}
		}
		return !m_exec.IsEmpty() && !IsInside(m_exec) && !IsInside(m_key.Arg(0));
	}

	// Whether bit n of the word is `predicate` in lane n of that half of the wave. Words and
	// predicates of EXEC are always written together, so both are made in the same way.
	bool IsMaskOf(Value word, uint32_t half, Value predicate) {
		word             = word.Resolve();
		predicate        = predicate.Resolve();
		const auto* bits = word.TryInstruction();
		if (bits == nullptr) return word == Value(0u) && predicate == Value(false);
		const std::pair pair {word, predicate};
		if (std::ranges::find(m_assumed, pair) != m_assumed.end()) return true; // Around a loop.
		const auto known = m_assumed.size();
		m_assumed.push_back(pair);
		const auto* lanes = predicate.TryInstruction();
		const auto  same  = [&](ValueOpcode op) {
			return lanes != nullptr && lanes->GetOpcode() == op &&
			       IsMaskOf(bits->Arg(0), half, lanes->Arg(0)) &&
			       IsMaskOf(bits->Arg(1), half, lanes->Arg(1));
		};
		bool result = false;
		switch (bits->GetOpcode()) {
			case ValueOpcode::CompositeExtractU32x4: {
				const auto* ballot = Producer(bits->Arg(0), ValueOpcode::Ballot);
				result = ballot != nullptr && bits->Arg(1).Resolve() == Value(half) &&
				         ballot->Arg(0).Resolve() == predicate;
				break;
			}
			case ValueOpcode::BitwiseNot32:
				result = lanes != nullptr && lanes->GetOpcode() == ValueOpcode::LogicalNot &&
				         IsMaskOf(bits->Arg(0), half, lanes->Arg(0));
				break;
			case ValueOpcode::BitwiseAnd32: result = same(ValueOpcode::LogicalAnd); break;
			case ValueOpcode::BitwiseOr32: result = same(ValueOpcode::LogicalOr); break;
			case ValueOpcode::Phi: result = IsMaskOfPhi(*bits, half, predicate); break;
			default: break;
		}
		if (!result) m_assumed.resize(known);
		return result;
	}

	bool IsMaskOfPhi(const Inst& bits, uint32_t half, Value predicate) {
		const auto* lanes  = predicate.TryInstruction();
		const bool  paired = lanes != nullptr && lanes->GetOpcode() == ValueOpcode::Phi &&
		                    lanes->Parent() == bits.Parent();
		if (!paired && lanes != nullptr &&
		    (lanes->Parent() == bits.Parent() ||
		     !m_graph.Dominates(m_graph.Index(lanes->Parent()), m_graph.Index(bits.Parent())))) {
			return false;
		}
		for (size_t i = 0; i < bits.NumArgs(); i++) {
			auto value = predicate;
			if (paired) {
				size_t from = 0;
				while (from < lanes->NumArgs() && lanes->PhiBlock(from) != bits.PhiBlock(i)) from++;
				if (from == lanes->NumArgs()) return false;
				value = lanes->Arg(from);
			}
			if (!IsMaskOf(bits.Arg(i), half, value)) return false;
		}
		return true;
	}

	bool StartsWithExec() {
		for (uint32_t half = 0; half < 2u; half++) {
			for (size_t i = 0; i < m_left[half]->NumArgs(); i++) {
				if (m_graph.Index(m_left[half]->PhiBlock(i)) != m_latch &&
				    !IsMaskOf(m_left[half]->Arg(i), half, m_exec)) {
					return false;
				}
			}
		}
		return true;
	}

	// The next round follows if a lane is left, and nothing else looks at the mask.
	bool EndsWithMask() {
		const Inst* any = nullptr;
		for (const auto& use: m_next[0]->Uses()) {
			if (use.user->GetOpcode() == ValueOpcode::BitwiseOr32) any = use.user;
		}
		if (any == nullptr || any->UseCount() != 1u) return false;
		const auto* test = any->Uses().front().user;
		if (test->GetOpcode() != ValueOpcode::INotEqual32 || test->Arg(1).Resolve() != Value(0u) ||
		    test->UseCount() != 1u) {
			return false;
		}
		m_end = test->Uses().front().user;
		if (m_end->GetOpcode() != ValueOpcode::ConditionRef || !IsInside(Value(m_end))) return false;
		for (size_t i = 0; i < 2u; i++) {
			const auto* word = any->Arg(i).Resolve().TryInstruction();
			if (word != m_next[0] && word != m_next[1]) return false;
		}
		if (any->Arg(0).Resolve() == any->Arg(1).Resolve()) return false;
		m_mask.insert(m_mask.end(), {any, test});
		return std::ranges::all_of(m_mask, [&](const Inst* inst) {
			return std::ranges::all_of(inst->Uses(), [&](const Use& use) {
				return use.user == &m_key || use.user == m_end || IsOfMask(use.user);
			});
		});
	}

	[[nodiscard]] bool Serves(Value value) const {
		value = value.Resolve();
		if (value == m_served) return true;
		const auto* both = Producer(value, ValueOpcode::LogicalAnd);
		if (both == nullptr) return false;
		const auto lhs     = both->Arg(0).Resolve();
		const auto rhs     = both->Arg(1).Resolve();
		const auto is_part = [&](Value part) {
			return part == m_exec || Serves(part) || ComparesKey(part, m_exec);
		};
		return is_part(lhs) && is_part(rhs) &&
		       (Serves(lhs) || Serves(rhs) || (lhs == m_exec) != (rhs == m_exec));
	}

	bool FindBranch() {
		for (uint32_t i = 0; i < m_inside.size(); i++) {
			if (!m_inside[i] ||
			    m_graph.blocks[i]->terminator.kind != CFG::TerminatorKind::ConditionalBranch ||
			    (m_branch != None && m_graph.Order(i) >= m_graph.Order(m_branch))) {
				continue;
			}
			const auto vote = VoteOf(m_graph, *m_graph.blocks[i]);
			if (!vote || !Serves(vote->inst->Arg(0))) continue;
			m_branch = i;
			m_work   = *vote;
		}
		return m_branch != None && m_inside[m_work.skip];
	}

	// Whether a lane that is not served starts the next round with what it had. These values are also
	// the only ones that may be used after the loop.
	bool RoundsKeepOthers() {
		for (const auto& phi: *m_graph.blocks[m_header]) {
			if (phi.GetOpcode() != ValueOpcode::Phi) break;
			if (IsOfMask(&phi)) continue;
			const auto  next   = FromLatch(phi);
			const auto* merged = Producer(next, ValueOpcode::Phi);
			if (merged == nullptr) return false;
			if (merged != &phi) {
				if (m_graph.Index(merged->Parent()) != m_work.skip) return false;
				for (size_t i = 0; i < merged->NumArgs(); i++) {
					if (m_graph.Index(merged->PhiBlock(i)) == m_branch &&
					    merged->Arg(i).Resolve().TryInstruction() != &phi) {
						return false;
					}
				}
			}
			m_results.push_back(merged);
		}
		return true;
	}

	const char* Refusal(const Inst& inst, bool in_work) const {
		const auto op = inst.GetOpcode();
		const bool load = BufferAccessOf(op) == BufferAccess::Read ||
		                  AddressOpcodeInfoOf(op).access == AddressAccess::Read;
		if (op == ValueOpcode::ConditionRef) {
			if ((&inst == m_end || m_graph.Varies(inst.Arg(0))) && !DecidesOnlyBranches(inst)) {
				return "a vote is kept";
			}
			if (inst.Flags<CFG::BranchCondition>() == CFG::BranchCondition::ScalarInstruction) {
				return "a branch by an instruction";
			}
		} else if (load) {
			// A thread with no lane left has a key too, and no memory needs to be there.
			if (!in_work) return "a load beside the work";
		} else if (op == ValueOpcode::UDiv32 && !in_work) {
			return "a division beside the work";
		} else if (inst.MayHaveSideEffects() && op != ValueOpcode::Reference) {
			return "a store, an atomic or a barrier";
		} else if (&inst != &m_key && !IsOfMask(&inst) && !IsPure(op) && !IsHandle(op) &&
		           !IsInput(inst) && op != ValueOpcode::Phi && op != ValueOpcode::Reference &&
		           op != ValueOpcode::LaneId && op != ValueOpcode::UndefU1 &&
		           op != ValueOpcode::UndefU32) {
			return "an operation between lanes or on an image";
		}
		const bool leaves = std::ranges::any_of(inst.Uses(), [&](const Use& use) {
			return use.user->Parent() == nullptr || !m_inside[m_graph.Index(use.user->Parent())];
		});
		return leaves && std::ranges::find(m_results, &inst) == m_results.end()
		           ? "a value of one round is used after the loop"
		           : nullptr;
	}

	const char* BranchRefusal(uint32_t index) const {
		const auto& block      = *m_graph.blocks[index];
		const auto& terminator = block.terminator;
		if (terminator.kind == CFG::TerminatorKind::IndirectBranch) return "a computed jump";
		if (terminator.kind != CFG::TerminatorKind::ConditionalBranch || index == m_branch) return nullptr;
		if (terminator.true_block == nullptr || terminator.false_block == nullptr) return "a return";
		const auto vote = VoteOf(m_graph, block);
		if (vote && vote->inst == m_end) {
			if (!m_inside[vote->target] || m_inside[vote->skip]) return "the mask decides another branch";
			// Maximal reconvergence brings the threads together at the merge block and nowhere else.
			const auto& loop = m_graph.blocks[m_header]->terminator;
			return loop.loop_header && loop.continue_block != nullptr &&
			               loop.merge_block == m_graph.blocks[vote->skip]
			           ? nullptr
			           : "the loop has no merge block at its end";
		}
		if (!m_inside[m_graph.Index(terminator.true_block)] ||
		    !m_inside[m_graph.Index(terminator.false_block)]) {
			return "a second way out";
		}
		if (m_graph.Varies(block.Condition()) && (!vote || !GetsNothing(m_graph, index, *vote))) {
			return "an inner branch changes lanes that skip it";
		}
		return nullptr;
	}

	const Graph&                         m_graph;
	Inst&                                m_key;
	std::array<Inst*, 2>                 m_left {}; // Words of the lanes left, by half.
	std::array<Inst*, 2>                 m_next {}; // The same for the next round.
	Value                                m_exec;
	Value                                m_served;
	Inst*                                m_end = nullptr; // The vote for another round.
	Vote                                 m_work;          // The vote for the work of a round.
	uint32_t                             m_branch = None; // Block of m_work.
	uint32_t                             m_header = None;
	uint32_t                             m_latch  = None;
	std::vector<bool>                    m_inside;
	std::vector<const Inst*>             m_mask;    // Everything made of the words of the mask.
	std::vector<const Inst*>             m_results; // What a lane has after a round.
	std::vector<std::pair<Value, Value>> m_assumed; // Pairs that IsMaskOf looks at or has found equal.
};

} // namespace

bool LanesIgnoreGrouping(const BlockList& blocks, const Program* program) {
	return WhyGroupingMatters(blocks, program).empty();
}

std::string WhyGroupingMatters(const BlockList& blocks, const Program* program) {
	if (blocks.empty()) return {};
	const auto  agreed = FindAgreedVotes(Graph(blocks, program));
	const Graph graph(blocks, nullptr, agreed);
	const auto  at = [](const Block& block, const char* why) {
		return "guest code " + std::to_string(block.start_pc) + " to " + std::to_string(block.end_pc) + ": " + why;
	};
	for (uint32_t i = 0; i < blocks.size(); i++) {
		const auto& terminator = blocks[i]->terminator;
		if (terminator.kind == CFG::TerminatorKind::IndirectBranch) {
			if (graph.Varies(blocks[i]->IndirectTarget())) return at(*blocks[i], "lanes jump to different places");
			continue;
		}
		if (terminator.kind != CFG::TerminatorKind::ConditionalBranch ||
		    terminator.true_block == terminator.false_block || !graph.Varies(blocks[i]->Condition())) {
			continue;
		}
		const auto vote = VoteOf(graph, *blocks[i]);
		if (!vote) {
			if (terminator.true_block != nullptr && terminator.false_block != nullptr &&
			    std::ranges::all_of(blocks[i]->ImmPredecessors(), [&](const Block* from) {
				    return Arrival(graph, *blocks[i], *from).IsHarmless();
			    })) {
				continue;
			}
			return at(*blocks[i], "a branch on values of single lanes, or on votes that matter for lanes without a say");
		}
		if (const auto* why = WhyNotNothing(graph, i, *vote); why != nullptr) return at(*blocks[i], why);
	}
	// A varying vote may only decide branches, whose code is checked above.
	for (const auto* block: blocks) {
		for (const auto& inst: *block) {
			if (inst.GetOpcode() == ValueOpcode::ConditionRef && graph.Varies(inst.Arg(0)) &&
			    !agreed.contains(&inst) && !DecidesOnlyBranches(inst)) {
				return at(*block, "the result of a vote is a value");
			}
		}
	}
	return {};
}

bool LoadFollowsStore(const Program& program) {
	enum Memory : uint32_t { Buffers = 1, Images = 2 };
	struct Access {
		uint32_t reads = 0, writes = 0;
	};
	const auto access_of = [&](const Inst& inst) {
		const auto op      = inst.GetOpcode();
		const auto buffer  = BufferAccessOf(op);
		const auto address = AddressOpcodeInfoOf(op).access;
		const auto image   = ImageOpcodeInfoOf(op).access;
		Access     access;
		if (buffer == BufferAccess::Read || buffer == BufferAccess::Atomic || address == AddressAccess::Read ||
		    op == ValueOpcode::BvhIntersect || op == ValueOpcode::Bvh8Intersect) {
			access.reads |= Buffers;
		}
		if (buffer == BufferAccess::Write || buffer == BufferAccess::Atomic || address == AddressAccess::Write) {
			access.writes |= Buffers;
		}
		if (image == ImageAccess::Write || image == ImageAccess::Atomic) access.writes |= Images;
		if (image == ImageAccess::Atomic) access.reads |= Images;
		if (image == ImageAccess::Read) {
			const auto& resource =
			    program.info.images.at(program.memory_info[inst.Flags<MemoryFlags>().index].resource);
			if (resource.written || resource.atomic) access.reads |= Images;
		}
		return access;
	};
	std::unordered_map<const Block*, uint32_t> stored; // What stores can have come before a block.
	for (bool changed = true; changed;) {
		changed = false;
		for (const auto* block: program.blocks) {
			auto open = stored[block];
			for (const auto& inst: *block) {
				const auto access = access_of(inst);
				if ((open & access.reads) != 0u) return true;
				open |= access.writes;
			}
			for (const auto* next: block->ImmSuccessors()) {
				auto& before = stored[next];
				changed |= (open & ~before) != 0u;
				before |= open;
			}
		}
	}
	return false;
}

bool LaneMovesStayInHalves(const Program& program) {
	return WhyMovesLeaveHalves(program) == nullptr;
}

const char* WhyMovesLeaveHalves(const Program& program) {
	std::unordered_set<const Inst*> own_words; // Selects of the word with the lane's own bit.
	const auto is_word = [](Value value, ValueOpcode op, const Inst* of, uint32_t index) {
		const auto* word = Producer(value, op);
		return word != nullptr && word->Arg(0).Resolve().TryInstruction() == of &&
		       word->Arg(1).Resolve() == Value(index);
	};
	const auto is_low_lane = [](Value value) {
		const auto* less = Producer(value, ValueOpcode::ULessThan32);
		return less != nullptr && Producer(less->Arg(0), ValueOpcode::LaneId) != nullptr &&
		       less->Arg(1).Resolve() == Value(32u);
	};
	const auto selects_own_word = [&](const Inst& wqm) {
		return std::ranges::all_of(wqm.Uses(), [&](const Use& word) {
			return word.user->GetOpcode() == ValueOpcode::CompositeExtractU64 &&
			       std::ranges::all_of(word.user->Uses(), [&](const Use& use) {
				       const auto& select = *use.user;
				       if (select.GetOpcode() != ValueOpcode::SelectU32 || !is_low_lane(select.Arg(0)) ||
				           !is_word(select.Arg(1), ValueOpcode::CompositeExtractU64, &wqm, 0u) ||
				           !is_word(select.Arg(2), ValueOpcode::CompositeExtractU64, &wqm, 1u)) {
					       return false;
				       }
				       own_words.insert(&select);
				       return true;
			       });
		});
	};
	const auto is_quad_mask = [&](const Inst& ballot) {
		return std::ranges::all_of(ballot.Uses(), [&](const Use& word) {
			return word.user->GetOpcode() == ValueOpcode::CompositeExtractU32x4 &&
			       std::ranges::all_of(word.user->Uses(), [&](const Use& use) {
				       const auto& pair = *use.user;
				       return pair.GetOpcode() == ValueOpcode::CompositeConstructU64 &&
				              is_word(pair.Arg(0), ValueOpcode::CompositeExtractU32x4, &ballot, 0u) &&
				              is_word(pair.Arg(1), ValueOpcode::CompositeExtractU32x4, &ballot, 1u) &&
				              std::ranges::all_of(pair.Uses(), [&](const Use& wqm) {
					              return wqm.user->GetOpcode() == ValueOpcode::WqmU64 &&
					                     selects_own_word(*wqm.user);
				              });
			       });
		});
	};
	std::vector<const Inst*> lanes;
	for (const auto* block: program.blocks) {
		for (const auto& inst: *block) {
			const auto op = inst.GetOpcode();
			if (op == ValueOpcode::DppMoveU32 || op == ValueOpcode::DppUpdateU32) {
				// By the number of the row.
				if (inst.Flags<DppMoveFlags>().row_mask != 0xfu) return "a DPP move leaves out a row";
			} else if (op == ValueOpcode::Ballot) {
				if (!is_quad_mask(inst)) return "a mask of lanes is used other than for whole quads";
			} else if (op == ValueOpcode::LaneId) {
				lanes.push_back(&inst);
			} else if (BufferAccessOf(op) != BufferAccess::None && op != ValueOpcode::ReadConstBuffer) {
				// ADD_TID_ENABLE takes the lane's number in the wave.
				const auto& memory = program.memory_info[inst.Flags<MemoryFlags>().index];
				if (memory.kind == ResourceKind::IndirectBuffer) return "a buffer found at run time may add the lane";
				const auto  adds_lane = [&](uint32_t resource) {
					return (program.info.buffers.at(resource).packed_stride & (1u << 20u)) != 0u;
				};
				if (memory.kind == ResourceKind::Buffer &&
				    (adds_lane(memory.resource) ||
				     std::ranges::any_of(program.info.buffers.at(memory.resource).indirect_resources, adds_lane))) {
					return "a buffer adds the lane to the address";
				}
			}
		}
	}
	const bool lanes_fit = std::ranges::all_of(lanes, [&](const Inst* lane) {
		return std::ranges::all_of(lane->Uses(), [&](const Use& use) {
			const auto& user = *use.user;
			if (user.GetOpcode() == ValueOpcode::BitwiseAnd32) return user.Arg(1).Resolve() == Value(31u);
			return user.GetOpcode() == ValueOpcode::ULessThan32 &&
			       std::ranges::all_of(user.Uses(), [&](const Use& select) {
				       return select.operand == 0u && own_words.contains(select.user);
			       });
		});
	});
	return lanes_fit ? nullptr : "the number of the lane is used";
}

PieceLoops SplitPieceLoops(Program& program) {
	PieceLoops result;
	if (program.stage != ShaderType::Compute || program.wave_size != 64u ||
	    program.dispatcher_fallback || program.blocks.empty()) {
		return result;
	}
	const Graph            graph(program.blocks, &program);
	std::vector<PieceLoop> loops;
	for (auto* block: program.blocks) {
		for (auto& inst: *block) {
			if (inst.GetOpcode() != ValueOpcode::ReadLane) continue;
			PieceLoop loop(graph, inst);
			if (!loop.Found()) continue;
			if (const auto* why = loop.Refusal(); why != nullptr) {
				result.refused.push_back(why);
			} else {
				loops.push_back(std::move(loop));
			}
		}
	}
	// Only now, as the graph knows the instructions from before.
	for (auto& loop: loops) loop.Split();
	result.split = static_cast<uint32_t>(loops.size());
	return result;
}

namespace {

enum LdsAccess : uint32_t { LdsLoad = 1, LdsStore = 2, LdsAtomic = 4 };

// Whether the address is the lane's own slot, as DS_READ_ADDTID and DS_WRITE_ADDTID make it for spills.
bool IsOwnSlot(Value address) {
	const auto is_slot = [](Value value) {
		const auto* shift = value.Resolve().TryInstruction();
		if (shift == nullptr || shift->GetOpcode() != ValueOpcode::ShiftLeftLogical32 ||
		    shift->Arg(1).Resolve() != Value(2u)) {
			return false;
		}
		const auto* lane = shift->Arg(0).Resolve().TryInstruction();
		return lane != nullptr && lane->GetOpcode() == ValueOpcode::LaneId;
	};
	const auto* sum = address.Resolve().TryInstruction();
	return is_slot(address) || (sum != nullptr && sum->GetOpcode() == ValueOpcode::IAdd32 &&
	                            (is_slot(sum->Arg(0)) || is_slot(sum->Arg(1))));
}

uint32_t LdsAccessOf(const Program& program, const Inst& inst) {
	uint32_t access = 0;
	switch (SharedAccessOf(inst.GetOpcode())) {
		case SharedAccess::Read: access = LdsLoad; break;
		case SharedAccess::Write: access = LdsStore; break;
		case SharedAccess::Atomic:
		case SharedAccess::Append:
		case SharedAccess::Consume: access = LdsAtomic; break;
		case SharedAccess::ReadWrite: // The BVH stack, of which each lane has its own.
		case SharedAccess::None: return 0;
	}
	const auto kind = program.memory_info[inst.Flags<MemoryFlags>().index].kind;
	return kind == ResourceKind::Lds && !IsOwnSlot(inst.Arg(0)) ? access : 0;
}

// The accesses of other lanes that have to be done before.
// shortcut: assumes that stores with nothing between them go to different words, as in the shaders read,
// and that the order of atomics does not matter. Let stores and atomics await their own kind if one differs.
constexpr uint32_t Awaits(uint32_t access) {
	return access == LdsStore ? LdsLoad | LdsAtomic : access == LdsLoad ? LdsStore | LdsAtomic : LdsLoad | LdsStore;
}

} // namespace

WaveBarriers FindWaveBarriers(const Program& program) {
	WaveBarriers                               result;
	std::unordered_map<const Inst*, uint32_t>  accesses;
	std::unordered_map<const Block*, uint32_t> open; // Accesses since the last barrier, where the block begins.
	uint32_t                                   kinds = 0;
	for (const auto* block: program.blocks) {
		for (const auto& inst: *block) {
			// Threads part in loops that SplitPieceLoops has split, and a barrier there would hang.
			if (inst.GetOpcode() == ValueOpcode::ThreadVote) return result;
			if (const auto access = LdsAccessOf(program, inst); access != 0) {
				accesses.emplace(&inst, access);
				kinds |= access;
			}
		}
	}
	if ((kinds & (kinds - 1u)) == 0u) return result;

	// What is open at the end of the block, with barriers wherever an access needs one.
	const auto walk = [&](const Block* block, uint32_t before, bool place) {
		for (const auto& inst: *block) {
			if (inst.GetOpcode() == ValueOpcode::Barrier) before = 0;
			const auto found = accesses.find(&inst);
			if (found == accesses.end()) continue;
			if ((before & Awaits(found->second)) != 0u) {
				before = 0;
				if (place) result.before.insert(&inst);
			}
			before |= found->second;
		}
		return result.at_end.contains(block) ? 0u : before;
	};
	// Whether a path from the end of the block leads to a block that `visit` says yes to. It says no to go on,
	// and nothing to end the path.
	const auto leads = [](const Block* block, auto&& visit) {
		std::vector<const Block*>        work(block->ImmSuccessors().begin(), block->ImmSuccessors().end());
		std::unordered_set<const Block*> seen(work.begin(), work.end());
		while (!work.empty()) {
			const auto* next = work.back();
			work.pop_back();
			const std::optional<bool> answer = visit(next);
			if (!answer) continue;
			if (*answer) return true;
			for (const auto* after: next->ImmSuccessors()) {
				if (seen.insert(after).second) work.push_back(after);
			}
		}
		return false;
	};
	const auto loops = [&](const Block* block) {
		return leads(block, [&](const Block* next) { return std::optional(next == block); });
	};
	// A barrier that would come in a loop goes before it, if what it waits for is not in a loop.
	for (size_t index = program.blocks.size(); index-- > 0;) {
		const auto* block = program.blocks[index];
		const auto  left  = walk(block, 0, false);
		if (left == 0 || loops(block)) continue;
		if (leads(block, [&](const Block* next) -> std::optional<bool> {
			    for (const auto& inst: *next) {
				    if (inst.GetOpcode() == ValueOpcode::Barrier) return std::nullopt;
				    const auto found = accesses.find(&inst);
				    if (found == accesses.end() || (left & Awaits(found->second)) == 0u) continue;
				    return loops(next) ? std::optional(true) : std::nullopt;
			    }
			    if (result.at_end.contains(next)) return std::nullopt;
			    return false;
		    })) {
			result.at_end.insert(block);
		}
	}
	// `open` only grows, so it holds for the barriers placed at the end, too.
	std::vector<const Block*> work(program.blocks.rbegin(), program.blocks.rend());
	while (!work.empty()) {
		const auto* block = work.back();
		work.pop_back();
		const auto left = walk(block, open[block], false);
		for (const auto* next: block->ImmSuccessors()) {
			if ((left & ~open[next]) != 0u) {
				open[next] |= left;
				work.push_back(next);
			}
		}
	}
	for (const auto* block: program.blocks) walk(block, open[block], true);
	return result;
}

} // namespace Libs::Graphics::ShaderRecompiler::IR
