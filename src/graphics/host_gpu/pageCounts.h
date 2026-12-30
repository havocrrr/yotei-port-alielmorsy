#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_PAGECOUNTS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_PAGECOUNTS_H_

#include "common/assert.h"
#include "common/common.h"
#include "graphics/host_gpu/renderer/cache/multiLevelPageTable.h"

#include <atomic>
#include <cstdint>

namespace Libs::Graphics {

// How many things a cache holds on each tracker page, for threads that ask without its lock whether a store
// concerns it. Only one thread at a time adds and removes.
//
// Neither side can miss the other. Who adds something reads its bytes from guest memory afterwards, and Add
// ends with a fence. Who stores calls Any after the store, which begins with one. So either Any sees the page
// taken, or the bytes are read with the store in them.
class PageCounts final {
public:
	PageCounts() = default;
	KYTY_CLASS_NO_COPY(PageCounts);

	void Add(uint64_t address, uint64_t size) {
		Change(address, size, [this](uint64_t page) {
			auto&      count = m_table[page];
			const auto now   = count.load(std::memory_order_relaxed);
			EXIT_IF(now == UINT16_MAX);
			count.store(static_cast<uint16_t>(now + 1u), std::memory_order_relaxed);
		});
		std::atomic_thread_fence(std::memory_order_seq_cst);
	}
	void Remove(uint64_t address, uint64_t size) {
		Change(address, size, [this](uint64_t page) {
			auto*      count = m_table.Find(page);
			const auto now   = count != nullptr ? count->load(std::memory_order_relaxed) : uint16_t {0};
			EXIT_IF(now == 0);
			count->store(static_cast<uint16_t>(now - 1u), std::memory_order_relaxed);
		});
	}
	// Any thread, after its store: whether something may lie on one of the pages of the range.
	[[nodiscard]] bool Any(uint64_t address, uint64_t size) const noexcept {
		std::atomic_thread_fence(std::memory_order_seq_cst);
		Table::PageRange pages {};
		if (!Table::TryGetPageRange(address, size, pages)) [[unlikely]] {
			return true;
		}
		for (auto page = pages.first; page < pages.last_exclusive; ++page) {
			const auto* count = m_table.Find(page);
			if (count != nullptr && count->load(std::memory_order_relaxed) != 0) {
				return true;
			}
		}
		return false;
	}

private:
	using Table = MultiLevelPageTable<std::atomic<uint16_t>, 12, 44, 14>; // By tracker page.

	template <typename Func>
	static void Change(uint64_t address, uint64_t size, Func&& func) {
		Table::PageRange pages {};
		EXIT_IF(!Table::TryGetPageRange(address, size, pages));
		for (auto page = pages.first; page < pages.last_exclusive; ++page) {
			func(page);
		}
	}

	Table m_table;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_PAGECOUNTS_H_
