// The game gives many of its threads a low priority. One that loses its core while it holds a spin
// lock keeps it until Windows gives it a core again, in Ghost of Yotei up to 50 ms later, while the
// thread that feeds the card and the game's main thread spin for it. A quarter of the late frames
// had such a stop. So whoever has waited for BoostAfter raises the priority of the thread that
// holds the lock until it has let go of it. KYTY_LOCK_BOOST=0 only waits.
#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_LOCKBOOST_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_LOCKBOOST_H_

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#if defined(_WIN32)
#include <windows.h>
#undef MemoryBarrier
#endif

namespace Libs::Graphics {

class LockBoost final {
	using Clock = std::chrono::steady_clock;

public:
	static constexpr auto     BoostAfter = std::chrono::microseconds(100);
	static constexpr uint32_t LookEvery  = 32; // Pauses.

	// Of one wait for a lock.
	class Wait final {
	public:
		Wait()                       = default;
		Wait(const Wait&)            = delete;
		Wait& operator=(const Wait&) = delete;
		~Wait() {
			if (m_looks < LookEvery) [[likely]] {
				return;
			}
			Restore();
			Note();
		}

		// After each pause. owner: the thread that holds the lock, 0 for unknown.
		void Spin(const std::atomic<uint32_t>& owner) noexcept {
			if (++m_looks % LookEvery != 0) [[likely]] {
				return;
			}
			const auto now    = Clock::now();
			const auto holder = owner.load(std::memory_order_relaxed);
			if (m_looks == LookEvery) {
				m_start = now;
			}
			if (m_looks == LookEvery || holder != m_holder) {
				m_holder = holder;
				m_since  = now;
				return;
			}
			if (holder != 0 && holder != m_boosted && now - m_since > BoostAfter) [[unlikely]] {
				Restore();
				Boost(holder, now);
			}
		}

	private:
		void Boost(uint32_t holder, Clock::time_point now) noexcept;
		void Restore() noexcept;
		void Note() const noexcept;

		uint32_t          m_looks   = 0;
		uint32_t          m_holder  = 0;
		uint32_t          m_boosted = 0;
		Clock::time_point m_start {}, m_since {}, m_boosted_at {};
#if defined(_WIN32)
		std::atomic<uint32_t>* m_slot   = nullptr;
		HANDLE                 m_thread = nullptr;
		int                    m_old    = 0;
#endif
	};

	// The calling thread as Spin takes it.
	[[nodiscard]] static uint32_t Self() noexcept {
#if defined(_WIN32)
		return GetCurrentThreadId();
#else
		return 0;
#endif
	}

	static void Print(std::FILE* out, uint64_t frames) {
		const auto n    = static_cast<double>(std::max<uint64_t>(frames, 1));
		const auto take = [](std::atomic<uint64_t>& value) {
			return value.exchange(0, std::memory_order_relaxed);
		};
		const auto waits = take(s_waits), time = take(s_time), over1 = take(s_over1),
		           over8 = take(s_over8), longest = take(s_longest), boosts = take(s_boosts),
		           after = take(s_after), after_longest = take(s_after_longest),
		           failed = take(s_failed);
		std::fprintf(
		    out,
		    "  LOCK_WAITS per frame: %.1f that took a while, %.2f ms | over 1 ms %llu, over 8 ms "
		    "%llu, longest "
		    "%.1f ms | holders raised %llu, lock free %.3f ms later, longest %.1f ms, not raised "
		    "%llu\n",
		    static_cast<double>(waits) / n, static_cast<double>(time) / n * 1e-6,
		    static_cast<unsigned long long>(over1), static_cast<unsigned long long>(over8),
		    static_cast<double>(longest) * 1e-6, static_cast<unsigned long long>(boosts),
		    static_cast<double>(after) / static_cast<double>(std::max<uint64_t>(boosts, 1)) * 1e-6,
		    static_cast<double>(after_longest) * 1e-6, static_cast<unsigned long long>(failed));
	}

private:
	static bool Enabled() noexcept {
		static const bool enabled = [] {
			const char* value = std::getenv("KYTY_LOCK_BOOST");
			return value == nullptr || value[0] != '0';
		}();
		return enabled;
	}
	static uint64_t Ns(Clock::duration time) noexcept {
		return static_cast<uint64_t>(
		    std::chrono::duration_cast<std::chrono::nanoseconds>(time).count());
	}
	static void Max(std::atomic<uint64_t>& value, uint64_t other) noexcept {
		auto now = value.load(std::memory_order_relaxed);
		while (now < other && !value.compare_exchange_weak(now, other, std::memory_order_relaxed)) {
		}
	}

	// The threads that are raised. Nobody raises one of them again, as that would take the raised
	// priority for its own. s_choosing is held to look for a thread and add it.
	inline static std::array<std::atomic<uint32_t>, 8> s_raised {};
	inline static std::atomic_flag                     s_choosing = ATOMIC_FLAG_INIT;

	inline static std::atomic<uint64_t> s_waits {0}, s_time {0}, s_over1 {0}, s_over8 {0},
	    s_longest {0}, s_boosts {0}, s_after {0}, s_after_longest {0}, s_failed {0};
};

inline void LockBoost::Wait::Boost(uint32_t holder, Clock::time_point now) noexcept {
#if defined(_WIN32)
	if (!Enabled() || s_choosing.test_and_set(std::memory_order_acquire)) {
		return; // Tried again at the next look.
	}
	std::atomic<uint32_t>* slot  = nullptr;
	bool                   known = false;
	for (auto& raised: s_raised) {
		const auto thread = raised.load(std::memory_order_acquire);
		known |= thread == holder;
		if (thread == 0 && slot == nullptr) {
			slot = &raised;
		}
	}
	if (!known && slot != nullptr) {
		slot->store(holder, std::memory_order_relaxed);
	}
	s_choosing.clear(std::memory_order_release);
	if (known || slot == nullptr) {
		return;
	}
	m_boosted        = holder; // Also if it fails, so that it is not tried without end.
	m_boosted_at     = now;
	auto*     thread = OpenThread(THREAD_SET_INFORMATION | THREAD_QUERY_INFORMATION, FALSE, holder);
	const int old    = thread != nullptr ? GetThreadPriority(thread) : THREAD_PRIORITY_ERROR_RETURN;
	if (old == THREAD_PRIORITY_ERROR_RETURN || old == THREAD_PRIORITY_TIME_CRITICAL ||
	    SetThreadPriority(thread, THREAD_PRIORITY_TIME_CRITICAL) == 0) [[unlikely]] {
		if (thread != nullptr) {
			CloseHandle(thread);
		}
		slot->store(0, std::memory_order_release);
		s_failed.fetch_add(1, std::memory_order_relaxed);
		return;
	}
	m_slot   = slot;
	m_thread = thread;
	m_old    = old;
#else
	(void)holder;
	(void)now;
#endif
}

inline void LockBoost::Wait::Restore() noexcept {
#if defined(_WIN32)
	if (m_slot == nullptr) {
		return;
	}
	// The game may have given it another one meanwhile.
	if (GetThreadPriority(m_thread) == THREAD_PRIORITY_TIME_CRITICAL) [[likely]] {
		(void)SetThreadPriority(m_thread, m_old);
	}
	CloseHandle(m_thread);
	m_slot->store(0, std::memory_order_release);
	m_slot          = nullptr;
	m_thread        = nullptr;
	const auto time = Ns(Clock::now() - m_boosted_at);
	s_boosts.fetch_add(1, std::memory_order_relaxed);
	s_after.fetch_add(time, std::memory_order_relaxed);
	Max(s_after_longest, time);
#endif
}

inline void LockBoost::Wait::Note() const noexcept {
	const auto time = Ns(Clock::now() - m_start);
	s_waits.fetch_add(1, std::memory_order_relaxed);
	s_time.fetch_add(time, std::memory_order_relaxed);
	s_over1.fetch_add(time > 1'000'000 ? 1u : 0u, std::memory_order_relaxed);
	s_over8.fetch_add(time > 8'000'000 ? 1u : 0u, std::memory_order_relaxed);
	Max(s_longest, time);
}

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_LOCKBOOST_H_
