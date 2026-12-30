#include "graphics/host_gpu/renderer/occlusionQueries.h"

#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"

#include <algorithm>
#include <cstdlib>

namespace Libs::Graphics {

// Queries no dump has read yet; past them a draw counts one sample.
constexpr uint32_t QUERY_COUNT = 16384;

static const bool g_late_queries = [] {
	const char* v = std::getenv("KYTY_LATE_QUERIES");
	return v == nullptr || v[0] != '0';
}();

OcclusionQueries::OcclusionQueries(GraphicContext& graphics, CommandScheduler& scheduler)
    : m_scheduler(scheduler) {
	if (!graphics.occlusion_queries_enabled) {
		return;
	}
	m_device = graphics.device;
	const vk::QueryPoolCreateInfo info {.queryType  = vk::QueryType::eOcclusion,
	                                    .queryCount = QUERY_COUNT};
	RequireVulkanSuccess(m_device.createQueryPool(&info, nullptr, &m_pool), "vkCreateQueryPool");
	m_device.resetQueryPool(m_pool, 0, QUERY_COUNT);
	m_results.resize(QUERY_COUNT);
	if (graphics.occlusion_query_precise_enabled) {
		m_control = vk::QueryControlFlagBits::ePrecise;
	}
}

OcclusionQueries::~OcclusionQueries() {
	if (m_pool) {
		m_device.destroyQueryPool(m_pool, nullptr);
	}
}

int32_t OcclusionQueries::BeginQuery(vk::CommandBuffer command) {
	if (m_begun - m_read >= QUERY_COUNT - 64 && !m_deferred.empty()) {
		HarvestFinished(false);
	}
	if (m_begun - m_read == QUERY_COUNT) {
		m_uncounted++;
		return -1;
	}
	const auto query = static_cast<uint32_t>(m_begun++ % QUERY_COUNT);
	command.beginQuery(m_pool, query, m_control);
	return static_cast<int32_t>(query);
}

void OcclusionQueries::Dump(uint64_t address) {
	// Begins dump to the results, ends 8 bytes into them.
	if ((address & 8u) == 0) {
		m_open++;
	} else if (m_open != 0) {
		m_open--;
	}
	m_dumps.push_back({address, m_scheduler.CurrentTick(), m_begun, m_uncounted});
}

void OcclusionQueries::ReadRange(uint64_t first_query, uint64_t last_query) {
	// The unread queries wrap around the pool at most once.
	for (uint64_t read = first_query; read < last_query;) {
		const auto first = static_cast<uint32_t>(read % QUERY_COUNT);
		const auto count =
		    static_cast<uint32_t>(std::min<uint64_t>(last_query - read, QUERY_COUNT - first));
		RequireVulkanSuccess(
		    m_device.getQueryPoolResults(m_pool, first, count, count * sizeof(uint64_t),
		                                 m_results.data() + first, sizeof(uint64_t),
		                                 vk::QueryResultFlagBits::e64 |
		                                     vk::QueryResultFlagBits::eWait),
		    "vkGetQueryPoolResults");
		m_device.resetQueryPool(m_pool, first, count);
		read += count;
	}
}

void OcclusionQueries::HarvestFinished(bool wait_all) {
	while (!m_deferred.empty() &&
	       (wait_all || m_scheduler.IsGraphicsDone(m_deferred.front().tick))) {
		const auto entry = m_deferred.front();
		m_deferred.pop_front();
		if (wait_all) {
			m_scheduler.Wait(entry.tick);
		}
		if (entry.end_query > m_read) {
			ReadRange(m_read, entry.end_query);
		}
		uint64_t delta = entry.uncounted_delta;
		for (uint64_t q = std::max(m_read, entry.begin_query); q < entry.end_query; ++q) {
			delta += m_results[q % QUERY_COUNT];
		}
		m_last_samples[entry.address] = delta;
		for (; m_read < entry.end_query; ++m_read) {
			m_samples += m_results[m_read % QUERY_COUNT];
		}
	}
}

void OcclusionQueries::PublishDumps() {
	HarvestFinished(false);

	bool can_defer = g_late_queries && m_dumps.size() >= 2 && (m_dumps.size() & 1u) == 0 &&
	                 (m_begun - m_read) < (QUERY_COUNT - 2048);
	if (can_defer) {
		for (size_t i = 0; i < m_dumps.size(); i += 2) {
			const auto& b = m_dumps[i];
			const auto& e = m_dumps[i + 1];
			if ((b.address & 8u) != 0 || e.address != b.address + 8u ||
			    !m_last_samples.contains(b.address)) {
				can_defer = false;
				break;
			}
		}
	}
	if (can_defer) {
		for (size_t i = 0; i < m_dumps.size(); i += 2) {
			const auto& b = m_dumps[i];
			const auto& e = m_dumps[i + 1];
			WriteZPassCounters(reinterpret_cast<volatile uint64_t*>(b.address), 0, true);
			WriteZPassCounters(reinterpret_cast<volatile uint64_t*>(e.address),
			                   m_last_samples[b.address], false);
			m_deferred.push_back(
			    {b.address, e.tick, b.queries, e.queries, e.uncounted - b.uncounted});
		}
		m_dumps.clear();
		return;
	}

	HarvestFinished(true);
	if (const auto last = m_dumps.back().queries; last != m_read) {
		m_scheduler.Wait(m_dumps.back().tick);
		ReadRange(m_read, last);
	}
	uint64_t open_address = 0;
	uint64_t open_samples = 0;
	bool     has_open     = false;
	for (const auto& dump: m_dumps) {
		for (; m_read < dump.queries; m_read++) {
			m_samples += m_results[m_read % QUERY_COUNT];
		}
		const uint64_t total = m_samples + dump.uncounted;
		const bool     begin = (dump.address & 8u) == 0;
		WriteZPassCounters(reinterpret_cast<volatile uint64_t*>(dump.address), total, begin);
		if (begin) {
			open_address = dump.address;
			open_samples = total;
			has_open     = true;
		} else if (has_open && dump.address == open_address + 8u) {
			m_last_samples[open_address] = total - open_samples;
			has_open                     = false;
		} else {
			has_open = false;
		}
	}
	m_dumps.clear();
}

} // namespace Libs::Graphics
