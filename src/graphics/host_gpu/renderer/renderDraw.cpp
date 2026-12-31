#include "graphics/host_gpu/renderer/renderDraw.h"

#include "common/assert.h"
#include "common/common.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "graphics/guest_gpu/command_processor/guestMarkers.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/chunkTrace.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/depthRenderTarget.h"
#include "graphics/host_gpu/renderer/pipeline/blendMapping.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/drawRuns.h"
#include "graphics/host_gpu/renderer/drawStats.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/BufferFormat.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shader.h"
#include "kernel/eventQueue.h"
#include "kernel/memory.h"
#include "kernel/pthread.h"
#include "libs/errno.h"
#include "loader/systemContent.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fmt/format.h>
#include <fmt/printf.h>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>
#include <xxhash.h>

namespace Libs::Graphics {

std::pair<int32_t, uint32_t> ResolveDrawOffsets(uint32_t index_offset,
	                                           const ShaderVertexInputInfo& vs_input_info) {
	auto     vertex_offset   = static_cast<int32_t>(index_offset);
	uint32_t instance_offset = 0;
	if (!vs_input_info.has_dynamic_vertex_fetch) {
		return {vertex_offset, instance_offset};
	}

	EXIT_IF(!vs_input_info.stage);
	const auto& program   = vs_input_info.stage.module->info;
	const auto& resources = *vs_input_info.stage.resources;
	if (index_offset == 0 &&
	    program.info.vertex_offset_sgpr >= static_cast<int32_t>(program.user_data_base)) {
		const auto index =
		    static_cast<uint32_t>(program.info.vertex_offset_sgpr) - program.user_data_base;
		if (index < resources.user_data.size()) {
			vertex_offset = static_cast<int32_t>(resources.user_data[index]);
		}
	}
	if (program.info.instance_offset_sgpr >= static_cast<int32_t>(program.user_data_base)) {
		const auto index =
		    static_cast<uint32_t>(program.info.instance_offset_sgpr) - program.user_data_base;
		if (index < resources.user_data.size()) {
			instance_offset = resources.user_data[index];
		}
	}

	return {vertex_offset, instance_offset};
}

static std::atomic<uint32_t> g_draw_state_log_count   = 0;
static std::atomic<uint32_t> g_draw_input_log_count   = 0;
static std::atomic<uint32_t> g_mrt_state_log_count    = 0;

static std::atomic<uint32_t> g_framebuffer_skip_log_count = 0;

// KYTY_DEPTH_BIAS=0 converts without VK_EXT_depth_bias_control and takes 23 bits for any float bias.
static const bool g_exact_depth_bias = [] {
	const char* value = std::getenv("KYTY_DEPTH_BIAS");
	return value == nullptr || value[0] != '0';
}();

// The guest's factor counts steps of 2^neg_num_db_bits, times 2^exponent of the depth with
// db_is_float_fmt. unorm: see DynamicState::SetDepthBias.
static float ConvertPolygonOffsetConstantFactor(float guest_factor, const HW::PolyOffset& offset,
                                                vk::Format host_depth_format, bool bias_control,
                                                bool& unorm) {
	const bool host_float = host_depth_format == vk::Format::eD32Sfloat ||
	                        host_depth_format == vk::Format::eD32SfloatS8Uint;
	unorm                 = false;
	if (offset.db_is_float_fmt) {
		return host_float && g_exact_depth_bias
		           ? std::ldexp(guest_factor, 23 + offset.neg_num_db_bits)
		           : guest_factor;
	}

	unorm               = bias_control && g_exact_depth_bias;
	int host_depth_bits = 0;
	switch (host_depth_format) {
		case vk::Format::eD16Unorm:
		case vk::Format::eD16UnormS8Uint: host_depth_bits = 16; break;
		case vk::Format::eD24UnormS8Uint: host_depth_bits = 24; break;
		default:
			// A fixed-point guest bias cannot be represented exactly by a floating-point host
			// attachment without VK_EXT_depth_bias_control.
			if (!unorm) {
				return guest_factor;
			}
			host_depth_bits = 24; // The mantissa and one more.
			break;
	}
	return std::ldexp(guest_factor, host_depth_bits + offset.neg_num_db_bits);
}

std::string ShadowProbes::DepthBias::Describe() const {
	return fmt::format("{} {} {} bits, constant {}/{} slope {}/{} (front/back) clamp {}",
	                   vk::to_string(format), offset.db_is_float_fmt ? "float" : "fixed-point",
	                   offset.neg_num_db_bits, offset.front_offset, offset.back_offset,
	                   offset.front_scale / 16.0f, offset.back_scale / 16.0f, offset.clamp);
}

void ShadowProbes::NoteDepthBias(vk::Format format, const HW::PolyOffset& offset) {
	const auto same = [&](const DepthBias& bias) {
		return bias.format == format && bias.offset == offset;
	};
	if (m_last_bias < m_biases.size() && same(m_biases[m_last_bias])) [[likely]] {
		m_biases[m_last_bias].draws++;
		return;
	}
	const auto found = std::ranges::find_if(m_biases, same);
	if (found == m_biases.end() && m_biases.size() == MaxBiases) {
		m_other_biases++;
		return;
	}
	m_last_bias = static_cast<size_t>(found - m_biases.begin());
	if (found != m_biases.end()) {
		found->draws++;
		return;
	}
	m_biases.push_back({format, offset, 1});
	Log::WriteToConsoleAndLog(fmt::format("SHADOW_PROBES: depth bias {}\n", m_biases.back().Describe()));
}

void ShadowProbes::NoteHosTessLevels(const HW::Context& hw) {
	const float min_level = hw.GetHosMinTessLevel();
	const float max_level = hw.GetHosMaxTessLevel();
	if (!m_tess.hos_seen) {
		m_tess.hos_seen   = true;
		m_tess.hos_min_lo = m_tess.hos_min_hi = min_level;
		m_tess.hos_max_lo = m_tess.hos_max_hi = max_level;
	} else {
		m_tess.hos_min_lo = std::min(m_tess.hos_min_lo, min_level);
		m_tess.hos_min_hi = std::max(m_tess.hos_min_hi, min_level);
		m_tess.hos_max_lo = std::min(m_tess.hos_max_lo, max_level);
		m_tess.hos_max_hi = std::max(m_tess.hos_max_hi, max_level);
	}
}

void ShadowProbes::NoteDroppedPatches(const CommandBuffer& buffer, TessDropReason reason,
                                      uint64_t cpu_ns) {
	const auto& hw = buffer.GetRegisters();
	NoteHosTessLevels(hw);
	m_patches++;
	m_tess.cpu_ns += cpu_ns;
	m_tess.drops[static_cast<size_t>(reason)]++;
	if (!hw.GetDepthControl().z_write_enable || hw.GetDepthRenderTarget().z_write_base_addr == 0) {
		return;
	}
	const auto mask = buffer.GetShaders().GetPs().ps_regs.data_addr != 0
	                      ? hw.GetRenderTargetMask() & hw.GetShaderRegisters().m_cbShaderMask
	                      : 0u;
	for (uint32_t slot = 0; slot < RENDER_COLOR_ATTACHMENTS_MAX; slot++) {
		if (render_target_mask_slot(mask, slot) != 0 && hw.GetRenderTarget(slot).base.addr != 0) {
			return;
		}
	}
	if (m_depth_patches++ == 0) {
		Log::WriteToConsoleAndLog(
		    fmt::format("SHADOW_PROBES: a tessellation draw into depth 0x{:x} alone was dropped\n",
		                hw.GetDepthRenderTarget().z_write_base_addr));
	}
}

void ShadowProbes::NoteTessIndirectAttempt(const CommandBuffer& buffer, uint64_t cpu_ns) {
	NoteHosTessLevels(buffer.GetRegisters());
	m_tess.cpu_ns += cpu_ns;
}

void ShadowProbes::NoteTessDraw(const CommandBuffer& buffer, uint32_t vertex_count,
                                uint32_t instance_count, const DrawRenderState& state,
                                const DrawTargets& targets, bool indirect_gpu, bool indirect_cpu,
                                uint64_t cpu_ns) {
	const auto& hw = buffer.GetRegisters();
	NoteHosTessLevels(hw);
	m_tess.draws++;
	m_tess.cpu_ns += cpu_ns;
	if (indirect_gpu) {
		m_tess.indirect_gpu_draws++;
	} else if (indirect_cpu) {
		m_tess.indirect_cpu_draws++;
	} else {
		m_tess.direct_draws++;
	}
	const auto& tess = state.vertex_info[0].tess;
	if (!indirect_gpu && tess.input_control_points != 0) {
		m_tess.patches += uint64_t {vertex_count / tess.input_control_points} *
		                  uint64_t {instance_count};
	}
	const bool has_color = targets.color_count != 0;
	const bool has_depth = static_cast<bool>(targets.depth.image_id);
	const char* target_kind = "none";
	if (has_color && has_depth) {
		m_tess.color_depth_draws++;
		target_kind = "color+depth";
	} else if (has_color) {
		m_tess.color_draws++;
		target_kind = "color";
	} else if (has_depth) {
		m_tess.depth_only_draws++;
		target_kind = "depth";
	}

	const uint64_t ls_hash  = state.vertex_info[0].stage.module->info.shader_hash;
	const uint64_t hs_hash  = state.vertex_info[1].stage.module->info.shader_hash;
	const uint64_t tes_hash = state.vertex_info[2].stage.module->info.shader_hash;
	const uint64_t ps_hash  = state.ps_active && state.ps_input_info.stage.module != nullptr
	                              ? state.ps_input_info.stage.module->info.shader_hash
	                              : 0u;
	const uint64_t combo_words[] = {
	    ls_hash,
	    hs_hash,
	    tes_hash,
	    ps_hash,
	    (uint64_t {tess.input_control_points} << 32u) | tess.output_control_points,
	    (uint64_t {tess.domain} << 16u) | (uint64_t {tess.partitioning} << 8u) |
	        tess.output_topology,
	    (uint64_t {tess.ls_stride} << 32u) | tess.hs_stride,
	    (uint64_t {tess.patch_base} << 32u) | tess.patch_size,
	};
	constexpr size_t MaxLines = 512; // The summary has the number of all.
	if (m_tess.seen_combos.insert(XXH3_64bits(combo_words, sizeof(combo_words))).second &&
	    m_tess.seen_combos.size() <= MaxLines) {
		Log::WriteToConsoleAndLog(fmt::format(
		    "TESS_SHADER: ls=0x{:016x} hs=0x{:016x} tes=0x{:016x} ps=0x{:016x} "
		    "cp={}->{} domain={} part={} topo={} ls_stride={} hs_stride={} patch_size={} "
		    "hos=[{:g},{:g}] target={}{}\n",
		    ls_hash, hs_hash, tes_hash, ps_hash, tess.input_control_points,
		    tess.output_control_points, tess.domain, tess.partitioning, tess.output_topology,
		    tess.ls_stride, tess.hs_stride, tess.patch_size, hw.GetHosMinTessLevel(),
		    hw.GetHosMaxTessLevel(), target_kind,
		    g_guest_markers ? fmt::format(" marker=\"{}\"", GuestMarkers::Current()) : std::string {}));
	}
}

void ShadowProbes::NoteBlockClear(uint64_t address) {
	if (m_block_clears++ == 0) {
		Log::WriteToConsoleAndLog(
		    fmt::format("SHADOW_PROBES: the image at 0x{:x} was cleared by the heads of its blocks\n", address));
	}
}

void ShadowProbes::Print() const {
	auto text = fmt::format(
	    "SHADOW_PROBES: {} tessellation draws dropped, {} of them into depth alone | {} clears by block "
	    "heads, {} of them used | {} kinds of depth bias, {} draws with further ones\n",
	    m_patches, m_depth_patches, m_block_clears,
	    PerfDiag::GetStats().image_fills_dcc.load(std::memory_order_relaxed), m_biases.size(), m_other_biases);
	for (const auto& bias: m_biases) {
		text += fmt::format("SHADOW_PROBES: {} draws with depth bias {}\n", bias.draws, bias.Describe());
	}
	const auto cpu_records =
	    std::accumulate(m_tess.cpu_records.begin(), m_tess.cpu_records.end(), uint64_t {0});
	if (m_tess.draws != 0 || m_patches != 0 || cpu_records != 0) {
		const auto compiles = m_context != nullptr
		                          ? m_context->GetPipelineCache().GetTessCompileCounts()
		                          : PipelineCache::TessCompileCounts {};
		std::string drop_breakdown;
		for (size_t i = 1; i < m_tess.drops.size(); i++) {
			if (m_tess.drops[i] == 0) continue;
			if (!drop_breakdown.empty()) drop_breakdown += ' ';
			drop_breakdown += fmt::format("{}={}", TessDropReasonName(static_cast<TessDropReason>(i)),
			                              m_tess.drops[i]);
		}
		if (drop_breakdown.empty()) drop_breakdown = "none";
		constexpr std::array<const char*, static_cast<size_t>(CpuRecords::Count)> cpu_reasons {
		    "none", "first_index", "draw_index", "register", "no_index_buffer", "shaders"};
		std::string cpu_breakdown;
		for (size_t i = 1; i < cpu_reasons.size(); i++) {
			if (m_tess.cpu_records[i] == 0) continue;
			cpu_breakdown += fmt::format(" {}={}", cpu_reasons[i], m_tess.cpu_records[i]);
		}
		const auto hos = m_tess.hos_seen
		                     ? fmt::format("min=[{:g},{:g}] max=[{:g},{:g}]", m_tess.hos_min_lo,
		                                   m_tess.hos_min_hi, m_tess.hos_max_lo, m_tess.hos_max_hi)
		                     : std::string {"none"};
		text += fmt::format(
		    "TESS_SUMMARY: draws={} (direct={} indirect_gpu={} indirect_cpu={} cpu_fallbacks={}{}) "
		    "patches={} combos={} drops={} ({}) targets=(depth={} color={} color+depth={}) "
		    "cpu_ms={:.2f} compiles=(ls={} hs={} tes={} pipelines={}) hos=({})\n",
		    m_tess.draws, m_tess.direct_draws, m_tess.indirect_gpu_draws, m_tess.indirect_cpu_draws,
		    cpu_records, cpu_breakdown, m_tess.patches, m_tess.seen_combos.size(), m_patches,
		    drop_breakdown, m_tess.depth_only_draws, m_tess.color_draws, m_tess.color_depth_draws,
		    static_cast<double>(m_tess.cpu_ns) / 1e6, compiles.local, compiles.control,
		    compiles.evaluation, compiles.pipelines, hos);
	}
	Log::WriteToConsoleAndLog(text);
}

static const char* RenderColorTypeName(const RenderColorInfo& color) {
	return color.image_id ? "RenderTexture" : "NoColorOutput";
}

static void LogFramebufferSkip(const char* draw_name, const RenderDepthInfo& depth,
                               const CommandBuffer& buffer, uint32_t index_count, uint32_t flags) {
	const auto& ctx  = buffer.GetRegisters();
	const auto& ucfg = buffer.GetUserConfig();
	if (!graphics_debug_dump_enabled()) {
		return;
	}

	auto log_id = g_framebuffer_skip_log_count.fetch_add(1, std::memory_order_relaxed);
	if (log_id >= 128) {
		return;
	}

	LOGF("DrawFramebufferSkip[%u]: %s depth_format=%s depth_image=%s depth_vaddr_num=%d "
	     "target_mask=0x%08" PRIx32 " prim=%u index_count=%u flags=0x%08" PRIx32 "\n",
	     log_id, draw_name, vk::to_string(depth.desc.view_info.format).c_str(),
	     depth.image_id ? "yes" : "no",
	     static_cast<int>(!depth.desc.info.data.Empty()) +
	         static_cast<int>(depth.desc.info.HasStencil()),
	     ctx.GetRenderTargetMask(), static_cast<uint32_t>(ucfg.GetPrimType()), index_count, flags);
}

static void LogMrtState(const char* draw_name, const CommandBuffer& buffer,
                        const ShaderPixelInputInfo& ps_input_info) {
	const auto& ctx            = buffer.GetRegisters();
	const auto& sh_regs        = ctx.GetShaderRegisters();
	const auto  rt_mask        = ctx.GetRenderTargetMask();
	const auto  cb_shader_mask = sh_regs.m_cbShaderMask;
	const auto& bc0            = ctx.GetBlendControl(0);

	auto log_id = g_mrt_state_log_count.fetch_add(1);
	if (log_id >= 32) {
		return;
	}

	LOGF("MrtState[%u]: %s rt_mask=0x%08" PRIx32 " cb_shader_mask=0x%08" PRIx32
	     " blend0=%s src=%u dst=%u alpha_src=%u alpha_dst=%u sep_alpha=%s\n",
	     log_id, draw_name, rt_mask, cb_shader_mask, bc0.enable ? "true" : "false",
	     bc0.color_srcblend, bc0.color_destblend, bc0.alpha_srcblend, bc0.alpha_destblend,
	     bc0.separate_alpha_blend ? "true" : "false");

	for (uint32_t i = 0; i < 8; i++) {
		const auto& rt  = ctx.GetRenderTarget(i);
		const auto& bc  = ctx.GetBlendControl(i);
		const auto  ctm = (rt_mask >> (i * 4u)) & 0x0fu;
		const auto  csm = (cb_shader_mask >> (i * 4u)) & 0x0fu;

		if (rt.base.addr == 0 && ps_input_info.target_output_mode[i] == 0 && ctm == 0 && csm == 0 &&
		    !bc.enable) {
			continue;
		}

		LOGF("MrtState[%u]: slot=%u addr=0x%010" PRIx64
		     " target_mask=0x%x shader_mask=0x%x out_mode=%u"
		     " fmt=0x%08" PRIx32 " nfmt=0x%08" PRIx32 " order=0x%08" PRIx32
		     " width=%u height=%u tile=%u"
		     " blend=%s src=%u dst=%u alpha_src=%u alpha_dst=%u\n",
		     log_id, i, rt.base.addr, ctm, csm, ps_input_info.target_output_mode[i],
		     static_cast<uint32_t>(rt.info.format), static_cast<uint32_t>(rt.info.channel_type),
		     static_cast<uint32_t>(rt.info.channel_order), rt.attrib2.width + 1,
		     rt.attrib2.height + 1, static_cast<uint32_t>(rt.attrib3.tile_mode),
		     bc.enable ? "true" : "false", bc.color_srcblend, bc.color_destblend, bc.alpha_srcblend,
		     bc.alpha_destblend);
	}
}

static void LogDrawTargetState(const char* draw_name, const RenderColorInfo& color,
                               const RenderDepthInfo& depth, const CommandBuffer& buffer,
                               const ShaderPixelInputInfo& ps_input_info, uint32_t index_count,
                               uint32_t flags) {
	const auto& ctx  = buffer.GetRegisters();
	const auto& ucfg = buffer.GetUserConfig();
	if (!color.image_id) {
		return;
	}

	auto log_id = g_draw_state_log_count.fetch_add(1);
	if (log_id >= 192) {
		return;
	}

	const auto& cc             = ctx.GetColorControl();
	const auto& bc             = ctx.GetBlendControl(color.target_slot);
	const auto& dc             = ctx.GetDepthControl();
	const auto& vp             = ctx.GetScreenViewport();
	const auto& vp0            = vp.viewports[0];
	const auto& ps_resources   = ps_input_info.stage.module->info.info;
	const auto  sampled_images = std::count_if(
	    ps_resources.images.begin(), ps_resources.images.end(), [](const auto& image) {
		    return image.resource_class == ShaderRecompiler::IR::ImageResourceClass::Sampled;
	    });

	const auto extent = color.Extent();
	const auto sc     = calc_final_scissor(vp, ctx.GetScanModeControl(), extent, 0);

	LOGF(
	    "DrawTargetState[%u]: frame=%d %s target=%s addr=0x%010" PRIx64
	    " extent=%ux%u prim=%u index_count=%u flags=0x%08" PRIx32 " color_mask=0x%08" PRIx32
	    " cc_mode=%u cc_op=0x%02x"
	    " blend=%s src=%u dst=%u comb=%u ps_tex=%d sampled=%d storage=%d ps_kill=%s target_mode0=%u"
	    " depth_test=%s depth_write=%s depth_func=%u depth_clear=%s viewport=(%.1f,%.1f %.1fx%.1f) "
	    "scissor=(%d,%d)-(%d,%d)\n",
	    log_id, buffer.GetContext().GetGpu().GetFrameNum(), draw_name, RenderColorTypeName(color),
	    color.desc.info.data.address, extent.width, extent.height,
	    static_cast<uint32_t>(ucfg.GetPrimType()), index_count, flags, ctx.GetRenderTargetMask(),
	    cc.mode, cc.op,
	    bc.enable ? "true" : "false", bc.color_srcblend, bc.color_destblend, bc.color_comb_fcn,
	    static_cast<int>(ps_resources.images.size()), static_cast<int>(sampled_images),
	    static_cast<int>(ps_resources.images.size() - sampled_images),
	    ps_input_info.ps_pixel_kill_enable ? "true" : "false", ps_input_info.target_output_mode[0],
	    dc.z_enable ? "true" : "false", dc.z_write_enable ? "true" : "false", dc.zfunc,
	    depth.depth_clear_enable ? "true" : "false", vp0.xoffset - vp0.xscale,
	    vp0.yoffset - vp0.yscale, vp0.xscale * 2.0f, vp0.yscale * 2.0f, sc.left, sc.top, sc.right,
	    sc.bottom);

	LogMrtState(draw_name, buffer, ps_input_info);
}

static void LogDrawInputState(const CommandBuffer& buffer, const RenderColorInfo& color,
                              const ShaderVertexInputInfo& vs_input_info,
                              uint32_t index_type_and_size, uint32_t index_count,
                              const void* index_addr) {
	auto log_id = g_draw_input_log_count.fetch_add(1);
	if (log_id >= 64) {
		return;
	}

	LOGF("DrawInputState[%u]: frame=%d target=%s addr=0x%010" PRIx64
	     " index_type=%u index_count=%u index_addr=0x%016" PRIx64
	     " vs_resources=%d vs_buffers=%d\n",
	     log_id, buffer.GetContext().GetGpu().GetFrameNum(), RenderColorTypeName(color),
	     color.desc.info.data.address, index_type_and_size, index_count,
	     reinterpret_cast<uint64_t>(index_addr), vs_input_info.resources_num,
	     vs_input_info.buffers_num);

	for (int bi = 0; bi < vs_input_info.buffers_num; bi++) {
		const auto& b = vs_input_info.buffers[bi];
		LOGF("DrawInputState[%u]: vb[%d] addr=0x%010" PRIx64
		     " stride=%u records=%u fetch_index=%u\n",
		     log_id, bi, b.addr, b.stride, b.num_records, b.fetch_index);

		const auto* bytes = reinterpret_cast<const uint8_t*>(b.addr);
		if (bytes != nullptr && b.stride != 0) {
			const uint32_t records = std::min<uint32_t>(b.num_records, 4u);
			for (uint32_t rec = 0; rec < records; rec++) {
				const auto* rec_bytes = bytes + static_cast<uint64_t>(rec) * b.stride;
				const auto  dword_num = std::min<uint32_t>(b.stride / 4u, 12u);
				uint32_t    raw[12]   = {};
				float       flt[12]   = {};
				for (uint32_t i = 0; i < dword_num; i++) {
					std::memcpy(&raw[i], rec_bytes + i * 4u, sizeof(raw[i]));
					std::memcpy(&flt[i], rec_bytes + i * 4u, sizeof(flt[i]));
				}
				LOGF("DrawInputState[%u]: vb[%d].rec[%u] stride=%u dwords=%u raw=%08" PRIx32
				     " %08" PRIx32 " %08" PRIx32 " %08" PRIx32 " %08" PRIx32 " %08" PRIx32
				     " %08" PRIx32 " %08" PRIx32 " %08" PRIx32
				     " f=(%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f)\n",
				     log_id, bi, rec, b.stride, dword_num, raw[0], raw[1], raw[2], raw[3], raw[4],
				     raw[5], raw[6], raw[7], raw[8], flt[0], flt[1], flt[2], flt[3], flt[4], flt[5],
				     flt[6], flt[7], flt[8]);

				for (int ai = 0; ai < vs_input_info.resources_num; ai++) {
					const auto& r  = vs_input_info.resources[ai];
					const auto& rd = vs_input_info.resources_dst[ai];
					if (rd.buffer_index != bi) {
						continue;
					}
					const auto offset = static_cast<uint32_t>(r.Base48() - b.addr);
					if (offset + 4u <= b.stride &&
					    r.Format() == Prospero::BufferFormat::k8_8_8_8UNorm) {
						uint32_t packed = 0;
						std::memcpy(&packed, rec_bytes + offset, sizeof(packed));
						const auto r8 = (packed >> 0u) & 0xffu;
						const auto g8 = (packed >> 8u) & 0xffu;
						const auto b8 = (packed >> 16u) & 0xffu;
						const auto a8 = (packed >> 24u) & 0xffu;
						LOGF("DrawInputState[%u]: vb[%d].rec[%u].attr[%d] dst=v%d fmt=56 "
						     "rgba8=%02" PRIx32 "%02" PRIx32 "%02" PRIx32 "%02" PRIx32
						     " rgba=(%.3f,%.3f,%.3f,%.3f)\n",
						     log_id, bi, rec, ai, rd.register_start, r8, g8, b8, a8,
						     static_cast<double>(r8) / 255.0, static_cast<double>(g8) / 255.0,
						     static_cast<double>(b8) / 255.0, static_cast<double>(a8) / 255.0);
					}
				}
			}
		}

		for (int ai = 0; ai < vs_input_info.resources_num; ai++) {
			const auto& r  = vs_input_info.resources[ai];
			const auto& rd = vs_input_info.resources_dst[ai];
			if (rd.buffer_index != bi) {
				continue;
			}
			LOGF("DrawInputState[%u]: attr[%d] offset=%u dst=v%d regs=%d fetch_index=%u "
			     "sharp=%08" PRIx32 " %08" PRIx32 " %08" PRIx32 " %08" PRIx32 "\n",
			     log_id, ai, static_cast<uint32_t>(r.Base48() - b.addr), rd.register_start,
			     rd.registers_num, rd.fetch_index, r.fields[0], r.fields[1], r.fields[2], r.fields[3]);
		}
	}
}

static void UpdateGraphicsDynamicState(const CommandBuffer& buffer, DynamicState& dynamic_state,
                                       const ShaderVertexInputInfo& vs_input_info,
                                       const RenderDepthInfo& depth, const RenderState& rendering,
                                       ShadowProbes& probes) {
	KYTY_PROFILER_FUNCTION();

	const auto& ctx = buffer.GetRegisters();
	const auto&        vp  = ctx.GetScreenViewport();
	const vk::Extent2D framebuffer_extent {rendering.width, rendering.height};
	const auto& outputs = vs_input_info.stage.module->info.info.outputs;
	const bool  indexed_viewports =
	    std::any_of(outputs.begin(), outputs.end(), [](const auto& output) {
		    return output.kind == ShaderRecompiler::IR::StageOutputKind::ViewportIndex;
	    });
	constexpr uint32_t viewport_slots = std::size(HW::ScreenViewport {}.viewports);
	std::array<vk::Viewport, viewport_slots> viewports {};
	std::array<vk::Rect2D, viewport_slots>   scissors {};
	const uint32_t viewport_count = indexed_viewports ? viewport_slots : 1;
	for (uint32_t i = 0; i < viewport_count; i++) {
		const auto& guest    = vp.viewports[i];
		auto&       viewport = viewports[i];
		if (ctx.GetClipControl().clip_disable) {
			const auto& limits = buffer.GetGraphics().GetPhysicalDeviceProperties().limits;
			viewport.width  = static_cast<float>(std::min(limits.maxViewportDimensions[0], 16384u));
			viewport.height = static_cast<float>(std::min(limits.maxViewportDimensions[1], 16384u));
		} else {
			viewport.x      = guest.xoffset - guest.xscale;
			viewport.y      = guest.yoffset - guest.yscale;
			viewport.width  = guest.xscale * 2.0f;
			viewport.height = guest.yscale * 2.0f;
		}
		viewport.minDepth =
		    guest.zoffset - (ctx.GetClipControl().dx_clip_space ? 0.0f : guest.zscale);
		viewport.maxDepth = guest.zscale + guest.zoffset;

		const auto final_scissor =
		    calc_final_scissor(vp, ctx.GetScanModeControl(), framebuffer_extent, i);
		auto& scissor  = scissors[i];
		scissor.offset = {final_scissor.left, final_scissor.top};
		scissor.extent = {static_cast<uint32_t>(final_scissor.right - final_scissor.left),
		                  static_cast<uint32_t>(final_scissor.bottom - final_scissor.top)};
		if (viewport.width == 0.0f) {
			// Keep empty slots at their guest index; Vulkan requires a positive viewport width.
			viewport.width = 1.0f;
			scissor.extent = {0, 0};
		}
	}
	dynamic_state.SetViewports(std::span {viewports}.first(viewport_count));
	dynamic_state.SetScissors(std::span {scissors}.first(viewport_count));

	float line_width = ctx.GetLineWidth();
	if (line_width != 1.0f) {
		static bool logged = false;
		if (!logged) {
			LOGF("Render: temporary: clamping Vulkan line width %f to 1.0 because wideLines is "
			     "not enabled\n",
			     line_width);
			logged = true;
		}
		line_width = 1.0f;
	}
	dynamic_state.SetLineWidth(line_width);
	const auto&      blend = ctx.GetBlendColor();
	const std::array blend_constants {blend.red, blend.green, blend.blue, blend.alpha};
	dynamic_state.SetBlendConstants(blend_constants);
	dynamic_state.SetDepthTestEnabled(depth.depth_test_enable);
	dynamic_state.SetDepthWriteEnabled(depth.depth_write_enable);
	dynamic_state.SetDepthCompareOp(depth.depth_compare_op);
#if !defined(__APPLE__)
	dynamic_state.SetDepthBoundsTestEnabled(depth.depth_bounds_test_enable);
	if (depth.depth_bounds_test_enable) {
		dynamic_state.SetDepthBounds(ctx.GetDepthBoundsMin(), ctx.GetDepthBoundsMax());
	}
#endif

	const auto& mode              = ctx.GetModeControl();
	const auto& poly_offset       = ctx.GetPolyOffset();
	const bool  use_front         = mode.poly_offset_front_enable && !mode.cull_front;
	const bool  use_back          = mode.poly_offset_back_enable && !mode.cull_back;
	const bool  depth_bias_enable = use_front || use_back;
	dynamic_state.SetDepthBiasEnabled(depth_bias_enable);
	if (depth_bias_enable) {
		// Vulkan has one bias for both faces. Prefer a visible front face when both are enabled.
		const float guest_constant_factor =
		    use_front ? poly_offset.front_offset : poly_offset.back_offset;
		bool        unorm           = false;
		const float constant_factor = ConvertPolygonOffsetConstantFactor(
		    guest_constant_factor, poly_offset, depth.desc.view_info.format,
		    buffer.GetGraphics().depth_bias_control_enabled, unorm);
		const float slope_factor =
		    (use_front ? poly_offset.front_scale : poly_offset.back_scale) / 16.0f;
		dynamic_state.SetDepthBias(constant_factor, poly_offset.clamp, slope_factor, unorm);
		if (depth.image_id) {
			probes.NoteDepthBias(depth.desc.view_info.format, poly_offset);
		}
	}

	// Rect lists are drawn without culling.
	vk::CullModeFlags cull_mode {};
	if (!Prospero::IsRectList(buffer.GetUserConfig().GetPrimType())) {
		if (mode.cull_front) {
			cull_mode |= vk::CullModeFlagBits::eFront;
		}
		if (mode.cull_back) {
			cull_mode |= vk::CullModeFlagBits::eBack;
		}
	}
	dynamic_state.SetCullMode(cull_mode);
	dynamic_state.SetFrontFace(mode.face ? vk::FrontFace::eClockwise
	                                     : vk::FrontFace::eCounterClockwise);

	dynamic_state.SetStencilTestEnabled(depth.stencil_test_enable);
	if (depth.stencil_test_enable) {
		const auto& front = depth.stencil_front;
		const auto& back  = depth.stencil_back;
		dynamic_state.SetStencilOps({front.failOp, front.passOp, front.depthFailOp, front.compareOp},
		                            {back.failOp, back.passOp, back.depthFailOp, back.compareOp});
		dynamic_state.SetStencilCompareMasks(front.compareMask, back.compareMask);
		dynamic_state.SetStencilWriteMasks(front.writeMask, back.writeMask);
		dynamic_state.SetStencilReferences(front.reference, back.reference);
	}
}

static bool DrawHasValidVertexShader(const HW::Shader& sh_ctx) {

	const auto& vs = sh_ctx.GetVs();
	return vs.es_regs.data_addr != 0;
}

struct DrawCallInfo {
	bool     indexed        = true;
	uint32_t index_count    = 0;
	uint32_t instance_count = 0;

	[[nodiscard]] const char* Name() const { return indexed ? "DrawIndex" : "DrawIndexAuto"; }
};

RenderState RenderExecutor::AcquireRenderTargets(CommandBuffer& buffer, RenderColorInfo* colors,
                                                 uint32_t color_count, RenderDepthInfo& depth,
                                                 vk::ImageAspectFlags& feedback_aspects,
                                                 std::span<PreparedBindings* const> stages) {
	EXIT_IF(colors == nullptr || color_count > RENDER_COLOR_ATTACHMENTS_MAX);
	feedback_aspects = {};
	auto&       cache = m_context.GetTextureCache();
	RenderState state {};
	state.width                 = std::numeric_limits<uint32_t>::max();
	state.height                = std::numeric_limits<uint32_t>::max();
	state.num_layers            = std::numeric_limits<uint32_t>::max();
	state.num_color_attachments = 0;
	for (uint32_t i = 0; i < color_count; i++) {
		auto& target = colors[i];
		EXIT_IF(!target.image_id);
		const auto image_view = cache.FindRenderTarget(target.image_id, target.desc);
		auto&      image      = cache.GetImage(target.image_id);
		EXIT_IF(image.backing.samples != target.desc.info.samples || image_view == nullptr);
		const auto& view   = target.desc.view_info;
		// Another layout for the other view of a packed target gives a barrier between the two.
		const auto  layout = image.binding.is_bound || view.format != target.desc.info.pixel_format
		                         ? vk::ImageLayout::eGeneral
		                         : vk::ImageLayout::eColorAttachmentOptimal;
		image.binding.attachment_layout = layout;
		image.binding.attachment_access =
		    vk::AccessFlagBits2::eColorAttachmentRead | vk::AccessFlagBits2::eColorAttachmentWrite;
		image.Transit(layout, image.binding.attachment_access,
		              ImageSubresourceRange {view.base_level, view.level_count, view.base_layer,
		                                     view.layer_count},
		              buffer.Handle());
		const auto extent       = target.Extent();
		state.width             = std::min(state.width, extent.width);
		state.height            = std::min(state.height, extent.height);
		state.num_layers        = std::min(state.num_layers, view.layer_count);
		state.num_color_attachments = std::max(state.num_color_attachments, target.target_slot + 1);
		auto& attachment            = state.color_attachments[target.target_slot];
		attachment.image_view   = image_view;
		attachment.image_layout = layout;
	}
	if (depth.image_id) {
		depth.desc.info.metadata.clear_word = std::bit_cast<uint32_t>(depth.depth_clear_value) |
		                                      uint64_t {depth.stencil_clear_value} << 32u;
		// The image keeps the clear value for pending HTile clears applied outside a depth bind.
		const auto  image_view = cache.FindDepthTarget(depth.image_id, depth.desc);
		const auto& metadata   = depth.desc.info.metadata;
		const auto  aspects    = depth.desc.view_info.aspect;
		const bool  meta_clear = cache.TakeMetaClears(depth.image_id, depth.desc);
		depth.load_clear_aspects = {};
		if (depth.depth_clear_enable || (meta_clear && (aspects & vk::ImageAspectFlagBits::eDepth)))
			depth.load_clear_aspects |= vk::ImageAspectFlagBits::eDepth;
		// Apply pending clears to compressed stencil as well as depth.
		if (depth.stencil_clear_enable || (meta_clear && metadata.stencil_compressed))
			depth.load_clear_aspects |= vk::ImageAspectFlagBits::eStencil;
		auto& image = cache.GetImage(depth.image_id);
		EXIT_IF(image_view == nullptr || image.backing.samples != depth.desc.info.samples);
		const auto draw_writes = depth.AttachmentWriteAspects();
		vk::ImageAspectFlags sampled_aspects;
		for (const auto* stage: stages) {
			for (const auto& binding: stage->images) {
				if (binding.image_id != depth.image_id ||
				    binding.desc.type != TextureCache::BindingType::Texture) continue;
				const auto native =
				    std::ranges::find(image.views, binding.image_view, &CachedImageView::view);
				EXIT_IF(native == image.views.end());
				sampled_aspects |= native->info.aspect;
				feedback_aspects |= DepthFeedbackAspects(draw_writes, depth.desc.view_info,
				                                         native->info);
			}
		}
		if (feedback_aspects && !m_context.GetGraphics().attachment_feedback_loop_enabled) {
			static std::atomic_bool logged = false;
			if (!logged.exchange(true, std::memory_order_relaxed)) {
				std::printf("depth attachment feedback loop is not supported by the host\n");
			}
		}
		auto layout = depth_attachment_layout(depth);
		if (sampled_aspects & ~DepthReadableAspects(layout)) {
			layout = m_context.GetGraphics().attachment_feedback_loop_enabled
			             ? vk::ImageLayout::eAttachmentFeedbackLoopOptimalEXT
			             : vk::ImageLayout::eGeneral;
		}
		// The attachment store writes even when guest depth/stencil tests do not.
		const auto access = vk::AccessFlagBits2::eDepthStencilAttachmentRead |
		                    vk::AccessFlagBits2::eDepthStencilAttachmentWrite;
		image.binding.attachment_layout = layout;
		image.binding.attachment_access = access;
		const auto& view                = depth.desc.view_info;
		image.Transit(layout, access,
		              ImageSubresourceRange {view.base_level, view.level_count, view.base_layer,
		                                     view.layer_count},
		              buffer.Handle());
		state.width               = std::min(state.width, depth.desc.info.extent.width);
		state.height              = std::min(state.height, depth.desc.info.extent.height);
		state.num_layers          = std::min(state.num_layers, view.layer_count);
		auto&      attachment     = state.depth_stencil_attachment;
		attachment.image_view     = image_view;
		attachment.image_layout   = layout;
		attachment.clear_value[0] = std::bit_cast<uint32_t>(depth.depth_clear_value);
		attachment.clear_value[1] = depth.stencil_clear_value;
		attachment.has_depth      = static_cast<bool>(aspects & vk::ImageAspectFlagBits::eDepth);
		attachment.depth_clear =
		    static_cast<bool>(depth.load_clear_aspects & vk::ImageAspectFlagBits::eDepth);
		attachment.has_stencil    = static_cast<bool>(aspects & vk::ImageAspectFlagBits::eStencil);
		attachment.stencil_clear =
		    static_cast<bool>(depth.load_clear_aspects & vk::ImageAspectFlagBits::eStencil);
	}
	if (Common::GuestPause::LeavesOutDraws()) [[unlikely]] {
		for (uint32_t i = 0; i < color_count; i++) {
			cache.GetImage(colors[i].image_id).drawn.Note(m_frame);
		}
		if (depth.image_id) {
			auto& image = cache.GetImage(depth.image_id);
			image.drawn.Note(m_frame);
			if (depth.load_clear_aspects & vk::ImageAspectFlagBits::eDepth) {
				image.cleared.Note(m_frame);
			}
			if (color_count == 0 && depth.depth_write_enable) {
				image.depth_only.Note(m_frame);
			}
		}
	}
	if (color_count == 0 && !depth.image_id) {
		const auto& limits = buffer.GetGraphics().GetPhysicalDeviceProperties().limits;
		state.width        = limits.maxFramebufferWidth;
		state.height       = limits.maxFramebufferHeight;
	}
	if (state.num_layers == std::numeric_limits<uint32_t>::max()) {
		state.num_layers = 1;
	}
	EXIT_IF(state.width == 0 || state.height == 0 || state.num_layers == 0 ||
	        state.width == std::numeric_limits<uint32_t>::max() ||
	        state.height == std::numeric_limits<uint32_t>::max());
	return state;
}

enum class CbColorMode : uint8_t {
	Disable            = 0,
	Normal             = 1,
	EliminateFastClear = 2,
	Resolve            = 3,
	FmaskDecompress    = 5,
	DccDecompress      = 6,
};

bool RenderExecutor::ConsumeMetadataColorOperation(CommandBuffer& buffer) {
	const auto& ctx  = buffer.GetRegisters();
	const auto  mode = ctx.GetColorControl().mode;
	if (mode == static_cast<uint8_t>(CbColorMode::EliminateFastClear)) {
		// FCE can precede any ordinary draw. Discover the target to materialize its native
		// clear metadata before the expanded image is sampled.
		RenderColorInfo target {};
		ResolveRenderColorTarget(buffer, target, 0, true);
		return true;
	}
	// Metadata/decompression shaders must not export colors into the expanded image.
	return mode == static_cast<uint8_t>(CbColorMode::FmaskDecompress) ||
	       mode == static_cast<uint8_t>(CbColorMode::DccDecompress);
}

// vertex_offset is the first vertex of non-indexed draws.
struct DrawEmitInfo {
	int32_t          vertex_offset  = 0;
	uint32_t         first_instance = 0;
	DrawIndirectArgs indirect;
	uint64_t         instance_count_address = 0; // Of a non-indexed draw, for the GPU to read.
};

struct DrawIndexBufferSource {
	uint64_t    address            = 0;
	const void* host_data          = nullptr;
	uint64_t    size               = 0;
	uint32_t    guest_element_size = 0;
};

// The task shader's inputs for an indirect mesh draw: Params in gpu_mesh_indirect.task.
struct MeshTaskParams {
	vk::DeviceAddress records        = 0;
	vk::DeviceAddress index_address  = 0;
	uint32_t          stride         = 0;
	uint32_t          index_size     = 0;
	uint32_t          index_limit    = 0;
	uint32_t          primitive_size = 0;
	uint32_t          group_step     = 0;
	uint32_t          max_groups     = 0;
	uint32_t          max_instances  = 0;
	uint32_t          max_total      = 0;
};

struct PreparedIndexBuffer {
	vk::Buffer     buffer = nullptr;
	vk::DeviceSize offset = 0;
	vk::IndexType  type   = vk::IndexType::eUint16;
};

static uint64_t VertexBufferDescriptorSize(int binding, const ShaderVertexInputInfo& info) {
	const auto& buffer = info.buffers[binding];
	if (buffer.stride != 0 || buffer.num_records == 0) {
		return static_cast<uint64_t>(buffer.stride) * buffer.num_records;
	}

	uint64_t size = 0;
	for (int i = 0; i < info.resources_num; i++) {
		if (info.resources_dst[i].buffer_index != binding) {
			continue;
		}
		const auto& resource = info.resources[i];
		// RDNA2 OOB_SELECT=2 only checks NumRecords != 0. A constant attribute still
		// fetches its entire format; NumRecords is not a byte count in this mode.
		const uint64_t extent = resource.OutOfBounds() == 2
		                            ? resource.Base48() - buffer.addr +
		                                  ShaderRecompiler::Format::GetFormatInfo(resource.Format()).byte_size
		                            : buffer.num_records;
		size = std::max(size, extent);
	}
	return size;
}

struct PreparedVertexBuffers {
	static constexpr uint32_t MaxBuffers = ShaderVertexInputInfo::RES_MAX;

	// Filled only up to count.
	std::array<vk::Buffer, MaxBuffers>     buffers;
	std::array<vk::DeviceSize, MaxBuffers> offsets;
	std::array<vk::DeviceSize, MaxBuffers> sizes;
	uint32_t                               count = 0;
};

void DescribeVertexBuffers(const ShaderVertexInputInfo& vs_input_info, VertexRanges& vertices) {
	EXIT_IF(vs_input_info.buffers_num < 0 ||
	        vs_input_info.buffers_num > ShaderVertexInputInfo::RES_MAX);

	// Collect the non-empty guest vertex ranges.
	auto&    ranges      = vertices.ranges;
	uint32_t range_count = 0;
	for (int i = 0; i < vs_input_info.buffers_num; i++) {
		const auto& vertex = vs_input_info.buffers[i];
		const auto  size   = VertexBufferDescriptorSize(i, vs_input_info);
		vertices.sizes[i]  = size;
		if (size == 0) {
			continue;
		}
		if (vertex.addr == 0 || size > UINT64_MAX - vertex.addr) {
			EXIT("invalid vertex buffer range: addr=0x%016" PRIx64 " size=0x%016" PRIx64 "\n",
			     vertex.addr, size);
		}
		ranges[range_count++] = {vertex.addr, vertex.addr + size};
	}

	std::sort(ranges.begin(), ranges.begin() + range_count,
	          [](const auto& left, const auto& right) { return left.begin < right.begin; });

	// Merge overlapping or touching ranges in place before acquiring host buffers.
	uint32_t merged_count = 0;
	for (uint32_t i = 0; i < range_count; i++) {
		const auto range = ranges[i];
		if (merged_count != 0 && ranges[merged_count - 1].end >= range.begin) {
			auto& merged = ranges[merged_count - 1];
			merged.end   = std::max(merged.end, range.end);
			continue;
		}
		ranges[merged_count++] = range;
	}
	for (auto& range: std::span(ranges).first(merged_count)) {
		// PPSA20298
		const auto size =
		    Libs::LibKernel::Memory::ClampRangeSize(range.begin, range.end - range.begin);
		if (size == 0) {
			EXIT("vertex buffer is not mapped: addr=0x%016" PRIx64 " size=0x%016" PRIx64 "\n",
			     range.begin, range.end - range.begin);
		}
		range.end = range.begin + size;
	}
	vertices.count = merged_count;
}

static void AcquireVertexBuffers(CommandBuffer& buffer, const ShaderVertexInputInfo& vs_input_info,
                                 const VertexRanges* known, PreparedVertexBuffers& prepared) {
	VertexRanges own;
	if (known == nullptr) {
		DescribeVertexBuffers(vs_input_info, own);
		known = &own;
	}
	const auto merged_ranges = std::span(known->ranges).first(known->count);

	auto& cache = buffer.GetContext().GetBufferCache();
	std::array<std::pair<Buffer*, uint64_t>, ShaderVertexInputInfo::RES_MAX> acquired;
	for (size_t i = 0; i < merged_ranges.size(); i++) {
		const auto& range = merged_ranges[i];
		acquired[i]       = cache.ObtainBuffer(range.begin, range.end - range.begin, false);
	}

	// Rebuild slot bindings, offsetting non-empty slots into their acquired merged range.
	prepared.count         = static_cast<uint32_t>(vs_input_info.buffers_num);
	vk::Buffer null_buffer = nullptr;
	for (int i = 0; i < vs_input_info.buffers_num; i++) {
		const auto& vertex = vs_input_info.buffers[i];
		const auto  size   = known->sizes[i];
		if (size == 0) {
			if (null_buffer == nullptr) {
				null_buffer = cache.GetBuffer(NULL_BUFFER_ID).Handle();
			}
			prepared.buffers[i] = null_buffer;
			prepared.offsets[i] = 0;
			prepared.sizes[i]   = 0;
			continue;
		}

		const auto range = std::ranges::find_if(merged_ranges, [&](const VertexRanges::Range& value) {
			return vertex.addr >= value.begin && vertex.addr < value.end;
		});
		if (range == merged_ranges.end()) {
			EXIT("vertex buffer address is outside the acquired range: addr=0x%016" PRIx64 "\n",
			     vertex.addr);
		}

		const auto& [host, offset] = acquired[static_cast<size_t>(range - merged_ranges.begin())];
		prepared.buffers[i]        = host->Handle();
		prepared.offsets[i]        = offset + vertex.addr - range->begin;
		prepared.sizes[i]          = std::min(size, range->end - vertex.addr);
	}
}

static bool GetDrawTopology(const HW::UserConfig& ucfg, vk::PrimitiveTopology& topology) {

	topology = vk::PrimitiveTopology::ePointList;

	switch (ucfg.GetPrimType()) {
		case Prospero::PrimitiveType::kNone: return false;
		case Prospero::PrimitiveType::kPointList:
			topology = vk::PrimitiveTopology::ePointList;
			break;
		case Prospero::PrimitiveType::kLineList: topology = vk::PrimitiveTopology::eLineList; break;
		case Prospero::PrimitiveType::kLineStrip:
			topology = vk::PrimitiveTopology::eLineStrip;
			break;
		case Prospero::PrimitiveType::kTriList:
			topology = vk::PrimitiveTopology::eTriangleList;
			break;
		case Prospero::PrimitiveType::kTriFan:
		case Prospero::PrimitiveType::kPolygon:
			topology = vk::PrimitiveTopology::eTriangleFan;
			break;
		case Prospero::PrimitiveType::kTriStrip:
			topology = vk::PrimitiveTopology::eTriangleStrip;
			break;
		case Prospero::PrimitiveType::kPatch:
			if (!Config::TessellationEnabled()) {
				static std::atomic_bool logged = false;
				if (!logged.exchange(true, std::memory_order_relaxed)) {
					Log::WriteToConsoleAndLog(
					    "Warning: dropping tessellation draws, --tessellation draws them.\n");
				}
				return false;
			}
			[[fallthrough]];
		case Prospero::PrimitiveType::kRectList:
		case Prospero::PrimitiveType::kRectListLegacy:
			topology = vk::PrimitiveTopology::ePatchList;
			break;
		case Prospero::PrimitiveType::kQuadListLegacy:
			topology = vk::PrimitiveTopology::eTriangleFan;
			break;
		default: {
			static std::atomic_bool logged = false;
			if (!logged.exchange(true, std::memory_order_relaxed)) {
				std::printf("Skipping draw with unknown primitive type: %u\n",
				            static_cast<uint32_t>(ucfg.GetPrimType()));
			}
			return false;
		}
	}

	return true;
}

static bool ResolvePrimitiveRestart(const CommandBuffer& buffer,
                                    const DrawIndexBufferSource& source) {
	const auto control = buffer.GetUserConfig().GetPrimitiveResetControl();
	EXIT_NOT_IMPLEMENTED((control & ~0x3u) != 0);
	if ((control & 0x1u) == 0) {
		return false;
	}
	switch (buffer.GetUserConfig().GetPrimType()) {
		case Prospero::PrimitiveType::kLineStrip:
		case Prospero::PrimitiveType::kTriFan:
		case Prospero::PrimitiveType::kTriStrip: break;
		default: return false;
	}

	const auto element_size = source.guest_element_size;
	const auto index_mask   = UINT32_MAX >> ((4 - element_size) * 8);
	const auto reset_index  = buffer.GetRegisters().GetPrimitiveResetIndex();
	if ((control & 0x2u) != 0 && (reset_index & ~index_mask) != 0) {
		return false;
	}
	const auto restart_index = reset_index & index_mask;
	if (restart_index == index_mask) {
		// Use native restart; the 8-bit path widens its marker to 0xffff.
		return true;
	}

	// A game can set a custom reset value without using it in the index buffer.
	// Keep restart off in that case; fail if we actually find the value.
	// Scan before preparing draw resources: readback can restart the command buffer.
	EXIT_NOT_IMPLEMENTED(source.address == 0);
	const auto* indices = reinterpret_cast<const uint8_t*>(source.address);
	for (uint64_t offset = 0; offset < source.size; offset += element_size) {
		uint32_t index = 0;
		std::memcpy(&index, indices + offset, element_size);
		EXIT_NOT_IMPLEMENTED(index == restart_index);
	}
	return false;
}

// Registers are compared and copied as bytes: padding can only make unchanged ones differ.
template <typename T>
static bool SameBytes(const T& a, const T& b) {
	static_assert(std::is_trivially_copyable_v<T>);
	return std::memcmp(&a, &b, sizeof(T)) == 0;
}

bool RenderExecutor::KeepTargets(const HW::Context& hw, uint32_t mrt_mask) {
	const auto& last = m_target_registers;
	if (!last.known || last.mrt_mask != mrt_mask || last.target_mask != hw.GetRenderTargetMask() ||
	    !SameBytes(last.depth, hw.GetDepthRenderTarget()) ||
	    !SameBytes(last.render_control, hw.GetRenderControl()) ||
	    !SameBytes(last.depth_control, hw.GetDepthControl()) ||
	    last.depth_clear_value != hw.GetDepthClearValue() ||
	    last.stencil_clear_value != hw.GetStencilClearValue()) {
		return false;
	}
	const bool stencil_control_changed = !SameBytes(last.stencil_control, hw.GetStencilControl());
	const bool stencil_mask_changed    = !SameBytes(last.stencil_mask, hw.GetStencilMask());
	if ((stencil_control_changed || stencil_mask_changed) && m_targets.depth.stencil_test_enable) {
		const auto& sc = hw.GetStencilControl();
		const auto& sm = hw.GetStencilMask();
		const auto& z  = hw.GetDepthRenderTarget();
		const auto& rc = hw.GetRenderControl();
		const auto& dc = hw.GetDepthControl();
		const auto  simple_op = [](uint8_t op) {
			const auto s = static_cast<Prospero::StencilOp>(op);
			return s != Prospero::StencilOp::kReplaceOp && s != Prospero::StencilOp::kXor;
		};
		if (stencil_control_changed || !simple_op(sc.stencil_fail) ||
		    !simple_op(sc.stencil_zpass) || !simple_op(sc.stencil_zfail) ||
		    (dc.backface_enable && (!simple_op(sc.stencil_fail_bf) ||
		                            !simple_op(sc.stencil_zpass_bf) ||
		                            !simple_op(sc.stencil_zfail_bf)))) {
			return false;
		}
		const bool    stencil_ops_disabled =
		    rc.stencil_clear_enable || z.depth_view.stencil_write_disable;
		const uint8_t front_write_mask = stencil_ops_disabled ? 0 : sm.stencil_writemask;
		const uint8_t back_write_mask  = stencil_ops_disabled ? 0 : sm.stencil_writemask_bf;
		// ConvertStencilOp bakes eKeep when write_mask == 0, so a zero <-> non-zero transition
		// must re-resolve stencil ops instead of updating only the dynamic masks.
		if ((front_write_mask == 0) != (m_targets.depth.stencil_front.writeMask == 0) ||
		    (dc.backface_enable &&
		     (back_write_mask == 0) != (m_targets.depth.stencil_back.writeMask == 0))) {
			return false;
		}
		m_targets.depth.stencil_front.compareMask = sm.stencil_mask;
		m_targets.depth.stencil_front.writeMask   = front_write_mask;
		m_targets.depth.stencil_front.reference   = sm.stencil_testval;
		if (dc.backface_enable) {
			m_targets.depth.stencil_back.compareMask = sm.stencil_mask_bf;
			m_targets.depth.stencil_back.writeMask   = back_write_mask;
			m_targets.depth.stencil_back.reference   = sm.stencil_testval_bf;
		} else {
			m_targets.depth.stencil_back = m_targets.depth.stencil_front;
		}
		std::memcpy(&m_target_registers.stencil_mask, &sm, sizeof(sm));
	}
	for (auto mask = mrt_mask; mask != 0; mask &= mask - 1u) {
		const auto slot = static_cast<uint32_t>(std::countr_zero(mask));
		if (!SameBytes(last.colors[slot], hw.GetRenderTarget(slot))) {
			return false;
		}
	}
	auto&      resolve_cache = m_context.GetResolveCache();
	const auto colors        = std::span {m_targets.colors, m_targets.color_count};
	const auto kept          = [&](const auto& target) {
		return resolve_cache.Reuse(target.image_id, target.desc.stamp);
	};
	if (!std::ranges::all_of(colors, kept) || (m_targets.depth.image_id && !kept(m_targets.depth))) {
		return false;
	}
	for (const auto& color: colors) {
		BindRenderTarget(color.image_id);
	}
	if (m_targets.depth.image_id) {
		BindRenderTarget(m_targets.depth.image_id);
	}
	return true;
}

bool RenderExecutor::ChangesPass(const CommandBuffer& buffer, const NotedDraw* noted) const noexcept {
	if (buffer.OpenPass() == 0 || !m_target_registers.known) {
		return false;
	}
	const auto& hw      = buffer.GetRegisters();
	const auto& shaders = buffer.GetShaders();
	const auto& last    = m_target_registers;
	const auto& rc      = hw.GetRenderControl();
	if (rc.depth_clear_enable || rc.stencil_clear_enable) {
		return true;
	}
	const auto& old_z = last.depth;
	const auto& new_z = hw.GetDepthRenderTarget();
	if (old_z.z_info.format != new_z.z_info.format ||
	    old_z.z_info.num_samples != new_z.z_info.num_samples ||
	    old_z.z_info.max_mip_level != new_z.z_info.max_mip_level ||
	    old_z.stencil_info.format != new_z.stencil_info.format ||
	    old_z.depth_view.slice_start != new_z.depth_view.slice_start ||
	    old_z.depth_view.slice_max != new_z.depth_view.slice_max ||
	    old_z.depth_view.current_mip_level != new_z.depth_view.current_mip_level ||
	    old_z.size.x_max != new_z.size.x_max || old_z.size.y_max != new_z.size.y_max ||
	    old_z.size.valid != new_z.size.valid ||
	    old_z.z_read_base_addr != new_z.z_read_base_addr ||
	    old_z.z_write_base_addr != new_z.z_write_base_addr ||
	    old_z.stencil_read_base_addr != new_z.stencil_read_base_addr ||
	    old_z.stencil_write_base_addr != new_z.stencil_write_base_addr) {
		return true;
	}
	const bool     has_ps      = shaders.GetPs().ps_regs.data_addr != 0;
	const uint32_t target_mask = hw.GetRenderTargetMask();
	const uint32_t shader_mask = hw.GetShaderRegisters().m_cbShaderMask;
	if (noted != nullptr && noted->ready) {
		if (last.mrt_mask != noted->state.mrt_mask) {
			return true;
		}
	} else {
		if (last.mrt_mask != 0 && !has_ps) {
			return true;
		}
		if (has_ps && ((last.mrt_mask == 0 && !last.had_ps) || last.target_mask != target_mask ||
		               last.shader_mask != shader_mask)) {
			const uint32_t write_mask = target_mask & shader_mask;
			for (uint32_t slot = 0; slot < RENDER_COLOR_ATTACHMENTS_MAX; ++slot) {
				const bool was_bound = (last.mrt_mask & (1u << slot)) != 0;
				const bool enabled   = render_target_mask_slot(write_mask, slot) != 0;
				if (was_bound && !enabled) {
					return true;
				}
				if (!was_bound && enabled && hw.GetRenderTarget(slot).base.addr != 0) {
					return true;
				}
			}
		}
	}
	for (auto mask = last.mrt_mask; mask != 0; mask &= mask - 1u) {
		const auto  slot = static_cast<uint32_t>(std::countr_zero(mask));
		const auto& a    = last.colors[slot];
		const auto& b    = hw.GetRenderTarget(slot);
		if (a.base.addr != b.base.addr ||
		    a.view.base_array_slice_index != b.view.base_array_slice_index ||
		    a.view.last_array_slice_index != b.view.last_array_slice_index ||
		    a.view.current_mip_level != b.view.current_mip_level ||
		    a.info.format != b.info.format || a.info.channel_type != b.info.channel_type ||
		    a.info.channel_order != b.info.channel_order ||
		    a.attrib.num_samples != b.attrib.num_samples ||
		    a.attrib2.width != b.attrib2.width || a.attrib2.height != b.attrib2.height ||
		    a.attrib2.num_mip_levels != b.attrib2.num_mip_levels ||
		    a.attrib3.depth != b.attrib3.depth || a.attrib3.tile_mode != b.attrib3.tile_mode ||
		    a.attrib3.dimension != b.attrib3.dimension) {
			return true;
		}
	}
	return false;
}

void RenderExecutor::RememberTargets(const HW::Context& hw, uint32_t mrt_mask, bool has_ps) {
	auto&      last = m_target_registers;
	const auto copy = [](auto& to, const auto& from) { std::memcpy(&to, &from, sizeof(to)); };
	last.known       = true;
	last.mrt_mask    = mrt_mask;
	last.target_mask = hw.GetRenderTargetMask();
	last.shader_mask = hw.GetShaderRegisters().m_cbShaderMask;
	last.had_ps      = has_ps;
	for (auto mask = mrt_mask; mask != 0; mask &= mask - 1u) {
		const auto slot = static_cast<uint32_t>(std::countr_zero(mask));
		copy(last.colors[slot], hw.GetRenderTarget(slot));
	}
	copy(last.depth, hw.GetDepthRenderTarget());
	copy(last.render_control, hw.GetRenderControl());
	copy(last.depth_control, hw.GetDepthControl());
	copy(last.stencil_control, hw.GetStencilControl());
	copy(last.stencil_mask, hw.GetStencilMask());
	last.depth_clear_value   = hw.GetDepthClearValue();
	last.stencil_clear_value = hw.GetStencilClearValue();
	m_pass.number            = 0;
}

bool RenderExecutor::ContinuesPass(const CommandBuffer& buffer) {
	const auto& depth = m_targets.depth;
	if (m_pass.number == 0 || m_pass.number != buffer.OpenPass() ||
	    m_pass.epoch != m_context.GetResolveCache().Epoch() || depth.depth_clear_enable ||
	    depth.stencil_clear_enable || depth.load_clear_aspects) {
		return false;
	}
	auto&            cache = m_context.GetTextureCache();
	std::scoped_lock lock {cache.m_lock};
	// Written by nothing since it was last refreshed.
	const auto clean = [](const Image& image) {
		return image.registered && image.track_addr == image.info.data.address &&
		       image.track_addr_end == image.info.data.End() && !image.IsCpuDirty() &&
		       !image.IsBufferModified();
	};
	// Bound as a target by the last draw, and not sampled by this one.
	const auto holds = [&](const Image& image) {
		return clean(image) && image.IsGpuModified() && !image.depth_id && !image.block_alias &&
		       !image.binding.needs_rebind && !image.binding.is_bound;
	};
	const auto colors = std::span {m_targets.colors, m_targets.color_count};
	if (!std::ranges::all_of(colors, [&](const RenderColorInfo& color) {
		    return holds(cache.m_slot_images[color.image_id]);
	    })) {
		return false;
	}
	if (depth.image_id) {
		auto&       image = cache.m_slot_images[depth.image_id];
		const auto& info  = depth.desc.info;
		if (!holds(image) || image.info.metadata != info.metadata ||
		    image.info.HasSeparateStencil() != info.HasSeparateStencil()) {
			return false;
		}
		if (info.HasSeparateStencil()) {
			const auto plane = cache.FindStencilPlane(image, info.stencil);
			if (image.info.stencil != info.stencil || !plane || !clean(cache.m_slot_images[plane])) {
				return false;
			}
			cache.TouchImage(cache.m_slot_images[plane]);
		}
		cache.TouchImage(image);
	}
	for (const auto& color: colors) {
		auto& image = cache.m_slot_images[color.image_id];
		cache.TouchImage(image);
		cache.TrackImageDownload(color.image_id, image);
	}
	return true;
}

// Gives each packed UNorm target the view that this draw writes it through, and whether one changed. That
// depends on the blending and the shader's mask too, which KeepTargets does not compare.
static bool SelectPackedUnormViews(const HW::Context& hw, std::span<RenderColorInfo> colors) {
	bool changed = false;
	for (auto& color: colors) {
		if (color.desc.info.guest_format != Prospero::BufferFormat::k11_11_10UNorm) [[likely]] {
			continue;
		}
		const auto write = ClassifyPackedUnormWrite(hw, color.target_slot, color.export_mapping);
		const auto format =
		    write == PackedUnormWrite::Channels || write == PackedUnormWrite::Nearest
		        ? vk::Format::eB10G11R11UfloatPack32
		        : color.desc.info.pixel_format;
		changed |= std::exchange(color.desc.view_info.format, format) != format;
	}
	return changed;
}

bool RenderExecutor::PrepareDrawRenderState(CommandBuffer& buffer, const DrawCallInfo& draw,
                                            DrawRenderState& state, NotedDraw* noted) {
	m_context.GetImageHeap().BeginDraw();
	auto& pipelines = m_context.GetPipelineCache();
	auto* tables    = noted != nullptr ? &noted->tables : nullptr;
	PerfDiag::GetStats().draws_noted.fetch_add(noted != nullptr ? 1u : 0u, std::memory_order_relaxed);
	if (noted == nullptr || !noted->ready) {
		pipelines.GetGraphicsPrograms(buffer, state, tables);
	} else if (pipelines.FinishGraphicsPrograms(buffer, *tables, state)) [[likely]] {
		PerfDiag::GetStats().draws_prepared.fetch_add(1, std::memory_order_relaxed);
		if (ChunkTrace::g_enabled) [[unlikely]] {
			ChunkTrace::NotePrepared();
		}
	} else {
		state = {.topology                 = state.topology,
		         .primitive_restart_enable = state.primitive_restart_enable,
		         .indirect_offsets         = state.indirect_offsets,
		         .indirect_draw            = state.indirect_draw};
		pipelines.GetGraphicsPrograms(buffer, state, tables);
	}
	// Vertex programs the host cannot run are not compiled.
	if (state.vertex_info[0].stage.module == nullptr) {
		return false;
	}
	// An empty screen scissor rasterizes nothing in any viewport, so only vertex-stage buffer
	// writes would remain (PPSA02110 ends mip reductions with a 0x0 pass past the last level).
	const auto& vp = buffer.GetRegisters().GetScreenViewport();
	if ((vp.screen_scissor_right <= vp.screen_scissor_left ||
	     vp.screen_scissor_bottom <= vp.screen_scissor_top) &&
	    std::ranges::none_of(state.VertexStages(), HasShaderBufferWrites,
	                         &ShaderVertexInputInfo::stage)) {
		state.tess_drop = TessDropReason::NoTarget;
		return false;
	}
	auto&       targets = m_targets;
	const auto& hw      = buffer.GetRegisters();
	if (KeepTargets(hw, state.mrt_mask)) {
		if (SelectPackedUnormViews(hw, {targets.colors, targets.color_count})) [[unlikely]] {
			m_pass.number = 0; // The open pass has the other view.
		}
		const bool has_target = targets.color_count != 0 || targets.depth.image_id || state.ps_active;
		if (!has_target) state.tess_drop = TessDropReason::NoTarget;
		return has_target;
	}
	RememberTargets(hw, state.mrt_mask, state.ps_active);
	targets.color_count = 0;
	for (uint32_t slot = 0; slot < RENDER_COLOR_ATTACHMENTS_MAX; slot++) {
		if ((state.mrt_mask & (1u << slot)) != 0) {
			ResolveRenderColorTarget(buffer, targets.colors[targets.color_count], slot);
			if (targets.colors[targets.color_count].image_id) {
				targets.color_count++;
			}
		}
	}
	(void)SelectPackedUnormViews(hw, {targets.colors, targets.color_count});
	ResolveRenderDepthTarget(buffer, targets.depth);
	// TODO(PPSA09243): Vulkan passes take one sample count. Where PS5 attachments mix counts,
	// keep those matching the raster count instead of resolving multisampled shadows.
	const auto colors       = std::span {targets.colors, targets.color_count};
	const auto pass_samples = targets.depth.image_id ? targets.depth.desc.info.samples
	                                                 : targets.colors[0].desc.info.samples;
	if (std::ranges::any_of(colors, [&](const RenderColorInfo& color) {
		    return color.desc.info.samples != pass_samples;
	    })) {
		const auto raster =
		    render_sample_count(buffer.GetRegisters().GetAaConfig().msaa_num_samples);
		const auto dropped = std::ranges::remove_if(colors, [&](const RenderColorInfo& color) {
			return color.desc.info.samples != raster;
		});
		m_target_registers.known = false;
		targets.color_count -= static_cast<uint32_t>(dropped.size());
		if (targets.depth.image_id && targets.depth.desc.info.samples != raster) {
			targets.depth = {};
		}
		static std::atomic_bool logged = false;
		if (!logged.exchange(true, std::memory_order_relaxed)) {
			Log::WriteToConsoleAndLog(
			    "Warning: dropping attachments whose sample count differs from the raster.\n");
		}
	}

	if (targets.color_count == 0 && !targets.depth.image_id && !state.ps_active) {
		LogFramebufferSkip(draw.Name(), targets.depth, buffer, draw.index_count, 0);
		state.tess_drop = TessDropReason::NoTarget;
		return false;
	}

	return true;
}

static PreparedIndexBuffer PrepareIndexBuffer(CommandBuffer&               buffer,
                                              const DrawIndexBufferSource& source) {
	PreparedIndexBuffer prepared;
	if (source.size == 0) {
		return prepared;
	}
	prepared.type =
	    source.guest_element_size == 4 ? vk::IndexType::eUint32 : vk::IndexType::eUint16;
	if (source.host_data != nullptr) {
		auto& stream = buffer.GetContext().GetBufferCache().GetUtilityBuffer(MemoryUsage::Stream);
		prepared.offset = stream.Copy(source.host_data, source.size, 16);
		prepared.buffer = stream.Handle();
	} else {
		auto [buffer_ptr, offset] =
		    buffer.GetContext().GetBufferCache().ObtainBuffer(source.address, source.size, false);
		prepared.buffer = buffer_ptr->Handle();
		prepared.offset = offset;
	}
	return prepared;
}

static void CommitVertexBuffers(vk::CommandBuffer            vk_buffer,
                                const PreparedVertexBuffers& prepared) {
	if (prepared.count != 0) {
		// Guest descriptor bounds must survive allocation merging in the cache.
		vk_buffer.bindVertexBuffers2(0, prepared.count, prepared.buffers.data(),
		                             prepared.offsets.data(), prepared.sizes.data(), nullptr);
	}
}

static void CommitIndexBuffer(vk::CommandBuffer vk_buffer, const PreparedIndexBuffer& prepared) {
	if (prepared.buffer == nullptr) {
		return;
	}
	vk_buffer.bindIndexBuffer(prepared.buffer, prepared.offset, prepared.type);
}

static void LogDrawStateIfNeeded(const CommandBuffer& buffer, const DrawCallInfo& draw,
                                 const DrawRenderState& state, const DrawTargets& targets,
                                 uint32_t index_type_and_size, const void* index_addr) {
	if (!graphics_debug_dump_enabled()) {
		return;
	}

	if (!draw.indexed && !Prospero::IsRectList(buffer.GetUserConfig().GetPrimType())) {
		return;
	}

	static const RenderColorInfo none {};

	const auto& color = targets.color_count != 0 ? targets.colors[0] : none;
	if (state.ps_active) {
		LogDrawTargetState(draw.Name(), color, targets.depth, buffer, state.ps_input_info,
		                   draw.index_count, 0);
	}
	LogDrawInputState(buffer, color, state.vertex_info[0], index_type_and_size, draw.index_count,
	                  index_addr);
}

static void EmitDrawPrimitives(const HW::UserConfig& ucfg, vk::CommandBuffer vk_buffer,
                               const DrawCallInfo& draw, const DrawEmitInfo& emit) {
	switch (ucfg.GetPrimType()) {
		case Prospero::PrimitiveType::kPointList:
		case Prospero::PrimitiveType::kLineList:
		case Prospero::PrimitiveType::kLineStrip:
		case Prospero::PrimitiveType::kTriList:
		case Prospero::PrimitiveType::kTriFan:
		case Prospero::PrimitiveType::kTriStrip:
		case Prospero::PrimitiveType::kRectList:
		case Prospero::PrimitiveType::kPolygon:
		case Prospero::PrimitiveType::kRectListLegacy:
		case Prospero::PrimitiveType::kPatch:
			if (draw.indexed) {
				vk_buffer.drawIndexed(draw.index_count, draw.instance_count, 0, emit.vertex_offset,
				                      emit.first_instance);
			} else {
				vk_buffer.draw(draw.index_count, draw.instance_count,
				               static_cast<uint32_t>(emit.vertex_offset), emit.first_instance);
			}
			break;
		case Prospero::PrimitiveType::kQuadListLegacy:
			EXIT_NOT_IMPLEMENTED((draw.index_count & 0x3u) != 0);
			for (uint32_t i = 0; i < draw.index_count; i += 4) {
				if (draw.indexed) {
					vk_buffer.drawIndexed(4, draw.instance_count, i, emit.vertex_offset,
					                      emit.first_instance);
				} else {
					vk_buffer.draw(4, draw.instance_count,
					               i + static_cast<uint32_t>(emit.vertex_offset),
					               emit.first_instance);
				}
			}
			break;
		default: EXIT("unknown primitive type: %u\n", static_cast<uint32_t>(ucfg.GetPrimType()));
	}
}

bool RenderExecutor::CopyDepthToColor(CommandBuffer& buffer, const DrawCallInfo& draw,
                                      const DrawEmitInfo& emit, const DrawRenderState& state) {
	if (!buffer.GetRegisters().GetRenderControl().copy_depth_to_color) {
		return false;
	}
	auto& ucfg = buffer.GetUserConfig();
	const auto& hw = buffer.GetRegisters();
	auto&       depth = m_targets.depth;
	auto&       color = m_targets.colors[0];
	EXIT_NOT_IMPLEMENTED(
	    !m_context.GetGraphics().maintenance8_enabled ||
	    !Prospero::IsRectList(ucfg.GetPrimType()) || draw.indexed || draw.index_count != 3 ||
	    draw.instance_count != 1 || emit.vertex_offset != 0 || emit.first_instance != 0 ||
	    m_targets.color_count != 1 || color.target_slot != 0 || !depth.image_id ||
	    color.desc.info.samples != 1 || depth.desc.info.extent.width != color.Extent().width ||
	    depth.desc.info.extent.height != color.Extent().height ||
	    depth.desc.view_info.layer_count != 1 || color.desc.view_info.layer_count != 1 ||
	    hw.GetBlendControl(0).enable || state.ps_input_info.ps_pixel_kill_enable ||
	    state.ps_input_info.ps_depth_export_enable ||
	    state.ps_input_info.ps_sample_mask_export_enable);
	vk::ImageAspectFlags feedback;
	const auto rendering = AcquireRenderTargets(buffer, &color, 1, depth, feedback);
	if (depth.load_clear_aspects) {
		buffer.BeginRendering(rendering);
	}
	auto& cache = m_context.GetTextureCache();
	auto& source = cache.GetImage(depth.image_id);
	auto& destination = cache.GetImage(color.image_id);
	EXIT_NOT_IMPLEMENTED((source.backing.format != vk::Format::eD32Sfloat &&
	                      source.backing.format != vk::Format::eD32SfloatS8Uint) ||
	                     destination.backing.format != vk::Format::eR32Sfloat);
	const auto rect = calc_final_scissor(hw.GetScreenViewport(), hw.GetScanModeControl(),
	                                    {rendering.width, rendering.height}, 0);
	if (rect.right > rect.left && rect.bottom > rect.top) {
		const vk::ImageCopy region {
		    {vk::ImageAspectFlagBits::eDepth, depth.desc.view_info.base_level,
		     depth.desc.view_info.base_layer, 1}, {rect.left, rect.top, 0},
		    {vk::ImageAspectFlagBits::eColor, color.desc.view_info.base_level,
		     color.desc.view_info.base_layer, 1}, {rect.left, rect.top, 0},
		    {static_cast<uint32_t>(rect.right - rect.left),
		     static_cast<uint32_t>(rect.bottom - rect.top), 1}};
		buffer.EndRendering();
		const auto command = buffer.Handle();
		source.Transit(vk::ImageLayout::eTransferSrcOptimal, vk::AccessFlagBits2::eTransferRead,
		               {}, command);
		destination.Transit(vk::ImageLayout::eTransferDstOptimal,
		                    vk::AccessFlagBits2::eTransferWrite, {}, command);
		GpuTimer::Note(GpuTimer::ImageCopy);
		command.copyImage(source.backing.image, vk::ImageLayout::eTransferSrcOptimal,
		                  destination.backing.image, vk::ImageLayout::eTransferDstOptimal,
		                  1, &region);
	}
	return true;
}

static void RecordDrawStatsCold(const CommandBuffer& buffer, RenderContext& context,
                                const DrawCallInfo& draw, const DrawRenderState& state,
                                const DrawEmitInfo& emit, const DrawIndexBufferSource& index_source,
                                const PipelineCache::Pipeline&     pipeline,
                                const RenderState&                 rendering,
                                const DynamicState&                dynamic_state,
                                std::span<PreparedBindings* const> stages,
                                const PreparedVertexBuffers&       vertex_bindings,
                                const PreparedIndexBuffer&         index_binding,
                                vk::DeviceAddress mesh_indices, vk::DeviceAddress task_params,
                                bool mesh_active, bool mesh_task,
                                vk::PipelineStageFlags shader_write_stages,
                                uint64_t pass_before_stats, bool ended_for_stats) {
	using namespace DrawStats;
	auto&      collector = DrawStats::Get();
	const auto open_pass = buffer.OpenPass();
	uint64_t   logical_pass = open_pass;
	if (ended_for_stats && pass_before_stats != 0 && pass_before_stats == collector.last_open_pass) {
		logical_pass = collector.last_logical_pass;
	}
	collector.last_open_pass    = open_pass;
	collector.last_logical_pass = logical_pass;

	DrawRecord rec {};
	rec.pass_id       = logical_pass;
	rec.pipeline_id   = reinterpret_cast<uintptr_t>(&pipeline);
	rec.vs_hash       = state.vertex_info[0].stage.module->info.shader_hash;
	rec.ps_hash       = state.ps_active ? state.ps_input_info.stage.module->info.shader_hash : 0;
	rec.targets_hash  = HashRenderState(rendering);
	rec.dynamic_hash  = HashDynamicState(dynamic_state);
	rec.shader_writes = static_cast<bool>(shader_write_stages);

	if (mesh_task) {
		rec.kind = DrawKind::MeshTask;
	} else if (mesh_active) {
		rec.kind = DrawKind::MeshDirect;
	} else if (emit.instance_count_address != 0) {
		rec.kind = DrawKind::InstanceAddrIndirect;
	} else if (emit.indirect.address != 0) {
		rec.kind = emit.indirect.count_address != 0 ? DrawKind::IndirectCount : DrawKind::Indirect;
	} else {
		rec.kind = DrawKind::Direct;
	}

	uint64_t h_img = 0x5001ULL, h_smp = 0x5002ULL, h_buf = 0x5003ULL, h_srt = 0x5004ULL;
	uint64_t h_push = 0x5005ULL;
	for (const auto* stage: stages) {
		HashCombine(h_img, stage->images.size());
		for (const auto& tb: stage->images) {
			HashCombine(h_img, reinterpret_cast<uintptr_t>(static_cast<VkImageView>(tb.image_view)));
			HashCombine(h_img, static_cast<uint64_t>(tb.layout));
		}
		HashCombine(h_smp, stage->samplers.size());
		for (const auto& s: stage->samplers) {
			HashCombine(h_smp, reinterpret_cast<uintptr_t>(static_cast<VkSampler>(s)));
		}
		HashCombine(h_buf, stage->buffers.size());
		for (const auto& b: stage->buffers) {
			HashBufferInfo(h_buf, b);
		}
		HashBufferInfo(h_buf, stage->gds);
		HashBufferInfo(h_buf, stage->shared_memory);
		HashBufferInfo(h_srt, stage->flattened_srt);
		HashBufferInfo(h_srt, stage->flattened_srt_uniform);
		// User data / push data (kept separate from bindings so user-data changes don't double-count as B).
		HashCombine(h_push, stage->shader_data.size());
		for (uint32_t w: stage->shader_data) {
			HashCombine(h_push, w);
		}
	}
	rec.images_hash   = h_img;
	rec.samplers_hash = h_smp;
	rec.buffers_hash  = h_buf;
	rec.srt_hash      = h_srt;
	uint64_t h_bind   = 0x5006ULL;
	HashCombine(h_bind, h_img);
	HashCombine(h_bind, h_smp);
	HashCombine(h_bind, h_buf);
	HashCombine(h_bind, h_srt);
	rec.bindings_hash = h_bind;

	if (mesh_active) {
		if (mesh_task) {
			HashCombine(h_push, static_cast<uint64_t>(task_params));
		} else {
			HashCombine(h_push, draw.index_count);
			HashCombine(h_push, static_cast<uint32_t>(emit.vertex_offset));
			HashCombine(h_push, index_source.guest_element_size);
			HashCombine(h_push, static_cast<uint64_t>(mesh_indices));
		}
	}
	if (state.ps_input_info.object_primitive_id) {
		HashCombine(h_push, buffer.GetUserConfig().GetObjectId());
	}
	const auto vertex_stages = state.VertexStages();
	if (const auto planes = vertex_stages.back().user_clip_planes; planes != 0) {
		const auto& clip = buffer.GetRegisters().GetUserClipPlanes();
		const uint32_t words = std::bit_width(planes) * 4u;
		for (uint32_t i = 0; i < words && i < clip.size(); ++i) {
			HashCombine(h_push, clip[i]);
		}
	}
	rec.push_hash = h_push;

	uint64_t h_vb = 0x5007ULL;
	HashCombine(h_vb, draw.indexed ? 1u : 0u);
	HashCombine(h_vb, mesh_active ? 1u : 0u);
	if (!mesh_active) {
		HashCombine(h_vb, vertex_bindings.count);
		for (uint32_t i = 0; i < vertex_bindings.count; ++i) {
			HashCombine(h_vb, reinterpret_cast<uintptr_t>(static_cast<VkBuffer>(vertex_bindings.buffers[i])));
			HashCombine(h_vb, static_cast<uint64_t>(vertex_bindings.offsets[i]));
			HashCombine(h_vb, static_cast<uint64_t>(vertex_bindings.sizes[i]));
		}
		HashCombine(h_vb, reinterpret_cast<uintptr_t>(static_cast<VkBuffer>(index_binding.buffer)));
		HashCombine(h_vb, static_cast<uint64_t>(index_binding.offset));
		HashCombine(h_vb, static_cast<uint64_t>(index_binding.type));
	} else if (draw.indexed) {
		HashCombine(h_vb, static_cast<uint64_t>(mesh_indices));
		HashCombine(h_vb, index_source.guest_element_size);
	}
	rec.vbib_hash = h_vb;

	uint64_t h_dp = 0x5008ULL;
	HashCombine(h_dp, static_cast<uint64_t>(rec.kind));
	HashCombine(h_dp, draw.indexed ? 1u : 0u);
	HashCombine(h_dp, draw.index_count);
	HashCombine(h_dp, draw.instance_count);
	HashCombine(h_dp, static_cast<uint32_t>(emit.vertex_offset));
	HashCombine(h_dp, emit.first_instance);
	HashCombine(h_dp, emit.indirect.count);
	HashCombine(h_dp, emit.indirect.stride);
	rec.draw_params_hash = h_dp;

	collector.RecordDraw(rec);
	if (emit.indirect.address != 0 || emit.instance_count_address != 0) {
		collector.RecordIndirect(context.GetBufferCache(), emit.indirect.address,
		                         emit.indirect.count, emit.indirect.stride,
		                         emit.indirect.count_address, emit.instance_count_address,
		                         draw.indexed);
	}
}

bool RenderExecutor::LeavesOut(const CommandBuffer& buffer, const DrawCallInfo& draw,
                               const DrawRenderState& state, const DrawEmitInfo& emit,
                               PipelineCache::Pipeline& pipeline, bool writes_buffers) {
	const auto writes_image = [](const ShaderStageRuntime& stage) {
		return std::ranges::any_of(stage.module->info.info.images, &ShaderRecompiler::IR::ImageResource::written) ||
		       stage.module->info.info.uses_gds;
	};
	const auto& hw       = buffer.GetRegisters();
	const auto& depth    = m_targets.depth;
	const auto& dynamic  = m_context.GetCommandScheduler().GetDynamicState();
	const auto& viewport = dynamic.viewports[0];
	const auto& scissor  = dynamic.scissors[0].extent;
	const auto  colors   = std::span {m_targets.colors, m_targets.color_count};
	auto&       cache    = m_context.GetTextureCache();
	LeaveOut::Draw info {
	    .words         = pipeline.words,
	    .counted       = m_context.GetOcclusionQueries().Open(),
	    .writes_memory = writes_buffers ||
	                     std::ranges::any_of(state.VertexStages(), writes_image,
	                                         &ShaderVertexInputInfo::stage) ||
	                     (state.ps_active && writes_image(state.ps_input_info.stage)),
	    .has_color       = state.ps_active && !colors.empty(),
	    .depth_test      = depth.image_id && depth.depth_test_enable,
	    .depth_write     = depth.depth_write_enable,
	    .clears_depth    = depth.depth_clear_enable || depth.stencil_clear_enable,
	    .compare         = depth.depth_compare_op,
	    .blends          = std::ranges::all_of(colors, [&](const RenderColorInfo& color) {
		    return hw.GetBlendControl(color.target_slot).enable &&
		           !hw.GetRenderTarget(color.target_slot).info.blend_bypass;
	    }),
	    .adds            = std::ranges::all_of(colors, [&](const RenderColorInfo& color) {
		    const auto& blend = hw.GetBlendControl(color.target_slot);
		    return blend.enable && !hw.GetRenderTarget(color.target_slot).info.blend_bypass &&
		           blend.color_destblend != static_cast<uint8_t>(Prospero::BlendFactor::kZero);
	    }),
	    // The index count of an indirect draw is the size of its index buffer.
	    .vertices        = emit.indirect.address != 0 || emit.instance_count_address != 0
	                           ? 0
	                           : draw.index_count,
	    .max_vertices    = emit.indirect.address != 0 && !draw.indexed ? 0 : draw.index_count,
	    .reads_target    = !m_pass.plain,
	    .target          = {m_pass.rendering.width, m_pass.rendering.height},
	    .drawable        = {std::min(scissor.width, static_cast<uint32_t>(std::abs(viewport.width))),
	                        std::min(scissor.height, static_cast<uint32_t>(std::abs(viewport.height)))},
	};
	if (Prospero::IsRectList(buffer.GetUserConfig().GetPrimType())) {
		info.vertices = info.max_vertices = 0;
	} else if (buffer.GetUserConfig().GetPrimType() == Prospero::PrimitiveType::kPatch) {
		// Even a single 4-point quad patch tessellates into geometry rather than a 2D quad.
		info.vertices     = std::max(info.vertices, 7u);
		info.max_vertices = std::max(info.max_vertices, 7u);
	}
	info.redrawn = !depth.image_id; // Then only the color targets decide.
	if (depth.image_id) {
		const auto& image = cache.GetImage(depth.image_id);
		info.redrawn      = image.cleared.In(m_frame) && image.cleared.Usual(m_frame);
		info.after_depth_pass = image.depth_only.In(m_frame);
		if (colors.empty()) {
			info.layers = image.info.TransferLayers();
		}
	}
	for (const auto& color: colors) {
		const auto& image = cache.GetImage(color.image_id);
		info.redrawn &= image.drawn.Usual(m_frame);
		info.read_back |= !image.info.IsTiled();
		info.layers = std::max(info.layers, image.info.TransferLayers());
	}
	auto wait = LeaveOut::WhyWait(info, Common::GuestPause::LeftOutDrawWords(),
	                              Common::GuestPause::SkippedDrawWords());
	if (wait == LeaveOut::Wait::None && pipeline.left_out &&
	    m_frame - pipeline.left_out_since >= LeaveOut::MaxFrames) {
		wait = LeaveOut::Wait::TooLong;
	}
	if (wait != LeaveOut::Wait::None) {
		if (!pipeline.awaited) {
			m_leave_out_stats.pipelines[static_cast<size_t>(wait)]++;
		}
		m_context.GetPipelineCache().Await(pipeline);
		return false;
	}
	// Once its pipeline is waited for, waiting costs nothing more.
	if (pipeline.awaited) {
		return false;
	}
	if (!pipeline.left_out) {
		pipeline.left_out       = true;
		pipeline.left_out_since = m_frame;
		m_leave_out_stats.pipelines[0]++;
	}
	m_leave_out_stats.draws_left_out++;
	return true;
}

// For KYTY_CHUNK_TRACE, once the bindings are committed.
static void TraceDraw(TextureCache& textures, const DrawRenderState& state,
                      std::span<PreparedBindings* const> stages, const DrawTargets& targets,
                      const DrawCallInfo& draw, const DrawEmitInfo& emit,
                      const DrawIndexBufferSource& index_source) {
	for (const auto* stage: stages) {
		ChunkTrace::NoteShader(*stage->runtime);
		ChunkTrace::NoteBindings(textures, *stage);
	}
	const auto& vertex = state.vertex_info[0];
	if (vertex.stage.module->info.stage != ShaderType::Mesh) {
		for (int i = 0; i < vertex.buffers_num; i++) {
			ChunkTrace::NoteRange(vertex.buffers[i].addr, VertexBufferDescriptorSize(i, vertex), false);
		}
	}
	if (draw.indexed) {
		ChunkTrace::NoteRange(index_source.address,
		                      uint64_t {draw.index_count} * index_source.guest_element_size, false);
	}
	if (emit.indirect.address != 0) {
		ChunkTrace::NoteRange(emit.indirect.address,
		                      uint64_t {emit.indirect.count} * emit.indirect.stride, false);
	}
	ChunkTrace::NoteRange(emit.indirect.count_address, sizeof(uint32_t), false);
	ChunkTrace::NoteRange(emit.instance_count_address, sizeof(uint32_t), false);
	for (uint32_t i = 0; i < targets.color_count; i++) {
		const auto& color = targets.colors[i];
		ChunkTrace::NoteTarget(textures.GetImage(color.image_id).serial, color.desc.view_info, true);
	}
	if (const auto& depth = targets.depth; depth.image_id) {
		ChunkTrace::NoteTarget(textures.GetImage(depth.image_id).serial, depth.desc.view_info,
		                       static_cast<bool>(depth.AttachmentWriteAspects()));
	}
}

void RenderExecutor::ExecutePreparedDraw(CommandBuffer& buffer, const DrawCallInfo& draw,
                                         const DrawRenderState& state, const DrawEmitInfo& emit,
                                         const DrawIndexBufferSource& index_source) {
	auto&      ucfg                     = buffer.GetUserConfig();
	const bool primitive_restart_enable = state.primitive_restart_enable;
	bool       probed_alone             = false; // KYTY_PASS_PROBE: a full-screen draw.
	if (PassProbe::s_active) [[unlikely]] {
		probed_alone = !draw.indexed && draw.index_count <= 6 && draw.instance_count == 1 &&
		               emit.indirect.address == 0 && emit.instance_count_address == 0;
		m_pass_probe.BeginDraw(
		    fmt::format("draw vs={:016x} ps={:016x}",
		                state.vertex_info[0].stage.module->info.shader_hash,
		                state.ps_active ? state.ps_input_info.stage.module->info.shader_hash : 0),
		    m_targets, probed_alone);
	}
	if (CopyDepthToColor(buffer, draw, emit, state)) {
		if (PassProbe::s_active) [[unlikely]] {
			m_pass_probe.EndDraw(m_targets, {}, true);
		}
		return;
	}
	const auto  vertex_stages = state.VertexStages();
	const bool  mesh_active   = state.vertex_info[0].stage.module->info.stage == ShaderType::Mesh;
	const bool  mesh_task     = state.vertex_info[0].stage.module->mesh_task;
	const auto& mesh          = state.vertex_info[0].mesh;
	const auto& limits        = m_context.GetGraphics().mesh_shader_properties;
	uint32_t    mesh_groups   = 0;
	if (mesh_active) {
		EXIT_NOT_IMPLEMENTED(mesh.fast_launch && (draw.indexed || primitive_restart_enable));
		static std::atomic_bool restart_warned = false;
		if (primitive_restart_enable && !restart_warned.exchange(true, std::memory_order_relaxed)) {
			std::printf("Warning: primitive restart is not implemented for mesh shaders; "
			            "continuing draw (primitive=%u indexed=%u)\n",
			            static_cast<uint32_t>(ucfg.GetPrimType()), draw.indexed);
		}
		if (mesh.primitives_per_group == 0) {
			EXIT("unsupported mesh draw: primitive=%u indexed=%u restart=%u\n",
			     static_cast<uint32_t>(ucfg.GetPrimType()), draw.indexed, primitive_restart_enable);
		}
	}
	if (mesh_task) {
		EXIT_NOT_IMPLEMENTED(emit.indirect.count > std::min(limits.maxTaskWorkGroupCount[0],
		                                                    limits.maxTaskWorkGroupTotalCount));
	} else if (mesh_active) {
		const auto primitives = mesh.InputPrimitiveCount(draw.index_count);
		if (primitives == 0 || draw.instance_count == 0) {
			return;
		}
		mesh_groups = (primitives - 1u) / mesh.primitives_per_group + 1u;
		if (mesh_groups > limits.maxMeshWorkGroupCount[0] ||
		    draw.instance_count > limits.maxMeshWorkGroupCount[1] ||
		    static_cast<uint64_t>(mesh_groups) * draw.instance_count >
		        limits.maxMeshWorkGroupTotalCount) {
			EXIT("mesh draw exceeds host workgroup limits: %ux%u\n", mesh_groups,
			     draw.instance_count);
		}
	}

	// Mesh shaders read the original guest indices in whole DWORDs by device address. Their buffer
	// exists before the descriptors bind, so creating it merges no buffer this draw binds.
	uint64_t index_begin = 0;
	uint64_t index_end   = 0;
	if (mesh_active && draw.indexed) {
		const auto size = static_cast<uint64_t>(draw.index_count) * index_source.guest_element_size;
		index_begin     = index_source.address & ~uint64_t {3};
		index_end       = (index_source.address + size + 3u) & ~uint64_t {3};
		(void)m_context.GetBufferCache().FindBuffer(index_begin, index_end - index_begin);
	}
	auto&                            bindings = m_graphics_bindings;
	std::array<PreparedBindings*, 4> descriptor_stages {};
	uint32_t                         stage_count = 0;
	for (uint32_t i = 0; i < vertex_stages.size(); i++) {
		const auto& stage                = state.vertex_info[i].stage;
		descriptor_stages[stage_count++] = &BindingsOf(stage, bindings.vertex[i]);
		PrepareBindings(stage, *descriptor_stages[stage_count - 1u]);
	}
	if (state.ps_active) {
		const auto& stage                = state.ps_input_info.stage;
		descriptor_stages[stage_count++] = &BindingsOf(stage, bindings.pixel);
		PrepareBindings(stage, *descriptor_stages[stage_count - 1u]);
	}
	const auto stages = std::span {descriptor_stages.data(), stage_count};
	PrepareGraphicsBindings(stages, m_targets);
	PreparedVertexBuffers        vertex_bindings;
	PreparedIndexBuffer          index_binding;
	vk::DeviceAddress            mesh_indices = 0;
	std::pair<Buffer*, uint64_t> args_buffer {};
	std::pair<Buffer*, uint64_t> count_buffer {};
	const auto                   acquire_buffers = [&] {
		if (!mesh_active) {
			AcquireVertexBuffers(buffer, state.vertex_info[0], state.vertex_ranges, vertex_bindings);
			index_binding = PrepareIndexBuffer(buffer, index_source);
		} else if (draw.indexed) {
			const auto [indices, offset] =
			    m_context.GetBufferCache().ObtainBuffer(index_begin, index_end - index_begin, false);
			mesh_indices = indices->BufferDeviceAddress() + offset + (index_source.address & 3u);
		}
		if (emit.indirect.address != 0) {
			const auto size = static_cast<uint64_t>(emit.indirect.count - 1) * emit.indirect.stride +
			                  (draw.indexed ? sizeof(vk::DrawIndexedIndirectCommand)
			                                : sizeof(vk::DrawIndirectCommand));
			args_buffer = m_context.GetBufferCache().ObtainBuffer(emit.indirect.address, size, false);
			EXIT_IF((args_buffer.second & 3u) != 0);
		}
		if (emit.instance_count_address != 0) {
			// The GPU completes the arguments of an otherwise direct draw.
			auto&                         cache  = m_context.GetBufferCache();
			auto&                         stream = cache.GetUtilityBuffer(MemoryUsage::Stream);
			const vk::DrawIndirectCommand args {draw.index_count, 0,
			                                    static_cast<uint32_t>(emit.vertex_offset),
			                                    emit.first_instance};
			args_buffer = {&stream, stream.Copy(&args, sizeof(args), sizeof(uint32_t))};
			const std::pair<uint32_t, uint64_t> count {
			    offsetof(vk::DrawIndirectCommand, instanceCount) / sizeof(uint32_t),
			    emit.instance_count_address};
			cache.CopyWordsToStream({&count, 1}, args_buffer.second);
		}
		if (emit.indirect.count_address != 0) {
			count_buffer = m_context.GetBufferCache().ObtainBuffer(emit.indirect.count_address,
			                                                       sizeof(uint32_t), false);
		}
	};
	// A buffer made for one of these ranges takes the place of those it overlaps, which the stages or an
	// earlier range may have bound: stores would be lost in the old one, and it may be gone before the draw
	// runs. So all are bound again. What is made is then there, so that ends.
	const auto& buffer_cache = m_context.GetBufferCache();
	auto        table        = buffer_cache.PageTableChanges();
	for (;;) {
		acquire_buffers();
		const auto now = buffer_cache.PageTableChanges();
		if (now == table) [[likely]] break;
		table = now;
		PerfDiag::GetStats().draws_rebound.fetch_add(1, std::memory_order_relaxed);
		for (auto* stage: stages) {
			RebindBuffers(*stage);
		}
	}
	auto& pipeline = m_context.GetPipelineCache().GetGraphicsPipeline(buffer, state, m_targets);
	vk::ImageAspectFlags feedback_aspects;
	if (!ContinuesPass(buffer)) {
		m_pass.rendering = AcquireRenderTargets(buffer, m_targets.colors, m_targets.color_count,
		                                        m_targets.depth, feedback_aspects, stages);
		// shortcut: loading a target can make a buffer as well, and binding again here could change layouts
		// that are chosen already. Only counted, until a game is seen to do it.
		if (buffer_cache.PageTableChanges() != table) [[unlikely]] {
			PerfDiag::GetStats().draws_outdated.fetch_add(1, std::memory_order_relaxed);
		}
		const auto& cache   = m_context.GetTextureCache();
		const auto  sampled = [&](ImageId id) { return cache.m_slot_images[id].binding.is_bound; };
		m_pass.plain = !(m_targets.depth.image_id && sampled(m_targets.depth.image_id)) &&
		               std::none_of(m_targets.colors, m_targets.colors + m_targets.color_count,
		                            [&](const RenderColorInfo& color) { return sampled(color.image_id); });
	}
	const auto& rendering = m_pass.rendering;
	vk::DeviceAddress task_params = 0;
	if (mesh_task) {
		const MeshTaskParams params {
		    .records        = args_buffer.first->BufferDeviceAddress() + args_buffer.second,
		    .index_address  = mesh_indices,
		    .stride         = emit.indirect.stride,
		    .index_size     = index_source.guest_element_size,
		    .index_limit    = draw.index_count,
		    .primitive_size = mesh.InputPrimitiveSize(),
		    .group_step     = mesh.primitives_per_group * mesh.InputPrimitiveStep(),
		    .max_groups     = limits.maxMeshWorkGroupCount[0],
		    .max_instances  = limits.maxMeshWorkGroupCount[1],
		    .max_total      = limits.maxMeshWorkGroupTotalCount,
		};
		auto& stream = m_context.GetBufferCache().GetUtilityBuffer(MemoryUsage::Stream);
		task_params  = stream.BufferDeviceAddress() + stream.Copy(&params, sizeof(params), 8);
	}

	if (probed_alone) [[unlikely]] {
		m_pass_probe.Inputs(stages);
	}

	// Resource preparation above may synchronously finish and restart the scheduler. From this
	// point onward, every operation targets the current command buffer and cannot touch guest
	// memory.
	const bool synced    = buffer.IsSynced(); // Handle forgets it.
	auto       vk_buffer = buffer.Handle();
	if (!mesh_active) {
		CommitVertexBuffers(vk_buffer, vertex_bindings);
	}
	CommitBindings(buffer, vk::PipelineBindPoint::eGraphics, pipeline, stages);
	if (ChunkTrace::g_enabled) [[unlikely]] {
		TraceDraw(m_context.GetTextureCache(), state, stages, m_targets, draw, emit, index_source);
	}
	if (!mesh_active) {
		CommitIndexBuffer(vk_buffer, index_binding);
	}
	using ShaderRecompiler::IR::PushData;
	if (mesh_active) {
		std::array<uint32_t, PushData::MeshDrawDwordCount> draw_data {};
		if (mesh_task) {
			draw_data[0] = static_cast<uint32_t>(task_params);
			draw_data[1] = static_cast<uint32_t>(task_params >> 32u);
		} else {
			draw_data = {draw.index_count,
			             static_cast<uint32_t>(emit.vertex_offset),
			             index_source.guest_element_size,
			             static_cast<uint32_t>(mesh_indices),
			             static_cast<uint32_t>(mesh_indices >> 32u)};
		}
		vk_buffer.pushConstants(pipeline.pipeline_layout, pipeline.push_stages, 0,
		                        sizeof(draw_data), draw_data.data());
	}
	if (state.ps_input_info.object_primitive_id) {
		const auto object_id = buffer.GetUserConfig().GetObjectId();
		vk_buffer.pushConstants(pipeline.pipeline_layout, pipeline.push_stages,
		                        PushData::ObjectIdDword * sizeof(uint32_t), sizeof(object_id), &object_id);
	}
	if (const auto planes = vertex_stages.back().user_clip_planes; planes != 0) {
		vk_buffer.pushConstants(pipeline.pipeline_layout, pipeline.push_stages,
		                        PushData::UserClipPlaneDword * sizeof(uint32_t),
		                        std::bit_width(planes) * 4u * sizeof(uint32_t),
		                        buffer.GetRegisters().GetUserClipPlanes().data());
	}

	auto& dynamic_state = m_context.GetCommandScheduler().GetDynamicState();
	UpdateGraphicsDynamicState(buffer, dynamic_state, vertex_stages.back(), m_targets.depth,
	                           rendering, m_shadow_probes);
	dynamic_state.SetAttachmentFeedbackLoopAspects(feedback_aspects);
	dynamic_state.Commit(m_context.GetGraphics(), vk_buffer);

	vk::PipelineStageFlags shader_write_stages = {};
	for (const auto& stage: vertex_stages) {
		if (HasShaderBufferWrites(stage.stage)) {
			shader_write_stages |= ShaderPipelineStages(NativeShaderStage(stage.logical_stage));
		}
	}
	if (state.ps_active && HasShaderBufferWrites(state.ps_input_info.stage)) {
		shader_write_stages |= vk::PipelineStageFlagBits::eFragmentShader;
	}
	if (shader_write_stages) {
		// As for dispatches, buffer writes wait for earlier accesses to the memory, unless a full barrier
		// came after them. Handle ordered the dispatches since.
		buffer.EndRendering();
		if (!synced) {
			ShaderWriteHazardBarrier(vk_buffer, shader_write_stages);
		}
	}
	uint64_t pass_before_stats = 0;
	bool     ended_for_stats   = false;
	if (DrawStats::Enabled()) [[unlikely]] {
		pass_before_stats = buffer.OpenPass();
		if (emit.indirect.address != 0 || emit.instance_count_address != 0) {
			ended_for_stats = DrawStats::Get().QueueGpuIndirectCopy(
			    buffer, m_context.GetBufferCache(), m_context.GetGraphics(),
			    m_context.GetCommandScheduler(), emit.indirect.address, emit.indirect.count,
			    emit.indirect.stride, emit.indirect.count_address, emit.instance_count_address,
			    draw.indexed, args_buffer, count_buffer);
		}
	}
	buffer.BeginRendering(rendering);
	if (DrawStats::Enabled()) [[unlikely]] {
		RecordDrawStatsCold(buffer, m_context, draw, state, emit, index_source, pipeline,
		                    rendering, dynamic_state, stages, vertex_bindings, index_binding,
		                    mesh_indices, task_params, mesh_active, mesh_task, shader_write_stages,
		                    pass_before_stats, ended_for_stats);
	}
	m_pass.number = m_pass.plain ? buffer.OpenPass() : 0;
	m_pass.epoch  = m_context.GetResolveCache().Epoch();
	if (pipeline.Ready() == nullptr && !pipeline.loading && Common::GuestPause::LeavesOutDraws())
	    [[unlikely]] {
		// The pass, its clears, barriers and all state are recorded, and the next draw binds its own
		// pipeline.
		if (LeavesOut(buffer, draw, state, emit, pipeline, static_cast<bool>(shader_write_stages))) {
			if (PassProbe::s_active) [[unlikely]] {
				m_pass_probe.Note("draw left out: its pipeline is not ready");
			}
			return;
		}
	}
	pipeline.Bind(vk_buffer, vk::PipelineBindPoint::eGraphics);
	auto&         occlusion_queries = m_context.GetOcclusionQueries();
	const int32_t occlusion_query   = occlusion_queries.Begin(vk_buffer);
	auto&         gpu_timer         = m_context.GetCommandScheduler().GetGpuTimer();
	const auto    span              = gpu_timer.BeginSpan(
	    state.ps_active ? state.ps_input_info.stage.module->info.shader_hash
	                                  : state.vertex_info[0].stage.module->info.shader_hash, false, buffer.OpenPass());
	if (mesh_task) {
		vk_buffer.drawMeshTasksEXT(emit.indirect.count, 1, 1);
	} else if (mesh_active) {
		vk_buffer.drawMeshTasksEXT(mesh_groups, draw.instance_count, 1);
	} else if (args_buffer.first == nullptr) {
		EmitDrawPrimitives(ucfg, vk_buffer, draw, emit);
	} else if (emit.instance_count_address != 0) {
		vk_buffer.drawIndirect(args_buffer.first->Handle(), args_buffer.second, 1,
		                       sizeof(vk::DrawIndirectCommand));
	} else if (count_buffer.first != nullptr) {
		const auto args  = args_buffer.first->Handle();
		const auto count = count_buffer.first->Handle();
		if (draw.indexed) {
			vk_buffer.drawIndexedIndirectCount(args, args_buffer.second, count, count_buffer.second,
			                                   emit.indirect.count, emit.indirect.stride);
		} else {
			vk_buffer.drawIndirectCount(args, args_buffer.second, count, count_buffer.second,
			                            emit.indirect.count, emit.indirect.stride);
		}
	} else if (draw.indexed) {
		vk_buffer.drawIndexedIndirect(args_buffer.first->Handle(), args_buffer.second,
		                              emit.indirect.count, emit.indirect.stride);
	} else {
		vk_buffer.drawIndirect(args_buffer.first->Handle(), args_buffer.second,
		                       emit.indirect.count, emit.indirect.stride);
	}
	gpu_timer.EndSpan(span);
	occlusion_queries.End(vk_buffer, occlusion_query);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::Draws);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::DrawInstances, draw.instance_count);

	if (shader_write_stages) {
		buffer.EndRendering();
		ShaderWriteBarrier(vk_buffer, shader_write_stages);
	}
	if (state.ps_active) {
		NoteFrameGenerationPass(state.ps_input_info.stage);
	}
	if (PassProbe::s_active) [[unlikely]] {
		m_pass_probe.EndDraw(m_targets, stages, probed_alone);
	}
}

// Whether a stage after the LS reads a register that the packet writes a record's offset to. Only the
// LS gets the offsets from the GPU.
static bool LaterPatchStageReadsOffsets(const DrawRenderState& state, const DrawIndirectArgs& indirect) {
	const auto reads = [](const ShaderVertexInputInfo& stage, const ShaderIndirectOffsets& offsets) {
		constexpr uint32_t base = 8; // Of the user data in both stages.
		return std::ranges::any_of(stage.stage.module->info.info.user_data_registers, [&](uint32_t reg) {
			return reg == base + offsets.vertex || reg == base + offsets.instance;
		});
	};
	return state.VertexStages().size() == 3 && (reads(state.vertex_info[1], indirect.offsets) ||
	                                            reads(state.vertex_info[2], indirect.evaluation_offsets));
}

// Vulkan offsets for a prepared draw, or nullopt when its indirect records need the CPU:
// quad-list draws for counts, tessellation draws whose later stages read the offsets and mesh draws
// without room for the task payload. Indirect records carry their own offsets.
static std::optional<DrawEmitInfo> ResolveDrawEmit(const HW::UserConfig&   ucfg,
                                                   const DrawRenderState&  state,
                                                   DrawOffsetSource        source,
                                                   int32_t                 first_vertex,
                                                   uint32_t                first_instance,
                                                   const DrawIndirectArgs& indirect) {
	const auto& vs = state.vertex_info[0];
	if ((indirect.address != 0 || source == DrawOffsetSource::IndirectArgs) &&
	    ucfg.GetIndexOffset() != 0) {
		static std::once_flag warning_once;
		std::call_once(warning_once, [&] {
			Log::WriteToConsoleAndLog(fmt::format(
			    "GPU: indirect draw ignores GE_INDX_OFFSET=0x{:08x}; geometry may be incorrect.\n",
			    ucfg.GetIndexOffset()));
		});
	}
	if (indirect.address != 0) {
		if (!vs.indirect_draw ||
		    ucfg.GetPrimType() == Prospero::PrimitiveType::kQuadListLegacy ||
		    vs.indirect_offsets != indirect.offsets || LaterPatchStageReadsOffsets(state, indirect) ||
		    // Task shader launches take their draw count from the CPU.
		    (indirect.count_address != 0 && vs.stage.module->info.stage == ShaderType::Mesh)) {
			return std::nullopt;
		}
		return DrawEmitInfo {.indirect = indirect};
	}
	if (source == DrawOffsetSource::IndirectArgs) {
		// Native fetches consume the patched SGPRs; rewritten fetches need Vulkan offsets.
		return vs.has_dynamic_vertex_fetch ? DrawEmitInfo {first_vertex, first_instance} : DrawEmitInfo {};
	}
	const auto [vertex_offset, instance_offset] = ResolveDrawOffsets(ucfg.GetIndexOffset(), vs);
	return DrawEmitInfo {vertex_offset + first_vertex, instance_offset};
}

// Three frames of version 02.002.000 of the game are listed without being asked, in one piece each, as
// its log is all there is to see which draws are missing in it.
static bool ListsByItself() {
	std::string title, version;
	return Loader::SystemContentParamSfoGetString("TITLE_ID", &title) && title == "PPSA26344" &&
	       Loader::SystemContentParamSfoGetString("APP_VER", &version) && version == "02.002.000";
}

// KYTY_DRAW_LIST=<n> logs one line for every draw of each n-th guest frame.
static void ListDraw(const CommandBuffer& buffer, const DrawCallInfo& draw,
                     const DrawRenderState& state, const DrawTargets& targets, bool indirect,
                     const char* result) {
	static const int period = [] {
		const char* value = std::getenv("KYTY_DRAW_LIST");
		return value != nullptr ? std::atoi(value) : 0;
	}();
	static const bool by_itself = ListsByItself();
	if (period <= 0 && !by_itself) [[likely]] {
		return;
	}
	static std::string collected; // Of a frame that is listed by itself, at most 3000 draws or 0.8 MB.
	static int         left = 0;
	const auto         frame  = buffer.GetContext().GetGpu().GetFrameNum();
	const bool         itself = by_itself && (frame == 5000 || frame == 10000 || frame == 20000);
	if (!itself && !collected.empty()) [[unlikely]] {
		Log::WriteToConsoleAndLog(collected);
		collected = {};
		left      = 0;
	}
	if (!itself && (period <= 0 || frame % period != 0)) {
		return;
	}
	const auto hash = [](const ShaderStageRuntime& stage) {
		return stage.module != nullptr ? stage.module->info.shader_hash : 0;
	};
	const auto& hw    = buffer.GetRegisters();
	const auto& vs    = buffer.GetShaders().GetVs();
	const auto& depth = hw.GetDepthControl();
	const auto& mode  = hw.GetModeControl();
	const auto  marker =
	    g_guest_markers ? fmt::format(" marker=\"{}\"", GuestMarkers::Current()) : std::string {};
	auto line = fmt::sprintf(
	     "DRAW frame=%d %s vs=%016" PRIx64 " ps=%016" PRIx64 " es=%010" PRIx64 " hs=%010" PRIx64
	     " prim=%u count=%u inst=%u%s%s rt=%02x/%u depth=%010" PRIx64
	     " z=%d/%d/%u stencil=%d/%u cull=%d%d face=%d%s\n",
	     frame, result, hash(state.vertex_info[0].stage),
	     state.ps_active ? hash(state.ps_input_info.stage) : 0, vs.es_regs.data_addr,
	     vs.hs_regs.data_addr, static_cast<uint32_t>(buffer.GetUserConfig().GetPrimType()),
	     draw.index_count, draw.instance_count, draw.indexed ? " indexed" : "",
	     indirect ? " indirect" : "", state.mrt_mask, targets.color_count,
	     targets.depth.image_id ? targets.depth.desc.info.data.address : 0, depth.z_enable,
	     depth.z_write_enable, depth.zfunc, depth.stencil_enable, depth.stencilfunc,
	     mode.cull_front, mode.cull_back, mode.face, marker.c_str());
	if (!itself) {
		LOGF("%s", line.c_str());
	} else if (collected.empty() ? (left = 3000) != 0 : left > 0) {
		left--;
		collected += line;
	}
}

// The state of the noted draw, or a new one for a draw nobody prepared.
static DrawRenderState& DrawState(NotedDraw* noted, std::optional<DrawRenderState>& own,
                                  const DrawIndirectArgs& indirect) {
	if (noted != nullptr && noted->ready) {
		noted->state.primitive_restart_enable = false;
		return noted->state;
	}
	return own.emplace(DrawRenderState {.indirect_offsets = indirect.offsets,
	                                    .indirect_draw    = indirect.address != 0});
}

// Draws that run as host copies or clears, or as one host draw per quad, take their instance count
// from the host: with zero instances they must do nothing.
static bool DrawNeedsHostInstanceCount(const CommandBuffer& buffer) {
	const auto& hw       = buffer.GetRegisters();
	const auto  mode     = hw.GetColorControl().mode;
	const auto& override = hw.GetDepthRenderOverride();
	return (mode != static_cast<uint8_t>(CbColorMode::Disable) &&
	        mode != static_cast<uint8_t>(CbColorMode::Normal)) ||
	       override.force_z_dirty || override.force_stencil_dirty ||
	       hw.GetRenderControl().copy_depth_to_color ||
	       buffer.GetUserConfig().GetPrimType() == Prospero::PrimitiveType::kQuadListLegacy;
}

// As ResolveDrawEmit decides once the shaders are known: patches with offsets in registers, mesh shaders
// and quad lists.
bool IndirectDrawMayNeedCpu(const HW::Context& hw, const HW::UserConfig& ucfg,
                            const HW::Shader& shaders, const DrawIndirectArgs& records) {
	const auto type = ucfg.GetPrimType();
	if (type == Prospero::PrimitiveType::kPatch) [[unlikely]] {
		constexpr ShaderIndirectOffsets none {};
		return records.offsets != none || records.evaluation_offsets != none;
	}
	return type == Prospero::PrimitiveType::kQuadListLegacy ||
	       (hw.GetShaderStages() & 0x20u) != 0 || shaders.GetVs().gs_regs.rsrc2.lds_size != 0;
}

static bool HasOnlyEmptyRecords(BufferCache& cache, const DrawIndirectArgs& records, bool indexed) {
	const auto size = uint64_t {records.count - 1u} * records.stride +
	                  (indexed ? sizeof(vk::DrawIndexedIndirectCommand) : sizeof(vk::DrawIndirectCommand));
	if (records.count == 0 || cache.HasGpuDirtyBytes(records.address, size)) {
		return false;
	}
	for (uint32_t i = 0; i < records.count; i++) {
		// Both kinds of records begin with the index or vertex count and the instance count.
		std::array<uint32_t, 2> counts {};
		if (!LibKernel::Memory::TryReadBacking(records.address + uint64_t {i} * records.stride,
		                                       counts.data(), sizeof(counts)) ||
		    (counts[0] != 0 && counts[1] != 0)) {
			return false;
		}
	}
	return true;
}

bool RenderExecutor::DrawsNothing(const CommandBuffer& buffer, const DrawIndirectArgs& records,
                                  bool indexed) {
	// KYTY_SKIP_EMPTY_DRAWS=0 records these draws like all others.
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_SKIP_EMPTY_DRAWS");
		return value == nullptr || value[0] != '0';
	}();
	if (!enabled || records.count_address != 0 ||
	    !HasOnlyEmptyRecords(m_context.GetBufferCache(), records, indexed)) {
		return false;
	}
	const auto& hw      = buffer.GetRegisters();
	const auto& shaders = buffer.GetShaders();
	const auto& control = hw.GetRenderControl();
	// The pass clears depth and stencil even if nothing is drawn. The CPU also patches the user SGPRs.
	if (DrawNeedsHostInstanceCount(buffer) || control.depth_clear_enable ||
	    control.stencil_clear_enable || hw.HasObjectPrimitiveIdOutput() ||
	    IndirectDrawMayNeedCpu(hw, buffer.GetUserConfig(), shaders, records)) {
		return false;
	}
	// The first draw to a target finds or creates its image and applies its pending clears.
	const auto mrt_mask   = m_target_registers.mrt_mask;
	const auto write_mask = shaders.GetPs().ps_regs.data_addr != 0
	                            ? hw.GetRenderTargetMask() & hw.GetShaderRegisters().m_cbShaderMask
	                            : 0u;
	for (uint32_t slot = 0; slot < RENDER_COLOR_ATTACHMENTS_MAX; slot++) {
		if (render_target_mask_slot(write_mask, slot) != 0 && (mrt_mask & (1u << slot)) == 0 &&
		    hw.GetRenderTarget(slot).base.addr != 0) {
			return false;
		}
	}
	const bool kept = KeepTargets(hw, mrt_mask);
	ResetBindings();
	if (!kept) {
		return false;
	}
	if (const auto& depth = m_targets.depth;
	    depth.image_id && depth.desc.info.metadata.kind == ImageMetadataKind::Htile) {
		const auto& view = depth.desc.view_info;
		for (uint32_t layer = 0; layer < view.layer_count; layer++) {
			if (m_context.GetTextureCache().IsMetaCleared(depth.desc.info.metadata.range.address,
			                                              view.base_layer + layer)) {
				return false;
			}
		}
	}
	if (DrawStats::Enabled()) [[unlikely]] {
		DrawStats::RecordIndirectCpuFallbackZero();
	}
	return true;
}

static std::string_view DrawKindName(bool indirect, bool noted) {
	return indirect ? (noted ? "indirect draw of a run" : "indirect draw") : noted ? "draw of a run" : "draw";
}

bool RenderExecutor::DrawIndex(CommandBuffer& buffer, const DrawIndexArgs& args,
                               NotedDraw* noted) {
	KYTY_PROFILER_FUNCTION();
	const ChunkTrace::Work traced('G');

	EXIT_IF(args.offset_source == DrawOffsetSource::DrawState && args.first_instance != 0);
	m_context.GetCommandScheduler().PopBeforeWork();
	auto& ucfg   = buffer.GetUserConfig();
	auto& sh_ctx = buffer.GetShaders();

	Common::LockGuard lock(m_context.GetMutex());
	if (args.index_count == 0 || (args.instance_count == 0 && args.indirect.address == 0)) {
		if (DrawStats::Enabled() && args.offset_source == DrawOffsetSource::IndirectArgs &&
		    args.instance_count == 0) [[unlikely]] {
			DrawStats::RecordIndirectCpuFallbackZero();
		}
		return true;
	}

	if (PassProbe::s_active) [[unlikely]] {
		m_pass_probe.BeforeDraw(buffer.GetRegisters());
	}
	if (ConsumeMetadataColorOperation(buffer) || DepthStencilCopy(buffer) ||
	    ResolveColorTargets(buffer)) {
		if (PassProbe::s_active) [[unlikely]] {
			m_pass_probe.Begin("draw");
			m_pass_probe.Note("not run: taken as a clear, resolve or copy, whose result is not examined");
		}
		ResetBindings();
		return true;
	}

	const bool is_patch = ucfg.GetPrimType() == Prospero::PrimitiveType::kPatch;
	std::chrono::steady_clock::time_point patch_t0;
	if (is_patch) [[unlikely]] {
		patch_t0 = std::chrono::steady_clock::now();
	}
	const auto patch_elapsed_ns = [&] {
		return static_cast<uint64_t>((std::chrono::steady_clock::now() - patch_t0).count());
	};

	if (!DrawHasValidVertexShader(sh_ctx)) {
		return true;
	}

	if (args.indirect.address != 0 && DrawsNothing(buffer, args.indirect, true)) {
		return true;
	}

	if (graphics_debug_dump_enabled()) {
		LOGF("GraphicsRenderDrawIndex():Shader:\n");
		uc_print("GraphicsRenderDrawIndex():UserConfig:", ucfg);
		hw_print(buffer);

		LOGF("GraphicsRenderDrawIndex():Parameters:\n"
		     "\t index_type_and_size = 0x%08" PRIx32 "\n"
		     "\t index_count         = 0x%08" PRIx32 "\n"
		     "\t index_addr          = 0x%016" PRIx64 "\n"
		     "\t instance_count      = 0x%08" PRIx32 "\n"
		     "\t base_vertex         = 0x%08" PRIx32 "\n"
		     "\t first_instance      = 0x%08" PRIx32 "\n",
		     args.index_type_and_size, args.index_count,
		     reinterpret_cast<uint64_t>(args.index_addr), args.instance_count,
		     static_cast<uint32_t>(args.base_vertex), args.first_instance);
	}

	uc_check(ucfg);

	hw_check(buffer);

	std::optional<DrawRenderState> own_state;
	auto& state = DrawState(noted, own_state, args.indirect);
	m_draw_kind = DrawKindName(args.indirect.address != 0, noted != nullptr);
	const DrawCallInfo draw {true, args.index_count, args.instance_count};
	if (!GetDrawTopology(ucfg, state.topology)) {
		ListDraw(buffer, draw, state, {}, state.indirect_draw, "no-topology");
		if (is_patch) [[unlikely]] {
			m_shadow_probes.NoteDroppedPatches(buffer, TessDropReason::Disabled, patch_elapsed_ns());
		}
		return true;
	}

	DrawIndexBufferSource index_source {};
	index_source.address = reinterpret_cast<uint64_t>(args.index_addr);
	switch (static_cast<Prospero::IndexType>(args.index_type_and_size)) {
		case Prospero::IndexType::kIndex16: index_source.guest_element_size = 2; break;
		case Prospero::IndexType::kIndex32: index_source.guest_element_size = 4; break;
		case Prospero::IndexType::kIndex8: index_source.guest_element_size = 1; break;
		default: EXIT("unknown index_type_and_size: %u\n", args.index_type_and_size);
	}
	index_source.size = static_cast<uint64_t>(args.index_count) * index_source.guest_element_size;
	// Read here with plain loads, which get GPU-written bytes only from a page that is closed.
	if (index_source.guest_element_size == 1 || (ucfg.GetPrimitiveResetControl() & 1u) != 0)
	    [[unlikely]] {
		auto& pages = m_context.GetPageManager();
		if (pages.AwaitsClose(index_source.address, index_source.size)) {
			pages.FinishCloses();
		}
	}
	state.primitive_restart_enable = ResolvePrimitiveRestart(buffer, index_source);

	std::vector<uint16_t> expanded_indices;
	if (index_source.guest_element_size == 1) {
		EXIT_NOT_IMPLEMENTED(args.index_addr == nullptr);
		const auto* src = static_cast<const uint8_t*>(args.index_addr);
		expanded_indices.resize(args.index_count);
		for (uint32_t i = 0; i < args.index_count; i++) {
			expanded_indices[i] =
			    state.primitive_restart_enable && src[i] == 0xffu ? 0xffffu : src[i];
		}
		index_source.host_data = expanded_indices.data();
		index_source.size      = expanded_indices.size() * sizeof(uint16_t);
	}

	if (!PrepareDrawRenderState(buffer, draw, state, noted)) {
		ListDraw(buffer, draw, state, m_targets, state.indirect_draw, "dropped");
		if (is_patch) [[unlikely]] {
			m_shadow_probes.NoteDroppedPatches(
			    buffer,
			    state.tess_drop != TessDropReason::None ? state.tess_drop : TessDropReason::Other,
			    patch_elapsed_ns());
		}
		ResetBindings();
		return true;
	}

	LogDrawStateIfNeeded(buffer, draw, state, m_targets, args.index_type_and_size, args.index_addr);
	const auto emit = ResolveDrawEmit(ucfg, state, args.offset_source, args.base_vertex,
	                                  args.first_instance, args.indirect);
	ListDraw(buffer, draw, state, m_targets, state.indirect_draw, emit ? "drawn" : "by-cpu");
	if (emit) {
		ExecutePreparedDraw(buffer, draw, state, *emit, index_source);
		if (is_patch) [[unlikely]] {
			m_shadow_probes.NoteTessDraw(buffer, draw.index_count, draw.instance_count, state,
			                             m_targets, emit->indirect.address != 0,
			                             args.offset_source == DrawOffsetSource::IndirectArgs,
			                             patch_elapsed_ns());
		}
	} else if (is_patch) [[unlikely]] {
		m_shadow_probes.NoteTessIndirectAttempt(buffer, patch_elapsed_ns());
	}
	ResetBindings();
	return emit.has_value();
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
bool RenderExecutor::DrawAuto(CommandBuffer& buffer, const DrawAutoArgs& args,
                              NotedDraw* noted) {
	KYTY_PROFILER_FUNCTION();
	const ChunkTrace::Work traced('G');

	EXIT_IF(args.offset_source == DrawOffsetSource::DrawState && args.first_instance != 0);
	m_context.GetCommandScheduler().PopBeforeWork();
	auto& ucfg   = buffer.GetUserConfig();
	auto& sh_ctx = buffer.GetShaders();

	Common::LockGuard lock(m_context.GetMutex());
	if (args.indirect.address == 0 &&
	    (args.vertex_count == 0 ||
	     (args.instance_count == 0 && args.instance_count_address == 0))) {
		if (DrawStats::Enabled() && args.offset_source == DrawOffsetSource::IndirectArgs &&
		    args.instance_count == 0) [[unlikely]] {
			DrawStats::RecordIndirectCpuFallbackZero();
		}
		return true;
	}
	if (args.instance_count_address != 0 && DrawNeedsHostInstanceCount(buffer)) {
		return false;
	}

	if (PassProbe::s_active) [[unlikely]] {
		m_pass_probe.BeforeDraw(buffer.GetRegisters());
	}
	if (ConsumeMetadataColorOperation(buffer) || DepthStencilCopy(buffer) ||
	    ResolveColorTargets(buffer)) {
		if (PassProbe::s_active) [[unlikely]] {
			m_pass_probe.Begin("draw");
			m_pass_probe.Note("not run: taken as a clear, resolve or copy, whose result is not examined");
		}
		ResetBindings();
		return true;
	}

	const bool is_patch = ucfg.GetPrimType() == Prospero::PrimitiveType::kPatch;
	std::chrono::steady_clock::time_point patch_t0;
	if (is_patch) [[unlikely]] {
		patch_t0 = std::chrono::steady_clock::now();
	}
	const auto patch_elapsed_ns = [&] {
		return static_cast<uint64_t>((std::chrono::steady_clock::now() - patch_t0).count());
	};

	if (!DrawHasValidVertexShader(sh_ctx)) {
		return true;
	}

	if (args.indirect.address != 0 && DrawsNothing(buffer, args.indirect, false)) {
		return true;
	}

	if (graphics_debug_dump_enabled()) {
		LOGF("GraphicsRenderDrawIndexAuto():Shader:\n");
		uc_print("GraphicsRenderDrawIndexAuto():UserConfig:", ucfg);
		hw_print(buffer);

		LOGF("GraphicsRenderDrawIndexAuto():Parameters:\n"
		     "\t vertex_count        = 0x%08" PRIx32 "\n"
		     "\t instance_count      = 0x%08" PRIx32 "\n"
		     "\t first_vertex        = 0x%08" PRIx32 "\n"
		     "\t first_instance      = 0x%08" PRIx32 "\n",
		     args.vertex_count, args.instance_count, args.first_vertex, args.first_instance);
	}

	uc_check(ucfg);

	hw_check(buffer);

	const DrawCallInfo draw {false, args.vertex_count, args.instance_count};

	std::optional<DrawRenderState> own_state;
	auto& state = DrawState(noted, own_state, args.indirect);
	m_draw_kind = DrawKindName(args.indirect.address != 0, noted != nullptr);
	if (!GetDrawTopology(ucfg, state.topology)) {
		ListDraw(buffer, draw, state, {}, state.indirect_draw, "no-topology");
		if (is_patch) [[unlikely]] {
			m_shadow_probes.NoteDroppedPatches(buffer, TessDropReason::Disabled, patch_elapsed_ns());
		}
		ResetBindings();
		return true;
	}
	if (!PrepareDrawRenderState(buffer, draw, state, noted)) {
		ListDraw(buffer, draw, state, m_targets, state.indirect_draw, "dropped");
		if (is_patch) [[unlikely]] {
			m_shadow_probes.NoteDroppedPatches(
			    buffer,
			    state.tess_drop != TessDropReason::None ? state.tess_drop : TessDropReason::Other,
			    patch_elapsed_ns());
		}
		ResetBindings();
		return true;
	}

	const bool rect_list = Prospero::IsRectList(ucfg.GetPrimType());
	if (rect_list && state.vertex_info[0].buffers_num == 0 &&
	    state.vertex_info[0].stage.module->info.param_export_mask == 0 &&
	    state.ps_input_info.input_num != 0) {
		if (graphics_debug_dump_enabled()) {
			LOGF("DrawIndexAuto: skipping rect-list draw with no VS param exports and PS inputs: "
			     "ps_inputs=%u ps=0x%016" PRIx64 " es=0x%016" PRIx64 " gs=0x%016" PRIx64 "\n",
			     state.ps_input_info.input_num, sh_ctx.GetPs().ps_regs.data_addr,
			     sh_ctx.GetVs().es_regs.data_addr, sh_ctx.GetVs().gs_regs.data_addr);
		}
		ResetBindings();
		return true;
	}

	LogDrawStateIfNeeded(buffer, draw, state, m_targets, 0, nullptr);
	auto emit = ResolveDrawEmit(ucfg, state, args.offset_source,
	                            static_cast<int32_t>(args.first_vertex), args.first_instance,
	                            args.indirect);
	if (args.instance_count_address != 0) {
		if (state.vertex_info[0].stage.module->info.stage == ShaderType::Mesh) {
			emit.reset();
		} else {
			emit->instance_count_address = args.instance_count_address;
		}
	}
	ListDraw(buffer, draw, state, m_targets,
	         state.indirect_draw || args.instance_count_address != 0, emit ? "drawn" : "by-cpu");
	if (emit) {
		ExecutePreparedDraw(buffer, draw, state, *emit, {});
		if (is_patch) [[unlikely]] {
			m_shadow_probes.NoteTessDraw(
			    buffer, draw.index_count, draw.instance_count, state, m_targets,
			    emit->indirect.address != 0 || emit->instance_count_address != 0,
			    args.offset_source == DrawOffsetSource::IndirectArgs, patch_elapsed_ns());
		}
	} else if (is_patch) [[unlikely]] {
		m_shadow_probes.NoteTessIndirectAttempt(buffer, patch_elapsed_ns());
	}
	ResetBindings();
	return emit.has_value();
}

bool RenderExecutor::ResolveColorTargets(CommandBuffer& buffer) {
	const auto& hw = buffer.GetRegisters();
	if (hw.GetColorControl().mode != 3) {
		return false;
	}

	const auto& src_rt = hw.GetRenderTarget(0);
	const auto& dst_rt = hw.GetRenderTarget(1);
	if (src_rt.base.addr == 0 || dst_rt.base.addr == 0) {
		return false;
	}

	RenderColorInfo src {};
	RenderColorInfo dst {};
	ResolveRenderColorTarget(buffer, src, 0, true, true);
	ResolveRenderColorTarget(buffer, dst, 1, true, true);
	if (!src.image_id || !dst.image_id) {
		return true; // Outside guest memory.
	}
	if (src.desc.info.data.address == dst.desc.info.data.address &&
	    src.guest_mip_level == dst.guest_mip_level &&
	    src.guest_array_layer == dst.guest_array_layer) {
		return true;
	}

	auto& cache = m_context.GetTextureCache();
	// The resolve can write one level or layer; marking the image written drops what was not loaded.
	cache.UpdateImage(src.image_id);
	cache.UpdateImage(dst.image_id);
	cache.MarkGpuWritten(dst.image_id);
	auto& source      = cache.GetImage(src.image_id);
	auto& destination = cache.GetImage(dst.image_id);
	destination.Resolve(source,
	                    {src.desc.view_info.base_level, 1, src.desc.view_info.base_layer, 1},
	                    {dst.desc.view_info.base_level, 1, dst.desc.view_info.base_layer, 1});
	return true;
}

} // namespace Libs::Graphics
