// Where a draw's buffers lie. The range [base, base + size) is mapped and ends the memory there.
void CheckBufferRanges(const char *name, const GraphicContext &graphics, uint64_t base, uint64_t size) {
  using namespace ShaderRecompiler::IR;
  constexpr u32 all = UINT32_MAX;
  struct Case {
    uint64_t address;
    u32 stride, records;
    bool written;
  };
  // Finite, null, open until the memory ends, and open until a table that the other stage read.
  // Then what a slot the game did not fill may hold: a finite range at an address no guest memory can
  // have, and an open and an oversized one where nothing is mapped. Those bind nothing.
  const std::array<Case, 7> cases{{{base + 0x100, 16, 8, true}, {0, 16, 8, false},
                                   {base + size - 0x1000, 0, all, false}, {base + 0x2000, 0, all, true},
                                   {0x0000012345678900ull, 0, 100, true},
                                   {base + size + 0x1000, 0, all, false},
                                   {base + size + 0x1000, 0x100, 0x800000, false}}};
  ShaderModule module, other;
  ResourceSnapshot resources, other_resources;
  module.info.bindings.descriptor_counts[static_cast<size_t>(DescriptorBindingKind::Buffers)] = cases.size();
  for (u32 i = 0; i < cases.size(); ++i) {
    const auto &value = cases[i];
    BufferResource resource;
    resource.descriptor_index = static_cast<u32>(cases.size()) - 1u - i;
    resource.written = value.written;
    module.info.info.buffers.push_back(resource);
    resources.buffers.push_back({.dwords = {static_cast<u32>(value.address),
                                            static_cast<u32>(value.address >> 32u) | value.stride << 16u,
                                            value.records, 0},
                                 .dword_count = 4});
  }
  other_resources.specialization_reads = {{base + 0x3000, 16}, {base + 0x1000, 16}};
  const ShaderStageRuntime stage{.module = &module, .resources = &resources};
  const ShaderStageRuntime reader{.module = &other, .resources = &other_resources};
  const std::array<const ShaderStageRuntime *, 2> stages{&stage, &reader};
  std::vector<ShaderBufferRange> ranges{{1, 1}};
  DescribeBuffers(graphics, stages, stage, ranges);
  Require(name, "buffer ranges",
          ranges == std::vector<ShaderBufferRange>{{}, {}, {}, {base + 0x2000, 0x1000},
                                                   {base + size - 0x1000, 0x1000}, {}, {base + 0x100, 0x80}},
          "a buffer range is wrong");
  // Vertices of 52 bytes whose attribute of 8 bytes begins at byte 44: the array of the attribute ends 44
  // bytes past them, but the shader reaches only to their end.
  {
    constexpr uint64_t appends = 0xd930a34f06ae16cfull;
    const ShaderBufferResource vertices{{static_cast<u32>(base) + 44u, 52u << 16u, 100u,
                                         static_cast<u32>(Prospero::BufferFormat::k16_16_16_16Float) << 12u}};
    BufferResource attribute;
    attribute.written = attribute.formatted = true;
    attribute.max_byte_extent = 16;
    auto position = attribute;
    position.formatted = false;
    position.max_byte_extent = 12;
    auto counter = attribute;
    counter.atomic = true;
    Require(name, "stored end",
            StoredEnd(appends, attribute, vertices, 5200) == 5156u && StoredEnd(appends, position, vertices, 5200) == 5160u &&
                StoredEnd(appends, counter, vertices, 5200) == 0u && StoredEnd(appends, attribute, vertices, 5148) == 0u &&
                StoredEnd(appends + 1u, attribute, vertices, 5200) == 0u &&
                StoredEnd(0x8b91c681006e0586ull, attribute, vertices, 5200) == 5156u,
            "the bytes a shader leaves alone at the end of a buffer are wrong");
  }
  DescribeBuffers(graphics, stages, reader, ranges);
  Require(name, "no buffers", ranges.empty(), "a stage without buffers got ranges");

  // Out of order, two that touch, one without records and one past the end of the memory.
  ShaderVertexInputInfo input;
  const std::array<Case, 4> buffers{{{base + size - 0x100, 16, 0x100, false}, {base + 0x1100, 4, 0x40, false},
                                     {base, 16, 0, false}, {base + 0x1000, 16, 0x10, false}}};
  input.buffers_num = static_cast<int>(buffers.size());
  for (size_t i = 0; i < buffers.size(); ++i) {
    input.buffers[i].addr = buffers[i].address;
    input.buffers[i].stride = buffers[i].stride;
    input.buffers[i].num_records = buffers[i].records;
  }
  VertexRanges vertices;
  DescribeVertexBuffers(input, vertices);
  Require(name, "vertex ranges",
          vertices.count == 2 && vertices.ranges[0].begin == base + 0x1000 &&
              vertices.ranges[0].end == base + 0x1200 && vertices.ranges[1].begin == base + size - 0x100 &&
              vertices.ranges[1].end == base + size && vertices.sizes[0] == 0x1000 &&
              vertices.sizes[1] == 0x100 && vertices.sizes[2] == 0 && vertices.sizes[3] == 0x100,
          "a vertex buffer range is wrong");
}

} // namespace

struct DrawRunsTestAccess {
  static void Close(DrawRuns &runs, uint64_t window) { runs.CloseForReaders(window); }
  // Only while the runs are empty.
  static void PlantDifference(DrawRuns &runs, bool plant) { runs.m_plants_difference = plant; }
  // Whether the last draw was in the run of the one before it, without a context register between them.
  static bool LastContinued(const DrawRuns &runs) {
    return runs.At(runs.m_added - 1u).draw.context_number == runs.At(runs.m_added - 2u).draw.context_number;
  }
};

namespace {

// The draw threads' lookups of a whole test, of which the GPU thread must have used some.
void StartLookedAhead() {
  auto &stats = PerfDiag::GetStats();
  stats.ahead_images = stats.ahead_images_checked = stats.ahead_buffers = stats.ahead_buffers_checked = 0;
}
void CheckLookedAhead(const char *name, bool prepared) {
  auto &stats = PerfDiag::GetStats();
  const auto images = stats.ahead_images.exchange(0), images_checked = stats.ahead_images_checked.exchange(0);
  const auto buffers = stats.ahead_buffers.exchange(0), buffers_checked = stats.ahead_buffers_checked.exchange(0);
  std::printf("%s: stages looked up ahead: images used %llu, not %llu | buffers used %llu, not %llu\n", name,
              static_cast<unsigned long long>(images), static_cast<unsigned long long>(images_checked),
              static_cast<unsigned long long>(buffers), static_cast<unsigned long long>(buffers_checked));
  const char *ranges = std::getenv("KYTY_DRAW_RANGES");
  const bool looks = g_look_ahead != 0 && prepared, describes = ranges == nullptr || std::strcmp(ranges, "0") != 0;
  Require(name, "look ahead", (!prepared && g_look_ahead != 0) ||
                                  ((images != 0) == looks && (buffers != 0) == (looks && describes)),
          "no lookup of a draw thread was used, or one was with it off");
  Require(name, "look ahead check", stats.ahead_wrong == 0, "a lookup of a draw thread was wrong");
}

// Draws that other threads prepare. The packets change the scissor of some draws and the color
// table of all, a write in the middle changes tables that draws on both sides of it use, and there
// are more draws than one run holds. Some take their arguments from memory: most are noted like the others,
// some have to be drawn at once, behind those noted before. Every pixel must show the last draw over it.
// Pairs of dispatches lie between some draws, half of them behind the scissor of the draw that follows:
// a run of them must not take the changed context from that draw, and has its own user registers.
void CheckDrawRuns(VulkanHarness &vulkan) {
  constexpr const char *name = "DrawRuns";
  constexpr uint64_t base = 0x0000000207b00000ull, size = 0x200000, step = 0x40;
  constexpr uint64_t lists = base + 0x10000, tables = base + 0x80000, target = base + 0x100000;
  constexpr u32 side = 16, count = 300, colors = 170, write_at = 160, rewritten = 40;
  constexpr uint64_t outputs = base + 0x180000;
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "1");
#else
  setenv("KYTY_READ_AHEAD", "1", 1);
#endif
  RenderContext context(vulkan.RuntimeContext());
  context.InitializeGpu(nullptr);
  void *mapped = reinterpret_cast<void *>(base);
  int64_t direct = -1;
  Require(name, "allocation",
          LibKernel::Memory::KernelAllocateDirectMemory(
              0, LibKernel::Memory::KernelGetDirectMemorySize(), size, 0x10000, 0, &direct) == 0 &&
              LibKernel::Memory::KernelMapDirectMemory(&mapped, size, 0x33, 0x10, direct, 0x10000) == 0,
          "guest allocation failed");
  std::memset(mapped, 0, size);
  LibKernel::Memory::InstallGpuResources(&context);
  CheckBufferRanges(name, context.GetGraphics(), base, size);

  // A triangle over the whole target.
  static const auto vertex = [] {
    std::vector<u32> code;
    AppendVMovLiteral(&code, 1, 0xbf800000u);
    AppendVMovLiteral(&code, 2, 0x40400000u);
    code.push_back(EncodeVopc(0xc2, InlineU32(1), 5));
    code.push_back(EncodeVop2(0x01, 3, Vgpr(1), 2));
    code.push_back(EncodeVopc(0xc2, InlineU32(2), 5));
    code.push_back(EncodeVop2(0x01, 4, Vgpr(1), 2));
    AppendVMovU32(&code, 0, 0);
    AppendVMovLiteral(&code, 6, 0x3f800000u);
    code.push_back(EncodeExp0(0x0c, 0xf));
    code.push_back(EncodeExp1(3, 4, 0, 6));
    AppendEnd(&code);
    return code;
  }();
  // s_load_dwordx4 s[4:7], s[0:1]; exports the four words.
  static const std::vector<u32> pixel{
      EncodeSmem0(0x02, 4, 0),  EncodeSmem1(0, 125),      EncodeVop1(0x01, 0, 4),
      EncodeVop1(0x01, 1, 5),   EncodeVop1(0x01, 2, 6),   EncodeVop1(0x01, 3, 7),
      EncodeExp0(0x00, 0xf),    EncodeExp1(0, 1, 2, 3),   EncodeSopp(0x01)};
  static ShaderUserData vertex_user_data{};
  // Stores s2 through s[4:7].
  static const auto compute = [] {
    std::vector<u32> code{EncodeVop1(0x01, 0, InlineU32(0)), EncodeVop1(0x01, 1, 2),
                          EncodeMubuf0(0x1cu, 0, false, false), EncodeMubuf1(1, 1, 0)};
    AppendEnd(&code);
    return code;
  }();
  // The packets hold bits 8 and up of an address.
  const auto store = [&](const std::vector<u32> &code, uint64_t offset) {
    std::memcpy(reinterpret_cast<void *>(base + offset), code.data(), code.size() * sizeof(u32));
    return base + offset;
  };
  const auto vertex_address = store(vertex, 0), pixel_address = store(pixel, 0x1000);
  const auto compute_address = store(compute, 0x3000);
  ShaderMapUserData(compute_address, {.type = Prospero::ShaderBinaryType::kCs,
                                      .code_size_bytes = static_cast<u32>(compute.size() * sizeof(u32))});
  ShaderMapUserData(vertex_address, {.type = Prospero::ShaderBinaryType::kGs,
                                     .user_data = &vertex_user_data,
                                     .code_size_bytes = static_cast<u32>(vertex.size() * sizeof(u32))});
  ShaderMapUserData(pixel_address, {.type = Prospero::ShaderBinaryType::kPs,
                                    .code_size_bytes = static_cast<u32>(pixel.size() * sizeof(u32))});

  const auto color = [](u32 table, bool after) {
    std::array<u32, 4> words{};
    for (u32 i = 0; i < 4; ++i) words[i] = std::bit_cast<u32>(static_cast<float>(table * 8 + i + (after ? 5000 : 1)));
    return words;
  };
  const auto table_of = [](u32 draw) { return draw % colors; };
  static_assert(rewritten < write_at && rewritten + colors < count);
  constexpr uint64_t records = base + 0x70000;
  *reinterpret_cast<vk::DrawIndirectCommand *>(records) = vk::DrawIndirectCommand{3, 1, 0, 0};
  u32 indirect = 0, at_once = 0, dispatched = 0;
  std::vector<u32> list;
  std::vector<size_t> draw_at;
  const auto shader = [&](u32 lo, u32 rsrc2, uint64_t address, u32 user_sgprs) {
    list.insert(list.end(), {KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), lo, static_cast<u32>(address >> 8u),
                             static_cast<u32>(address >> 40u),
                             KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), rsrc2, user_sgprs << 1u});
  };
  shader(Pm4::SPI_SHADER_PGM_LO_ES, Pm4::SPI_SHADER_PGM_RSRC2_GS, vertex_address, 0);
  shader(Pm4::SPI_SHADER_PGM_LO_PS, Pm4::SPI_SHADER_PGM_RSRC2_PS, pixel_address, 2);
  shader(Pm4::COMPUTE_PGM_LO, Pm4::COMPUTE_PGM_RSRC2, compute_address, 8);
  const auto stored_word = [](u32 dispatch) { return 7000u + dispatch; };
  std::array<std::array<u32, 4>, side * side> expected{};
  u32 left = 0, top = 0;
  for (u32 i = 0; i < count; ++i) {
    if (i == write_at) {
      const auto address = tables + rewritten * step;
      list.insert(list.end(), {KYTY_PM4(8, Pm4::IT_WRITE_DATA, 0), 0, static_cast<u32>(address),
                               static_cast<u32>(address >> 32u)});
      const auto words = color(rewritten, true);
      list.insert(list.end(), words.begin(), words.end());
    }
    if (i % 4 == 0) {
      left = i % side, top = i / side % side;
      list.insert(list.end(), {KYTY_PM4(4, Pm4::IT_SET_CONTEXT_REG, 0), Pm4::PA_SC_GENERIC_SCISSOR_TL,
                               left | top << 16u | 0x80000000u, side | side << 16u});
    }
    for (u32 pair = 0; pair < (i >= 32 && (i % 32 == 8 || i % 32 == 10) ? 2u : 0u); ++pair, ++dispatched) {
      const auto address = outputs + dispatched * step;
      list.insert(list.end(), {KYTY_PM4(10, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_USER_DATA_0, 0, 0,
                               stored_word(dispatched), 0, static_cast<u32>(address),
                               static_cast<u32>(address >> 32u), 4,
                               DstSel(4, 5, 6, 7) | (static_cast<u32>(Prospero::BufferFormat::k32UInt) << 12u),
                               KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0), 1, 1, 1, 0x41u});
    }
    const auto table = tables + table_of(i) * step;
    list.insert(list.end(), {KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), Pm4::SPI_SHADER_USER_DATA_PS_0,
                             static_cast<u32>(table), static_cast<u32>(table >> 32u)});
    draw_at.push_back(list.size());
    if (i >= 16 && i % 4 == 1) {
      // Offsets for registers of another stage than the vertex shader's are for the CPU to write.
      const bool cpu = i % 32 == 17;
      list.insert(list.end(), {KYTY_PM4(4, Pm4::IT_SET_BASE, 0), 1, static_cast<u32>(records),
                               static_cast<u32>(records >> 32u), KYTY_PM4(5, Pm4::IT_DRAW_INDIRECT, 0), 0,
                               cpu ? Pm4::SPI_SHADER_USER_DATA_HS_0 + 9 : Pm4::SH_NOP, Pm4::SH_NOP, 2,
                               KYTY_PM4(2, Pm4::IT_NUM_INSTANCES, 0), 1});
      ++(cpu ? at_once : indirect);
    } else {
      list.insert(list.end(), {KYTY_PM4(3, Pm4::IT_DRAW_INDEX_AUTO, 0), 3, 2});
    }
    if (i % 4 == 2) {
      list.insert(list.end(), {KYTY_PM4(2, Pm4::IT_NOP, Pm4::R_PUSH_MARKER), 'M',
                               KYTY_PM4(2, Pm4::IT_NOP, Pm4::R_POP_MARKER), 0});
    }
    // Draws up to the write use the old words of the table, draws behind it the new ones.
    const auto drawn = color(table_of(i), table_of(i) == rewritten && i >= write_at);
    for (u32 y = top; y < side; ++y) {
      for (u32 x = left; x < side; ++x) expected[y * side + x] = drawn;
    }
  }
  std::memcpy(reinterpret_cast<void *>(lists), list.data(), list.size() * sizeof(u32));

  auto *ahead = context.GetPipelineCache().GetReadAhead();
  auto *runs = context.GetDrawRuns();
  Require(name, "threads", ahead != nullptr && runs != nullptr, "nothing prepares draws");
  uint64_t by_threads = 0;
  StartLookedAhead();
  PerfDiag::GetStats().indirect_noted = PerfDiag::GetStats().indirect_at_once = 0;
  PerfDiag::GetStats().dispatches_noted = 0;
  const bool counted = std::exchange(DispatchRepeats::g_enabled, true);
  DispatchRepeats::EndFrame();
  (void)DispatchRepeats::Take();
  constexpr u32 rounds = 40;
  for (u32 round = 0; round < rounds; ++round) {
    for (u32 table = 0; table < colors; ++table) {
      const auto words = color(table, false);
      context.GetGpu().SendCommandSync([&] {
        std::memcpy(reinterpret_cast<void *>(tables + table * step), words.data(), sizeof(words));
      });
    }
    context.GetGpu().SendCommandSync([&] {
      CommandProcessor processor(context, 0);
      processor.BufferInit();
      if (round == 0) context.MapMemory(base, size);
      DispatchRepeats::EndFrame();
      context.GetBufferCache().FillBuffer(outputs, dispatched * step, 0, false);
      processor.GetShCtx().SetCsShader({.data_addr = compute_address, .num_thread_x = 1, .num_thread_y = 1,
                                        .num_thread_z = 1, .wave_size = 64, .user_sgpr = 8});
      auto &registers = processor.GetCtx();
      registers.SetViewportTransformControl(0x300);
      registers.SetViewportScaleOffset(0, side / 2, side / 2, side / 2, side / 2, 1, 0);
      registers.SetViewportZMax(0, 1);
      registers.SetScreenScissor(0, 0, side, side);
      registers.SetWindowScissor(0, 0, side, side, false);
      registers.SetGenericScissor(0, 0, side, side, false);
      registers.SetRenderTargetMask(0xf);
      registers.SetShaderMask(0xf);
      registers.SetTargetOutputMode(0, 4);
      registers.SetPsInputEna(2);
      registers.SetPsInputAddr(2);
      registers.SetPsInControl(1);
      registers.SetColorBase(0, {.addr = target});
      registers.SetColorInfo(0, {.format = Prospero::ChannelLayout::k32_32_32_32,
                                 .channel_type = Prospero::ChannelType::kFloat,
                                 .channel_order = Prospero::ChannelOrder::kStandard});
      registers.SetColorAttrib2(0, {.height = side - 1, .width = side - 1});
      registers.SetColorAttrib3(0, {.tile_mode = Prospero::TileMode::kLinear, .dimension = 1});
      processor.GetUcfg().SetPrimitiveType(Prospero::PrimitiveType::kTriList);

      const std::span commands{reinterpret_cast<const u32 *>(lists), list.size()};
      const auto submitted = ahead->Submit(0, commands);
      // Every other round the helper may still be reading.
      const auto start = std::chrono::steady_clock::now();
      while (round % 2 == 0 && ahead->TakeCounts().lists == 0 &&
             std::chrono::steady_clock::now() - start < std::chrono::seconds(5)) {
        std::this_thread::yield();
      }
      ahead->Begin(submitted.get());
      Pm4Execution execution;
      Require(name, "packets", processor.Process(execution, commands) == Pm4ProcessResult::Complete,
              "the command processor did not finish the packets");
      ahead->End(true);
      Require(name, "run end", runs->Empty(), "a list ended with draws that were not recorded");
      static_assert(count % 4 == 0); // A marker lies before the last draw.
      Require(name, "marker", DrawRunsTestAccess::LastContinued(*runs) != g_guest_markers,
              "a marker that nobody follows ended a run, or one that is followed did not");
      Require(name, "indirect draws",
              PerfDiag::GetStats().indirect_noted.exchange(0) == indirect &&
                  PerfDiag::GetStats().indirect_at_once.exchange(0) == at_once,
              "draws with arguments in memory were noted that must not be, or the other way round");
      (void)ahead->TakeCounts();
      runs->CollectCounts();
      const auto taken = ahead->TakeCounts();
      by_threads += taken.used + taken.read_here;

      RenderColorInfo resolved{};
      RenderExecutorTestAccess::ResolveRenderColorTarget(
          context.GetRenderExecutor(), context.GetCommandScheduler().Current(), resolved, 0);
      const auto pixels = vulkan.ReadCachedTexel(name, context, resolved.image_id, {}, {side, side, 1});
      Require(name, "pixels", std::memcmp(pixels.data(), expected.data(), sizeof(expected)) == 0,
              "a draw was lost, out of order, or used other registers or tables than its own");
      std::vector<u32> words(dispatched * step / sizeof(u32));
      context.GetBufferCache().ReadMemory(outputs, words.size() * sizeof(u32));
      Require(name, "readback", LibKernel::Memory::TryReadBacking(outputs, words.data(), words.size() * sizeof(u32)),
              "what the dispatches stored could not be read back");
      for (u32 i = 0; i < dispatched; ++i) {
        const auto got = words[i * step / sizeof(u32)];
        Require(name, "dispatches between draws", got == stored_word(i),
                "round " + std::to_string(round) + " dispatch " + std::to_string(i) + " stored " + Hex(got));
      }
      if (round + 1 != rounds) return;

      // A page the guest writes after a draw was prepared from it outdates the draw. Stores to it
      // are only seen while a buffer holds it, which a small range does not get.
      (void)context.GetBufferCache().ObtainBuffer(tables, 0x10000, false);
      const auto again = ahead->Submit(0, commands);
      while (ahead->TakeCounts().lists == 0) std::this_thread::yield();
      ahead->Begin(again.get());
      processor.GetShCtx().SetPsUserSgpr(0, static_cast<u32>(tables));
      processor.GetShCtx().SetPsUserSgpr(1, static_cast<u32>(tables >> 32u));
      constexpr u32 noted = 16; // Enough to wake a thread. Only the first is at its place.
      for (u32 i = 0; i < noted; ++i) {
        runs->Add(DrawAutoArgs{.vertex_count = 3, .instance_count = 1},
                  {again.get(), commands.data() + draw_at[i]}, Pm4::IT_DRAW_INDEX_AUTO,
                  {processor.GetCtx(), processor.GetUcfg(), processor.GetShCtx()}, i == 0);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      auto &pipelines = context.GetPipelineCache();
      const auto &buffer = context.GetCommandScheduler().Current();
      for (u32 i = 0; i < noted; ++i) {
        auto &draw = runs->Next();
        // The others find nothing of theirs at their place, so the thread reads their table itself.
        const auto &user_data = draw.tables.pixel.resources.user_data;
        Require(name, "own place",
                draw.ready == (i == 0 || g_worker_reads != 0) &&
                    (!draw.ready || (user_data.size() == 2 && user_data[0] == static_cast<u32>(tables))),
                "a draw took the tables of another one");
        if (i == 0 && g_worker_reads == 2) {
          // The check notices a wrong register, attribute or word.
          auto &wrong = PerfDiag::GetStats().draws_wrong;
          const auto noticed = [&](auto &value) {
            const auto right = std::exchange(value, value ^ 1u);
            const auto earlier = wrong.load();
            (void)pipelines.FinishGraphicsPrograms(buffer, draw.tables, draw.state);
            value = right;
            return wrong.exchange(earlier) == earlier + 1;
          };
          Require(name, "check of the check",
                  noticed(draw.state.mrt_mask) && noticed(draw.state.vertex_info[0].buffers[0].stride) &&
                      noticed(draw.state.ps_input_info.input_num) &&
                      noticed(draw.tables.pixel.resources.flattened_srt.at(0)),
                  "a wrong result went unnoticed");
        }
        if (i == 0) {
          const bool before = pipelines.FinishGraphicsPrograms(buffer, draw.tables, draw.state);
          *reinterpret_cast<u32 *>(tables + 0x3000) = 1; // Beside what the draw read.
          const bool beside = pipelines.FinishGraphicsPrograms(buffer, draw.tables, draw.state);
          *reinterpret_cast<u32 *>(tables + 4) = 1;
          const bool after = pipelines.FinishGraphicsPrograms(buffer, draw.tables, draw.state);
          Require(name, "current", before && beside, "a draw was outdated though nothing it read changed");
          Require(name, "outdated", !after,
                  "a table written after a draw was prepared from it was not noticed");
          Require(name, "ranges",
                  draw.state.vertex_ranges == &draw.vertex_buffers &&
                      draw.state.vertex_info[0].stage.buffer_ranges == &draw.vertex_stage_buffers &&
                      draw.state.ps_input_info.stage.buffer_ranges == &draw.pixel_stage_buffers,
                  "a draw was prepared without the ranges of its buffers");
        }
        runs->Done();
      }
      // While a run goes on, a new context must not take the place of one that a waiting draw still has.
      const auto add = [&](u32 mark, bool changed) {
        registers.SetViewportZMax(0, static_cast<float>(mark));
        runs->Add(DrawAutoArgs{.vertex_count = 3, .instance_count = 1},
                  {again.get(), commands.data() + draw_at[0]}, Pm4::IT_DRAW_INDEX_AUTO,
                  {registers, processor.GetUcfg(), processor.GetShCtx()}, changed);
      };
      std::deque<u32> marks;
      const auto take = [&] {
        Require(name, "own context",
                runs->Next().context->GetScreenViewport().viewports[0].zmax == static_cast<float>(marks.front()),
                "a waiting draw lost its context");
        runs->Done();
        marks.pop_front();
      };
      for (u32 i = 0; i < 1000; ++i) {
        // Runs of one context and of one for each draw, in turn.
        const bool changed = i == 0 || i % 300 >= 150;
        marks.push_back(changed ? i : marks.back());
        add(marks.back(), changed);
        if (!runs->Full()) continue;
        while (runs->Pending() > DrawRuns::MaxDraws - DrawRuns::DrawsPerPart) take();
      }
      while (!runs->Empty()) take();
      registers.SetViewportZMax(0, 1);
      ahead->End(true);

      // The first reader by address of a draw window closes the pages the guest wrote, once.
      if (g_close_for_readers) {
        const bool closes = std::exchange(context.closes_pages_ahead, true);
        const auto open_after = [&](uint64_t window) {
          (void)context.HandleFault(PageFaultAccess::Write, tables + 0x3000);
          DrawRunsTestAccess::Close(*runs, window);
          return (context.GetPageManager().Stamp(tables + 0x3000) & 1u) == 0;
        };
        constexpr uint64_t window = uint64_t{1} << 40u;
        Require(name, "closed for a reader",
                !open_after(window) && open_after(window) && !open_after(window + 1) &&
                    open_after(window),
                "the pages were not closed exactly once per draw window");
        context.closes_pages_ahead = closes;
      }

      // Indices that the GPU wrote right before the draw, on a page whose close still waits, and that
      // the GPU thread reads itself: 8-bit ones, and those it searches for an unusual restart index.
      // Guest memory holds indices that draw nothing, and the restart index.
      auto &pages = context.GetPageManager();
      auto &cache = context.GetBufferCache();
      pages.HoldLateCloses(true);
      const auto draw_indices = [&](uint64_t offset, std::array<u32, 2> stale, std::array<u32, 2> written,
                                    Prospero::IndexType type, u32 table) {
        const auto address = base + offset;
        std::memcpy(reinterpret_cast<void *>(address), stale.data(), sizeof(stale));
        const auto words = color(table, true);
        std::memcpy(reinterpret_cast<void *>(tables + table * step), words.data(), sizeof(words));
        processor.GetShCtx().SetPsUserSgpr(0, static_cast<u32>(tables + table * step));
        processor.GetShCtx().SetPsUserSgpr(1, static_cast<u32>((tables + table * step) >> 32u));
        (void)cache.ObtainBuffer(address, sizeof(written), true);
        for (u32 i = 0; i < written.size(); ++i) cache.FillBuffer(address + i * 4u, 4, written[i], false);
        const bool late = pages.AwaitsClose(address, sizeof(written));
        (void)RenderExecutorTestAccess::DrawIndex(
            context.GetRenderExecutor(), context.GetCommandScheduler().Current(),
            {.index_count = 3, .index_addr = reinterpret_cast<const void *>(address), .instance_count = 1,
             .index_type_and_size = static_cast<u32>(type)});
        const auto shown = vulkan.ReadCachedTexel(name, context, resolved.image_id, {}, {side, side, 1});
        std::array<std::array<u32, 4>, side * side> wanted;
        wanted.fill(words);
        Require(name, "indices written by the GPU",
                std::memcmp(shown.data(), wanted.data(), sizeof(wanted)) == 0,
                "a draw took the indices from before a GPU write");
        return late;
      };
      registers.SetGenericScissor(0, 0, side, side, false);
      const bool bytes = draw_indices(0x40000, {0, 0}, {0x00020100, 0}, Prospero::IndexType::kIndex8, 20);
      registers.SetPrimitiveResetIndex(7);
      processor.GetUcfg().SetPrimitiveResetControl(1);
      processor.GetUcfg().SetPrimitiveType(Prospero::PrimitiveType::kTriStrip);
      const bool strip = draw_indices(0x42000, {0x00070007, 0x00070007}, {0x00010000, 0x00020002},
                                      Prospero::IndexType::kIndex16, 21);
      pages.HoldLateCloses(false);

      // A draw whose pixels store a word to the page on which its indices end. The buffer around both takes
      // the place of the one bound for the store, which must not go to the old one.
      {
        // s_load_dwordx4 s[4:7], s[0:1]; stores the literal through them and exports it.
        static const auto storing = [] {
          std::vector<u32> code{EncodeSmem0(0x02, 4, 0), EncodeSmem1(0, 125), EncodeVop1(0x01, 0, InlineU32(0))};
          AppendVMovLiteral(&code, 1, 0x3f800000u);
          code.insert(code.end(), {EncodeMubuf0(0x1cu, 0, false, false), EncodeMubuf1(1, 1, 0),
                                   EncodeExp0(0x00, 0xf), EncodeExp1(1, 1, 1, 1), EncodeSopp(0x01)});
          return code;
        }();
        constexpr uint64_t page = base + 0x64000, word = page + 0x800, indices = page - 2, table = tables + 0x8000;
        const auto address = store(storing, 0x2000);
        ShaderMapUserData(address, {.type = Prospero::ShaderBinaryType::kPs,
                                    .code_size_bytes = static_cast<u32>(storing.size() * sizeof(u32))});
        const std::array<uint16_t, 3> triangle{0, 1, 2};
        std::memcpy(reinterpret_cast<void *>(indices), triangle.data(), sizeof(triangle));
        const std::array<u32, 4> descriptor{
            static_cast<u32>(word), static_cast<u32>(word >> 32u), 4,
            DstSel(4, 5, 6, 7) | (static_cast<u32>(Prospero::BufferFormat::k32UInt) << 12u)};
        std::memcpy(reinterpret_cast<void *>(table), descriptor.data(), sizeof(descriptor));
        processor.GetShCtx().SetPsShaderBase(address);
        processor.GetShCtx().SetPsUserSgpr(0, static_cast<u32>(table));
        processor.GetShCtx().SetPsUserSgpr(1, static_cast<u32>(table >> 32u));
        processor.GetUcfg().SetPrimitiveResetControl(0);
        processor.GetUcfg().SetPrimitiveType(Prospero::PrimitiveType::kTriList);
        const auto tables_before = cache.PageTableChanges();
        (void)RenderExecutorTestAccess::DrawIndex(
            context.GetRenderExecutor(), context.GetCommandScheduler().Current(),
            {.index_count = 3, .index_addr = reinterpret_cast<const void *>(indices), .instance_count = 1,
             .index_type_and_size = static_cast<u32>(Prospero::IndexType::kIndex16)});
        // One buffer made for the store, which goes away for another one.
        Require(name, "replaced buffer", cache.PageTableChanges() >= tables_before + 6u,
                "the indices did not replace the buffer of the store, so nothing was tested");
        u32 stored = 0;
        cache.ReadMemory(word, sizeof(stored));
        Require(name, "store to a replaced buffer",
                LibKernel::Memory::TryReadBacking(word, &stored, sizeof(stored)) && stored == 0x3f800000u,
                "a store went to a buffer that the indices of the same draw had replaced, got " + Hex(stored));
      }

      // The check of buffers that a shader writes in part: a download finds bytes that changed though they
      // should not have.
      {
        const auto address = base + 0x44000;
        const auto wrong = cache.WrongParts();
        (void)cache.ObtainBuffer(address, 0x100, true);
        cache.ExpectUnwritten(address + 0x80, 0x80);
        cache.ReadMemory(address, 0x100);
        const auto unchanged = cache.WrongParts() - wrong;
        (void)cache.ObtainBuffer(address, 0x100, true); // So that the GPU makes the fills.
        for (u32 i = 0; i < 2; ++i) cache.FillBuffer(address + 0x80 * i, 4, 5, false);
        cache.ExpectUnwritten(address + 0x80, 0x80);
        cache.ReadMemory(address, 0x100);
        Require(name, "written parts check", unchanged == 0 && cache.WrongParts() - wrong == 1,
                "a write where none was expected went unnoticed, or bytes that kept their value did not");
      }
      const char *setting = std::getenv("KYTY_LATE_CLOSES");
      Require(name, "late index pages", (bytes && strip) || (setting != nullptr && setting[0] == '0'),
              "the pages of the indices did not wait, so nothing was tested");
    });
  }
  const auto repeats = DispatchRepeats::Take();
  DispatchRepeats::g_enabled = counted;
  const auto &before = repeats.repeats[1];
  Require(name, "repeated dispatches",
          repeats.dispatches == rounds * dispatched && repeats.repeats[0].same == 0 &&
              before.same == (rounds - 1) * dispatched && before.unchanged == before.same && before.wrong == 0,
          "dispatches that repeat those of the frame before were not counted as such");
  Require(name, "noted dispatches", (PerfDiag::GetStats().dispatches_noted != 0) == (g_dispatch_runs != 0),
          "no dispatch between draws was noted, or one was with the runs off");
  std::printf("%s: other threads prepared %llu of %u stages\n", name,
              static_cast<unsigned long long>(by_threads), rounds * count * 2);
  Require(name, "use", by_threads > rounds * count / 2, "other threads prepared hardly any draw");
  Require(name, "check mode", PerfDiag::GetStats().draws_wrong == 0,
          "other threads found something else than the GPU thread");
  CheckLookedAhead(name, true);

  context.GetGpu().SendCommandSync([&] {
    CommandProcessor processor(context, 0);
    processor.BufferInit();
    context.UnmapMemory(base, size);
    context.GetCommandScheduler().Finish();
  });
  LibKernel::Memory::InstallGpuResources(nullptr);
  context.ShutdownGpu();
  Require(name, "release",
          LibKernel::Memory::KernelMunmap(base, size) == 0 &&
              LibKernel::Memory::KernelReleaseDirectMemory(direct, size) == 0,
          "guest allocation release failed");
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "");
#else
  unsetenv("KYTY_READ_AHEAD");
#endif
  std::printf("[gpu]     %-32s ok\n", name);
}

// Dispatches that other threads prepare, more than one run holds. Each stores its own word through a
// descriptor of its own. In the last round one dispatch stores to the descriptor of a later one of the
// same run, which was prepared before that store was recorded and has to follow the new address.
// Each also adds a texel. Every fourth names a tile mode that does not exist and gets zero for it, no
// matter which thread read its descriptor.
// gpu_words: each adds a word of its table too that the GPU wrote just before the run, but for one
// dispatch, which finds the CPU's. The threads have to leave out the word of all but that one.
void CheckDispatchRuns(VulkanHarness &vulkan, bool gpu_words = false) {
  const char *const name = gpu_words ? "DispatchRunsGpuWords" : "DispatchRuns";
  constexpr u32 by_cpu = 7;
  constexpr uint64_t base = 0x0000000207b00000ull, size = 0x200000, step = 0x40;
  constexpr uint64_t lists = base + 0x10000, tables = base + 0x80000, output = base + 0x100000;
  constexpr uint64_t texture = base + 0x180000;
  constexpr u32 count = 150, rounds = 12, writer = 20, redirected = 100, spare = count, texel = 0x10000;
  const auto describes_nothing = [](u32 i) { return i % 4 == 0; };
  static_assert(writer % 4 == 0 && redirected % 4 == 0);
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "1");
#else
  setenv("KYTY_READ_AHEAD", "1", 1);
#endif
  RenderContext context(vulkan.RuntimeContext());
  context.InitializeGpu(nullptr);
  void *mapped = reinterpret_cast<void *>(base);
  int64_t direct = -1;
  Require(name, "allocation",
          LibKernel::Memory::KernelAllocateDirectMemory(
              0, LibKernel::Memory::KernelGetDirectMemorySize(), size, 0x10000, 0, &direct) == 0 &&
              LibKernel::Memory::KernelMapDirectMemory(&mapped, size, 0x33, 0x10, direct, 0x10000) == 0,
          "guest allocation failed");
  std::memset(mapped, 0, size);
  LibKernel::Memory::InstallGpuResources(&context);

  // s_load_dwordx4 s[4:7], s[0:1]; s_load_dwordx8 s[8:15], s[0:1], 0x20; s_load_dword s3, s[0:1], 0x10;
  // stores s2 plus s3 plus a texel.
  static const auto code = [] {
    std::vector<u32> words{EncodeSmem0(0x02, 4, 0), EncodeSmem1(0, 125), EncodeSmem0(0x03, 8, 0),
                           EncodeSmem1(0x20, 125), EncodeSmem0(0x00, 3, 0), EncodeSmem1(0x10, 125),
                           EncodeVop1(0x01, 0, InlineU32(0)),
                           EncodeVop1(0x01, 1, InlineU32(0)), EncodeMimg0(0x00, 1), EncodeMimg1(2, 0, 2),
                           EncodeVop2(0x25, 1, 2, 2), EncodeVop2(0x25, 1, 3, 1),
                           EncodeMubuf0(0x1cu, 0, false, false),
                           EncodeMubuf1(1, 1, 0)};
    AppendEnd(&words);
    return words;
  }();
  std::memcpy(reinterpret_cast<void *>(base), code.data(), code.size() * sizeof(u32));
  ShaderMapUserData(base, {.type = Prospero::ShaderBinaryType::kCs,
                           .code_size_bytes = static_cast<u32>(code.size() * sizeof(u32))});

  auto *ahead = context.GetPipelineCache().GetReadAhead();
  auto *runs = context.GetDrawRuns();
  Require(name, "threads", ahead != nullptr && runs != nullptr, "nothing prepares dispatches");
  const auto target = [](u32 i) { return output + i * step; };
  std::fill_n(reinterpret_cast<u32 *>(texture), 0x400, texel);
  auto &prepared = PerfDiag::GetStats().dispatches_prepared;
  auto &refused = PerfDiag::GetStats().textures_refused;
  auto &waits = PerfDiag::GetStats().run_wait_ns;
  prepared = refused = 0;
  auto &noted = PerfDiag::GetStats().dispatches_noted;
  auto &misses = PerfDiag::GetStats().run_misses[1];
  noted = 0;
  for (auto &miss : misses) miss = 0;
  StartLookedAhead();
  std::chrono::nanoseconds recording{}; // Reading the packets and recording the dispatches.
  for (u32 round = 0; round < rounds; ++round) {
    const bool last = round + 1 == rounds;
    const auto value = [&](u32 i) {
      return last && i == writer ? static_cast<u32>(target(spare)) : round * 1000u + i + 1u;
    };
    std::vector<u32> list{KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_LO,
                          static_cast<u32>(base >> 8u), static_cast<u32>(base >> 40u),
                          KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_RSRC2, 3u << 1u};
    std::vector<u32> descriptors(count * step / sizeof(u32));
    for (u32 i = 0; i < count; ++i) {
      const auto at = last && i == writer ? tables + redirected * step : target(i);
      auto *words = descriptors.data() + i * step / sizeof(u32);
      words[0] = static_cast<u32>(at);
      words[1] = static_cast<u32>(at >> 32u);
      words[2] = 4;
      words[3] = DstSel(4, 5, 6, 7) | (static_cast<u32>(Prospero::BufferFormat::k32UInt) << 12u);
      words[8] = static_cast<u32>(texture >> 8u);
      words[9] = static_cast<u32>(texture >> 40u) | (static_cast<u32>(Prospero::BufferFormat::k32UInt) << 20u);
      words[10] = 3u | 3u << 14u;
      words[11] = DstSel(4, 5, 6, 7) | (static_cast<u32>(Prospero::ImageType::kColor2D) << 28u) |
                  (describes_nothing(i) ? 2u << 20u : 0u);
      const auto table = tables + i * step;
      if (i % 5 == 4) {
        list.insert(list.end(), {KYTY_PM4(2, Pm4::IT_EVENT_WRITE, 0), 0x407u,
                                 KYTY_PM4(8, Pm4::IT_ACQUIRE_MEM, 0), 0, 0, 0, 0, 0, 0, 0});
      }
      list.insert(list.end(), {KYTY_PM4(5, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_USER_DATA_0,
                               static_cast<u32>(table), static_cast<u32>(table >> 32u), value(i),
                               KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0), 1, 1, 1, 0x41u});
    }
    // As the guest does, which waits here for what the GPU wrote.
    std::memcpy(reinterpret_cast<void *>(tables), descriptors.data(), descriptors.size() * sizeof(u32));
    context.GetGpu().SendCommandSync([&] {
      std::memcpy(reinterpret_cast<void *>(lists), list.data(), list.size() * sizeof(u32));
      CommandProcessor processor(context, 0);
      processor.BufferInit();
      if (round == 0) context.MapMemory(base, size);
      processor.GetShCtx().SetCsShader({.data_addr = base, .num_thread_x = 1, .num_thread_y = 1,
                                        .num_thread_z = 1, .wave_size = 64, .user_sgpr = 3});
      const std::span commands{reinterpret_cast<const u32 *>(lists), list.size()};
      const auto submitted = ahead->Submit(0, commands);
      const auto start = std::chrono::steady_clock::now();
      while (ahead->TakeCounts().lists == 0 &&
             std::chrono::steady_clock::now() - start < std::chrono::seconds(5)) {
        std::this_thread::yield();
      }
      // The writer's sum is an address in the last round.
      const auto word = [&](u32 i) {
        return gpu_words && i != by_cpu && !(last && i == writer) ? (round + 1u) * 0x1000000u + i : 0u;
      };
      context.GetBufferCache().EndDrawWindow(); // As before every list.
      context.GetBufferCache().ApplyHostStores();
      for (u32 i = 0; i < count; ++i) {
        if (word(i) == 0u) continue;
        (void)context.GetBufferCache().ObtainBuffer(tables + i * step + 0x10, 4, true);
        context.GetBufferCache().FillBuffer(tables + i * step + 0x10, 4, word(i), false);
      }
      ahead->Begin(submitted.get());
      Pm4Execution execution;
      const auto began = std::chrono::steady_clock::now();
      const auto window = context.GetBufferCache().DrawWindow(), kept = PerfDiag::GetStats().run_flushes.load();
      Require(name, "packets", processor.Process(execution, commands) == Pm4ProcessResult::Complete,
              "the command processor did not finish the packets");
      Require(name, "draw windows", context.GetBufferCache().DrawWindow() == window + count / 5 * 2,
              "a flush did not end its draw window, or ended two");
      Require(name, "flushes within runs",
              g_dispatch_runs == 0 || round == 0 || PerfDiag::GetStats().run_flushes.load() > kept,
              "every flush ended a run");
      if (round == 1) waits = 0;
      if (round > 1) recording += std::chrono::steady_clock::now() - began;
      ahead->End(true);
      Require(name, "run end", runs->Empty(), "a list ended with dispatches that were not recorded");
      runs->CollectCounts();
      auto &cache = context.GetBufferCache();
      std::vector<u32> actual((count + 1) * step / sizeof(u32));
      cache.ReadMemory(output, actual.size() * sizeof(u32));
      Require(name, "readback",
              LibKernel::Memory::TryReadBacking(output, actual.data(), actual.size() * sizeof(u32)),
              "the output could not be read back");
      for (u32 i = 0; i <= count; ++i) {
        // What the writer and the redirected dispatch stored in the round before is still there.
        const bool elsewhere = last && (i == writer || i == redirected);
        const u32 before = gpu_words && i != by_cpu ? round * 0x1000000u + i : 0u; // Of the last round.
        const u32 expected = i == spare ? (last ? value(redirected) + word(redirected) : 0u)
                             : elsewhere ? (round - 1u) * 1000u + i + 1u + before
                                         : value(i) + word(i) + (describes_nothing(i) ? 0u : texel);
        const auto got = actual[i * step / sizeof(u32)];
        Require(name, "stored words", got == expected,
                "round " + std::to_string(round) + " dispatch " + std::to_string(i) + " expected " +
                    Hex(expected) + ", got " + Hex(got));
      }
    });
  }
  const auto by_threads = prepared.load();
  std::printf("%s: other threads prepared %llu of %u dispatches, %.2f us each on the GPU thread, %.2f of it waiting for them\n", name,
              static_cast<unsigned long long>(by_threads), rounds * count,
              static_cast<double>(recording.count()) / 1e3 / ((rounds - 2) * count),
              static_cast<double>(waits.exchange(0)) / 1e3 / ((rounds - 2) * count));
  const char *assumes = std::getenv("KYTY_ASSUME_GPU_WORDS");
  const bool none = g_dispatch_runs == 0 || (gpu_words && assumes != nullptr && assumes[0] == '0');
  Require(name, "use", none ? by_threads <= rounds : by_threads > rounds * count / 4,
          "other threads prepared hardly any dispatch, or did with the runs off");
  uint64_t missed = 0;
  for (const auto &miss : misses) missed += miss.load();
  Require(name, "misses", by_threads + missed == noted.load(),
          fmt::format("{} dispatches noted, but {} prepared and {} with a reason why not", noted.load(), by_threads,
                      missed));
  Require(name, "refused textures", refused != 0, "no texture was refused, so nothing was tested");
  Require(name, "check mode", PerfDiag::GetStats().dispatches_wrong == 0,
          "a prepared dispatch differs from one prepared in order");
  CheckLookedAhead(name, !none);

  context.GetGpu().SendCommandSync([&] {
    CommandProcessor processor(context, 0);
    processor.BufferInit();
    context.UnmapMemory(base, size);
    context.GetCommandScheduler().Finish();
  });
  LibKernel::Memory::InstallGpuResources(nullptr);
  context.ShutdownGpu();
  Require(name, "release",
          LibKernel::Memory::KernelMunmap(base, size) == 0 &&
              LibKernel::Memory::KernelReleaseDirectMemory(direct, size) == 0,
          "guest allocation release failed");
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "");
#else
  unsetenv("KYTY_READ_AHEAD");
#endif
  std::printf("[gpu]     %-32s ok\n", name);
}

// Four dispatches in a row share a table of which the GPU wrote two parts: an address that the shader loads
// from, which the host needs too and reads back for the first of them, and a word far from it, which stays
// with the GPU. The other three can be prepared by threads. In check mode each difference counts that is
// planted in what they prepared: nothing the GPU thread read back itself may hide it.
void CheckRunsWithHostWords(VulkanHarness &vulkan) {
  constexpr const char *name = "DispatchRunsHostWords";
  constexpr uint64_t base = 0x0000000207b00000ull, size = 0x400000, step = 0x40;
  constexpr uint64_t lists = base + 0x10000, tables = base + 0x100000, output = base + 0x200000;
  constexpr uint64_t leaves = base + 0x300000;
  constexpr u32 distant = 0x20000, count = 120, shared = 4, rounds = 14;
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "1");
#else
  setenv("KYTY_READ_AHEAD", "1", 1);
#endif
  RenderContext context(vulkan.RuntimeContext());
  context.InitializeGpu(nullptr);
  void *mapped = reinterpret_cast<void *>(base);
  int64_t direct = -1;
  Require(name, "allocation",
          LibKernel::Memory::KernelAllocateDirectMemory(
              0, LibKernel::Memory::KernelGetDirectMemorySize(), size, 0x10000, 0, &direct) == 0 &&
              LibKernel::Memory::KernelMapDirectMemory(&mapped, size, 0x33, 0x10, direct, 0x10000) == 0,
          "guest allocation failed");
  std::memset(mapped, 0, size);
  LibKernel::Memory::InstallGpuResources(&context);
  // s_load_dwordx2 s[8:9], s[0:1]; s_load_dword s10, s[0:1], distant; global_load_dword v1, v0, s[8:9];
  // v1 += s10; stores v1 through s[4:7].
  static const auto code = [] {
    std::vector<u32> words{EncodeSmem0(0x01, 8, 0), EncodeSmem1(0, 125), EncodeSmem0(0x00, 10, 0),
                           EncodeSmem1(distant, 125), EncodeVop1(0x01, 0, InlineU32(0)),
                           EncodeFlat0(0x0c, 2), EncodeFlat1(1, 8, 0, 0), EncodeVop2(0x25, 1, 10, 1),
                           EncodeMubuf0(0x1cu, 0, false, false), EncodeMubuf1(1, 1, 0)};
    AppendEnd(&words);
    return words;
  }();
  std::memcpy(mapped, code.data(), code.size() * sizeof(u32));
  ShaderMapUserData(base, {.type = Prospero::ShaderBinaryType::kCs,
                           .code_size_bytes = static_cast<u32>(code.size() * sizeof(u32))});
  auto *ahead = context.GetPipelineCache().GetReadAhead();
  auto *runs = context.GetDrawRuns();
  Require(name, "threads", ahead != nullptr && runs != nullptr, "nothing prepares dispatches");
  std::vector<u32> list{KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_LO,
                        static_cast<u32>(base >> 8u), static_cast<u32>(base >> 40u),
                        KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_RSRC2, 8u << 1u};
  for (u32 i = 0; i < count; ++i) {
    const auto table = tables + i / shared * step, target = output + i * step;
    list.insert(list.end(), {KYTY_PM4(10, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_USER_DATA_0,
                             static_cast<u32>(table), static_cast<u32>(table >> 32u), 0u, 0u,
                             static_cast<u32>(target), static_cast<u32>(target >> 32u), 4u,
                             DstSel(4, 5, 6, 7) | (static_cast<u32>(Prospero::BufferFormat::k32UInt) << 12u),
                             KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0), 1, 1, 1, 0x41u});
  }
  std::memcpy(reinterpret_cast<void *>(lists), list.data(), list.size() * sizeof(u32));
  for (u32 i = 0; i < 0x1000; ++i) reinterpret_cast<u32 *>(leaves)[i] = 100000u + i;
  auto &prepared = PerfDiag::GetStats().dispatches_prepared;
  auto &wrong = PerfDiag::GetStats().dispatches_wrong;
  const auto wrong_before = wrong.load();
  u32 late = 0, planted = 0, counted = 0; // In the last rounds, when the words are known.
  const auto prepared_before = prepared.load();
  const bool counts_repeats = std::exchange(DispatchRepeats::g_enabled, true);
  DispatchRepeats::EndFrame();
  (void)DispatchRepeats::Take();
  for (u32 round = 0; round < rounds; ++round) {
    context.GetGpu().SendCommandSync([&] {
      CommandProcessor processor(context, 0);
      processor.BufferInit();
      if (round == 0) context.MapMemory(base, size);
      processor.GetShCtx().SetCsShader({.data_addr = base, .num_thread_x = 1, .num_thread_y = 1,
                                        .num_thread_z = 1, .wave_size = 64, .user_sgpr = 8});
      DispatchRepeats::EndFrame();
      auto &cache = context.GetBufferCache();
      const std::span commands{reinterpret_cast<const u32 *>(lists), list.size()};
      const auto submitted = ahead->Submit(0, commands);
      const auto start = std::chrono::steady_clock::now();
      while (ahead->TakeCounts().lists == 0 && std::chrono::steady_clock::now() - start < std::chrono::seconds(5)) {
        std::this_thread::yield();
      }
      // The same address each time: what the threads read before it is read back is right, then.
      const auto leaf = [&](u32 table) { return 40u + table; };
      const auto word = [&](u32 table) { return (round + 1u) * 0x1000000u + table; };
      const auto write = [&](uint64_t address, u32 value) {
        (void)cache.ObtainBuffer(address, 4, true);
        cache.FillBuffer(address, 4, value, false);
      };
      for (u32 table = 0; table < count / shared; ++table) {
        const auto pointer = leaves + leaf(table) * sizeof(u32);
        write(tables + table * step, static_cast<u32>(pointer));
        write(tables + table * step + 4, static_cast<u32>(pointer >> 32u));
        write(tables + table * step + distant, word(table));
      }
      const bool plants = round + 1 == rounds;
      DrawRunsTestAccess::PlantDifference(*runs, plants);
      const auto before = prepared.load();
      const auto wrong_now = wrong.load();
      ahead->Begin(submitted.get());
      Pm4Execution execution;
      Require(name, "packets", processor.Process(execution, commands) == Pm4ProcessResult::Complete,
              "the command processor did not finish the packets");
      ahead->End(true);
      DrawRunsTestAccess::PlantDifference(*runs, false);
      if (round + 3 >= rounds && !plants) late += static_cast<u32>(prepared - before);
      if (plants) {
        planted = static_cast<u32>(prepared - before);
        counted = static_cast<u32>(wrong - wrong_now);
        wrong = wrong_now;
      }
      runs->CollectCounts();
      for (u32 i = 0; i < count; ++i) {
        u32 got = 0;
        cache.ReadMemory(output + i * step, sizeof(got));
        LibKernel::Memory::TryReadBacking(output + i * step, &got, sizeof(got));
        const u32 expected = 100000u + leaf(i / shared) + word(i / shared);
        Require(name, "stored words", got == expected,
                "round " + std::to_string(round) + " dispatch " + std::to_string(i) + " expected " +
                    Hex(expected) + ", got " + Hex(got));
      }
    });
  }
  const auto repeats = DispatchRepeats::Take();
  DispatchRepeats::g_enabled = counts_repeats;
  Require(name, "repeated dispatches",
          repeats.dispatches == rounds * count && repeats.repeats[1].same > rounds * count / 2 &&
              repeats.prepared == prepared - prepared_before,
          "dispatches, repeated ones or those that other threads prepared were not counted right");
  std::printf("%s: repeats of the round before: %u, unchanged %u, held by stamps %u, with words %u, wrong %u, reads "
              "unknown %u\n",
              name, repeats.repeats[1].same, repeats.repeats[1].unchanged, repeats.repeats[1].stamped,
              repeats.repeats[1].held, repeats.repeats[1].wrong, repeats.repeats[1].unread);
  std::printf("%s: other threads prepared %u of %u late dispatches, %u of %u planted differences counted\n", name,
              late, 2 * count, counted, planted);
  const char *assumes = std::getenv("KYTY_ASSUME_GPU_WORDS");
  Require(name, "use", g_dispatch_runs == 0 || (assumes != nullptr && assumes[0] == '0') || late > count,
          "dispatches that share a table were not prepared by other threads");
  Require(name, "check mode", wrong == wrong_before, "a prepared dispatch differs from one prepared in order");
  Require(name, "planted difference", counted == (g_dispatch_runs == 2 ? planted : 0u),
          "the check mode did not count a planted difference");
  context.GetGpu().SendCommandSync([&] {
    CommandProcessor processor(context, 0);
    processor.BufferInit();
    context.UnmapMemory(base, size);
    context.GetCommandScheduler().Finish();
  });
  LibKernel::Memory::InstallGpuResources(nullptr);
  context.ShutdownGpu();
  Require(name, "release",
          LibKernel::Memory::KernelMunmap(base, size) == 0 &&
              LibKernel::Memory::KernelReleaseDirectMemory(direct, size) == 0,
          "guest allocation release failed");
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "");
#else
  unsetenv("KYTY_READ_AHEAD");
#endif
  std::printf("[gpu]     %-32s ok\n", name);
}

// Dispatches whose descriptors the GPU wrote just before them, so that the host has to wait for these. The
// GPU thread does the first of each draw window itself and the others are noted, unless something else in the
// window may have written descriptors. One that a noted dispatch writes for a later one of the same run is
// waited for in place, and then none is noted for a while. Every word must be where its descriptor says.
void CheckReadbackRuns(VulkanHarness &vulkan) {
  constexpr const char *name = "ReadbackRuns";
  constexpr uint64_t base = 0x0000000207b00000ull, size = 0x200000, step = 0x40;
  constexpr uint64_t other = base + 0x1000, lists = base + 0x10000, list_step = 0x700;
  // Half of the tables lie behind a border of the windows in which memory is read back, and on other pages.
  constexpr uint64_t border = base + 0x100000, plain = base + 0x90000, output = base + 0x180000;
  constexpr u32 windows = 64; // As in PipelineCache::DispatchWaited.
  // The writer is right before the one it writes for, and both so early that nothing is submitted in between.
  constexpr u32 count = 40, writer = 10, moved = writer + 1;
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "1");
#else
  setenv("KYTY_READ_AHEAD", "1", 1);
#endif
  RenderContext context(vulkan.RuntimeContext());
  context.InitializeGpu(nullptr);
  void *mapped = reinterpret_cast<void *>(base);
  int64_t direct = -1;
  Require(name, "allocation",
          LibKernel::Memory::KernelAllocateDirectMemory(
              0, LibKernel::Memory::KernelGetDirectMemorySize(), size, 0x10000, 0, &direct) == 0 &&
              LibKernel::Memory::KernelMapDirectMemory(&mapped, size, 0x33, 0x10, direct, 0x10000) == 0,
          "guest allocation failed");
  std::memset(mapped, 0, size);
  LibKernel::Memory::InstallGpuResources(&context);
  // s_load_dword s3, s[0:1], 0x10; s_load_dwordx4 s[4:7], s[0:1]; stores s2 plus s3, which is zero and could be
  // left to the GPU. The other one is another program that does the same.
  for (const auto address : {base, other}) {
    std::vector<u32> code{EncodeSmem0(0x00, 3, 0), EncodeSmem1(0x10, 125), EncodeSmem0(0x02, 4, 0),
                          EncodeSmem1(0, 125), EncodeVop1(0x01, 0, InlineU32(0)), EncodeVop1(0x01, 1, 2),
                          EncodeVop2(0x25, 1, 3, 1), EncodeMubuf0(0x1cu, 0, false, false), EncodeMubuf1(1, 1, 0)};
    if (address == other) code.insert(code.begin(), EncodeVop1(0x01, 2, InlineU32(1)));
    AppendEnd(&code);
    std::memcpy(reinterpret_cast<void *>(address), code.data(), code.size() * sizeof(u32));
    ShaderMapUserData(address, {.type = Prospero::ShaderBinaryType::kCs,
                                .code_size_bytes = static_cast<u32>(code.size() * sizeof(u32))});
  }
  const auto table_of = [](u32 i) { return border - count / 2 * step + i * step; };
  // Each has two places to store to, in turn, so that an old descriptor shows.
  const auto target = [](u32 i, u32 turn) { return output + i * step + (turn & 1u) * 0x20u; };
  const auto describe = [](uint64_t table, uint64_t at) {
    const std::array<u32, 4> words{static_cast<u32>(at), static_cast<u32>(at >> 32u), 4u,
                                   DstSel(4, 5, 6, 7) | (static_cast<u32>(Prospero::BufferFormat::k32UInt) << 12u)};
    std::memcpy(reinterpret_cast<void *>(table), words.data(), sizeof(words));
  };
  for (u32 i = 0; i < count; ++i) describe(table_of(i), target(i, 0));
  describe(plain, table_of(moved));

  auto *ahead = context.GetPipelineCache().GetReadAhead();
  auto *runs = context.GetDrawRuns();
  Require(name, "threads", ahead != nullptr && runs != nullptr, "nothing prepares dispatches");
  auto &stats = PerfDiag::GetStats();
  const auto wrong_before = stats.dispatches_wrong.load();
  stats.dispatches_prepared = 0;
  // Between: another program writes a descriptor there. Own: a dispatch of the run itself does.
  enum class Writes { None, Before, Between, Own };
  const auto saved = std::exchange(g_note_readbacks, 2);
  u32 round = 0, turn = 0;
  auto &misses = stats.run_misses[1];
  auto &in_place = stats.wait_count[static_cast<size_t>(PerfDiag::WaitReason::SrtWalkerFault)];
  u32 noted = 0, no_tables = 0, changed = 0, waits_in_place = 0, left_words = 0; // Of the last list.
  // Runs a list in a window of its own, and returns how many of its dispatches were noted and how many of
  // those waited for unfinished work.
  const auto run = [&](const char *check, u32 dispatches, Writes writes) {
    std::pair<uint64_t, uint64_t> counts;
    context.GetGpu().SendCommandSync([&] {
      CommandProcessor processor(context, 0);
      processor.BufferInit();
      if (round == 0) context.MapMemory(base, size);
      round++;
      processor.GetShCtx().SetCsShader({.data_addr = base, .num_thread_x = 1, .num_thread_y = 1,
                                        .num_thread_z = 1, .wave_size = 64, .user_sgpr = 3});
      auto &cache = context.GetBufferCache();
      const auto old_turn = turn;
      turn += writes != Writes::None ? 1u : 0u;
      const bool late = writes == Writes::Between || writes == Writes::Own;
      const auto value = [&](u32 i) {
        return writes == Writes::Own && i == writer ? static_cast<u32>(target(moved, turn)) : round * 1000u + i + 1u;
      };
      std::vector<u32> list;
      const auto program = [&](uint64_t address) {
        list.insert(list.end(), {KYTY_PM4(4, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_LO,
                                 static_cast<u32>(address >> 8u), static_cast<u32>(address >> 40u),
                                 KYTY_PM4(3, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_PGM_RSRC2, 3u << 1u});
      };
      const auto dispatch = [&](uint64_t table, u32 word) {
        list.insert(list.end(), {KYTY_PM4(5, Pm4::IT_SET_SH_REG, 0), Pm4::COMPUTE_USER_DATA_0,
                                 static_cast<u32>(table), static_cast<u32>(table >> 32u), word,
                                 KYTY_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0), 1, 1, 1, 0x41u});
      };
      program(base);
      for (u32 i = 0; i < dispatches; ++i) {
        if (writes == Writes::Between && i == writer) {
          program(other);
          dispatch(plain, static_cast<u32>(target(moved, turn)));
          program(base);
        }
        dispatch(table_of(i), value(i));
      }
      const auto address = lists + (round - 1u) * list_step;
      Require(name, check, list.size() * sizeof(u32) <= list_step && address + list_step <= plain,
              "the lists do not fit");
      std::memcpy(reinterpret_cast<void *>(address), list.data(), list.size() * sizeof(u32));

      cache.EndDrawWindow(); // As before every list.
      cache.ApplyHostStores();
      if (writes != Writes::None) {
        for (u32 i = 0; i < count; ++i) {
          const auto at = late && i == moved                    ? target(i, old_turn)
                          : writes == Writes::Own && i == writer ? table_of(moved)
                                                                 : target(i, turn);
          (void)cache.ObtainBuffer(table_of(i), 4, true);
          cache.FillBuffer(table_of(i), 4, static_cast<u32>(at), false);
        }
      }
      if (writes == Writes::Before) {
        // One write of all tables, as a dispatch makes it.
        for (u32 i = 0; i < count; ++i) (void)cache.ObtainBuffer(table_of(i), step, true);
      }
      stats.readbacks_noted = stats.readbacks_waited = stats.dispatches_noted = 0;
      for (auto &miss : misses) miss = 0;
      const auto faults = in_place.load();
      stats.gpu_srt_words = 0;
      const std::span commands{reinterpret_cast<const u32 *>(address), list.size()};
      const auto submitted = ahead->Submit(0, commands);
      ahead->Begin(submitted.get());
      Pm4Execution execution;
      auto result = processor.Process(execution, commands);
      const auto start = std::chrono::steady_clock::now();
      while (result == Pm4ProcessResult::Blocked &&
             std::chrono::steady_clock::now() - start < std::chrono::seconds(5)) {
        result = processor.Process(execution, commands);
      }
      ahead->End(true);
      Require(name, check, result == Pm4ProcessResult::Complete && runs->Empty(),
              "the list did not come to its end");
      runs->CollectCounts();
      counts = {stats.readbacks_noted.exchange(0), stats.readbacks_waited.exchange(0)};
      noted = static_cast<u32>(stats.dispatches_noted.load());
      no_tables = static_cast<u32>(misses[static_cast<size_t>(PerfDiag::RunMiss::NoTables)].load());
      changed = static_cast<u32>(misses[static_cast<size_t>(PerfDiag::RunMiss::Words)].load());
      waits_in_place = static_cast<u32>(in_place.load() - faults);
      left_words = static_cast<u32>(stats.gpu_srt_words.load());
      cache.ReadMemory(output, count * step);
      for (u32 i = 0; i < dispatches; ++i) {
        if (writes == Writes::Own && i == writer) continue; // It stored the descriptor.
        u32 got = 0;
        LibKernel::Memory::TryReadBacking(target(i, turn), &got, sizeof(got));
        Require(name, check, got == value(i),
                "dispatch " + std::to_string(i) + " expected " + Hex(value(i)) + ", got " + Hex(got));
      }
      // The next list finds the descriptor of the writer as the others.
      if (writes == Writes::Own) {
        (void)cache.ObtainBuffer(table_of(writer), 4, true);
        cache.FillBuffer(table_of(writer), 4, static_cast<u32>(target(writer, turn)), false);
      }
    });
    return counts;
  };
  using Counts = std::pair<uint64_t, uint64_t>;
  const auto expect = [&](const char *check, Counts got, uint64_t noted, uint64_t waited) {
    const Counts wanted = g_dispatch_runs == 0 ? Counts{} : Counts{noted, waited};
    Require(name, check, got == wanted,
            fmt::format("{} dispatches were noted and {} waited, instead of {} and {}", got.first, got.second,
                        wanted.first, wanted.second));
  };
  // Of the last list the threads could read all tables that they were to, nobody waited in place, and no word
  // was left to the GPU, which costs a copy.
  const auto expect_readable = [&](const char *check) {
    Require(name, check, no_tables == 0 && changed == 0 && waits_in_place == 0 && left_words == 0,
            fmt::format("other threads could not read the tables of {} dispatches and read {} too early, {} reads "
                        "waited in place, and {} words were left to the GPU",
                        no_tables, changed, waits_in_place, left_words));
  };
  const auto sit_out = [&] {
    for (u32 i = 1; i < windows && g_dispatch_runs != 0; ++i) {
      expect("sits out", run("sits out", i == 1 ? count : 2, Writes::None), 0, 0);
    }
  };
  // Nothing tells before that the program waits. So in the first list with GPU-written descriptors all are noted,
  // as those of any program, and the first waits in place. Only from then on it is known.
  expect("first list", run("first list", count, Writes::None), 0, 0);
  expect("found to wait", run("found to wait", count, Writes::Before), 0, 1);
  Require(name, "found to wait", g_dispatch_runs == 0 || noted == count, "the program was known to wait before");
  sit_out();
  // The threads failed at the tables of that list and read few of the next one, until some were right again.
  expect("after sitting out", run("after sitting out", count, Writes::Before), count - 1, 0);
  for (u32 i = 0; i < 6; ++i) {
    expect("written before the window", run("written before the window", count, Writes::Before), count - 1, 0);
    expect_readable("written before the window");
    expect("next window", run("next window", count, Writes::None), count - 1, 0);
    expect_readable("next window");
  }
  Require(name, "use", g_dispatch_runs == 0 || stats.dispatches_prepared != 0,
          "other threads prepared none of the dispatches");
  // The nine after the first; the one that follows the writer and all later ones do not stay in the list.
  expect("written in between", run("written in between", count, Writes::Between), writer - 1, 0);
  expect("after that window", run("after that window", count, Writes::None), count - 1, 0);
  expect("written by the run", run("written by the run", count, Writes::Own), count - 1, 1);
  sit_out();
  expect("noted again", run("noted again", count, Writes::Before), count - 1, 0);
  g_note_readbacks = 0;
  expect("turned off", run("turned off", count, Writes::Before), 0, 0);
  g_note_readbacks = 1;
  const auto all = run("all noted", count, Writes::Before);
  Require(name, "all noted", all.first == (g_dispatch_runs == 0 ? 0u : count), "a dispatch was not noted");
  std::printf("%s: with all noted, other threads could not read the tables of %u of %u dispatches and read %u too "
              "early, %u reads waited in place, %u words were left to the GPU\n",
              name, no_tables, count, changed, waits_in_place, left_words);
  g_note_readbacks = saved;
  Require(name, "check mode", stats.dispatches_wrong == wrong_before,
          "a prepared dispatch differs from one prepared in order");
  context.GetGpu().SendCommandSync([&] {
    CommandProcessor processor(context, 0);
    processor.BufferInit();
    context.UnmapMemory(base, size);
    context.GetCommandScheduler().Finish();
  });
  LibKernel::Memory::InstallGpuResources(nullptr);
  context.ShutdownGpu();
  Require(name, "release",
          LibKernel::Memory::KernelMunmap(base, size) == 0 &&
              LibKernel::Memory::KernelReleaseDirectMemory(direct, size) == 0,
          "guest allocation release failed");
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "");
#else
  unsetenv("KYTY_READ_AHEAD");
#endif
  std::printf("[gpu]     %-32s ok\n", name);
}

// Patches whose draw arguments only the GPU has. It draws them as they are drawn when the CPU reads the
// arguments, with the offsets of each record, several records and instances and a count in memory, and
// nothing is read back. Where the CPU has to read them the queue is suspended meanwhile.
void CheckIndirectPatches(VulkanHarness &vulkan) {
  constexpr const char *name = "IndirectPatches";
  constexpr uint64_t base = 0x0000000207b00000ull, size = 0x200000;
  constexpr uint64_t lists = base + 0x10000, indices = base + 0x20000, records = base + 0x80000;
  constexpr uint64_t draw_count = base + 0xa0000, target = base + 0x100000;
  constexpr u32 side = 32, stride = 32, max_records = 4;
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "1");
#else
  setenv("KYTY_READ_AHEAD", "1", 1);
#endif
  Config::Load({.printf_direction = Config::LogDirection::Silent, .tessellation_enabled = true});
  RenderContext context(vulkan.RuntimeContext());
  context.InitializeGpu(nullptr);
  void *mapped = reinterpret_cast<void *>(base);
  int64_t direct = -1;
  Require(name, "allocation",
          LibKernel::Memory::KernelAllocateDirectMemory(
              0, LibKernel::Memory::KernelGetDirectMemorySize(), size, 0x10000, 0, &direct) == 0 &&
              LibKernel::Memory::KernelMapDirectMemory(&mapped, size, 0x33, 0x10, direct, 0x10000) == 0,
          "guest allocation failed");
  std::memset(mapped, 0, size);
  constexpr std::array<u32, 8> index_data{2, 3, 4, 5, 0, 1, 2, 3};
  std::memcpy(reinterpret_cast<void *>(indices), index_data.data(), sizeof(index_data));
  LibKernel::Memory::InstallGpuResources(&context);

  // Gives each control point its vertex number + s8 and its instance number + s9.
  static const std::vector<u32> local{
      EncodeVop2(0x25, 2, 8, 2), EncodeVop2(0x25, 5, 9, 5), EncodeVop2(0x0b, 16, 255u, 3), 16u,
      EncodeDs0(0x0e, (1u << 8u) | 0u), EncodeDs1Ex(0, 5, 2, 16), EncodeSop1(0x20, 0, 6), 0xffffffffu};
  // Every factor is 1 + vertex + 4 * instance of the first control point. The second one adds its own s8.
  const auto make_control = [](bool reads_offset) {
    std::vector<u32> code;
    AppendVop3(&code, 0x148, 16, Vgpr(1), InlineU32(8), InlineU32(5)); // Control point.
    AppendVop3(&code, 0x148, 18, Vgpr(1), InlineU32(0), InlineU32(8)); // Patch.
    code.insert(code.end(), {EncodeVop2(0x1a, 17, InlineU32(4), 16), EncodeDs0(0x37, (1u << 8u) | 0u),
                             EncodeDs1Ex(10, 0, 0, 17)});
    AppendVop3(&code, 0x346, 12, Vgpr(11), InlineU32(2), Vgpr(10));
    code.push_back(EncodeVop2(0x25, 12, InlineU32(1), 12));
    if (reads_offset) code.push_back(EncodeVop2(0x25, 12, 8, 12));
    code.insert(code.end(), {EncodeVop1(0x06, 12, Vgpr(12)), EncodeMubuf0(0x1c, 0),
                             EncodeMubuf1(16, 2, 17, 2), EncodeVopc(0xd4, InlineU32(1), 16),
                             EncodeVop2(0x0b, 4, InlineU32(24), 18)});
    for (const u32 reg : {0u, 1u, 2u, 3u, 6u, 7u}) code.push_back(EncodeVop1(0x01, reg, Vgpr(12)));
    code.insert(code.end(), {EncodeMubuf0(0x1e), EncodeMubuf1(0, 2, 4, 4), EncodeMubuf0(0x1d, 16),
                             EncodeMubuf1(6, 2, 4, 4)});
    AppendEnd(&code);
    return code;
  };
  static const std::array controls{make_control(false), make_control(true)};
  // U^2 is interpolated between the vertices, so each pixel tells the number of segments.
  static const auto evaluation = [] {
    std::vector<u32> code{EncodeVop2(0x03, 0, Vgpr(5), 5), EncodeVop2(0x03, 0, 243u, 0),
                          EncodeVop2(0x03, 1, Vgpr(6), 6), EncodeVop2(0x03, 1, 243u, 1),
                          EncodeVop2(0x08, 2, Vgpr(5), 5)};
    AppendVMovU32(&code, 3, 0);
    AppendVMovLiteral(&code, 4, 0x3f800000u);
    code.insert(code.end(), {EncodeExp0(0x0c, 0xf), EncodeExp1(0, 1, 3, 4), EncodeExp0(0x20, 0xf),
                             EncodeExp1(2, 3, 3, 4)});
    AppendEnd(&code);
    return code;
  }();
  static const auto pixel = [] {
    std::vector<u32> code;
    for (u32 component = 0; component < 2; component++) {
      code.push_back(EncodeVintrp(0, 20 + component, 0, component, 0));
      code.push_back(EncodeVintrp(1, 20 + component, 0, component, 1));
    }
    AppendVMovU32(&code, 22, 0);
    AppendVMovLiteral(&code, 23, 0x3f800000u);
    code.insert(code.end(), {EncodeExp0(0, 0xf), EncodeExp1(20, 21, 22, 23)});
    AppendEnd(&code);
    return code;
  }();
  static ShaderUserData user_data{};
  const auto map = [](const std::vector<u32> &code, Prospero::ShaderBinaryType type) {
    ShaderMapUserData(reinterpret_cast<uint64_t>(code.data()),
                      {.type = type,
                       .user_data = type == Prospero::ShaderBinaryType::kPs ? nullptr : &user_data,
                       .code_size_bytes = static_cast<u32>(code.size() * sizeof(u32))});
  };
  map(local, Prospero::ShaderBinaryType::kHsFront);
  for (const auto &control : controls) map(control, Prospero::ShaderBinaryType::kHsBack);
  map(evaluation, Prospero::ShaderBinaryType::kGs);
  map(pixel, Prospero::ShaderBinaryType::kPs);

  // Vertices or indices, instances, first index, vertex offset, first instance.
  struct Record {
    u32 count, instances, first_index;
    int32_t vertex;
    u32 instance;
  };
  constexpr std::array<Record, max_records> drawn{
      {{4, 1, 0, 3, 2}, {4, 2, 4, 5, 0}, {0, 1, 0, 0, 0}, {4, 1, 0, 1, 1}}};
  constexpr u32 hs = Pm4::SPI_SHADER_USER_DATA_HS_0, gs = Pm4::SPI_SHADER_USER_DATA_GS_0;
  constexpr u32 unpatched = 1; // What s8 and s9 hold where no packet writes them.

  context.GetGpu().SendCommandSync([&] {
    auto *ahead = context.GetPipelineCache().GetReadAhead();
    Require(name, "threads", ahead != nullptr && context.GetDrawRuns() != nullptr, "nothing prepares draws");
    CommandProcessor processor(context, 0);
    processor.BufferInit();
    context.MapMemory(base, size);
    auto &cache = context.GetBufferCache();
    auto &executor = context.GetRenderExecutor();
    auto &scheduler = context.GetCommandScheduler();
    auto &registers = processor.GetCtx();
    auto &shaders = processor.GetShCtx();
    registers.SetShaderStages(0x0060210du); // LS+HS+TES, wave32
    registers.SetLsHsConfig(0x00010401u);   // Four control points in and out.
    registers.SetTfParam(0x42u);            // Quads, whole factors, clockwise.
    registers.SetHosMinTessLevel(1);
    registers.SetHosMaxTessLevel(64);
    registers.SetViewportTransformControl(0x300);
    registers.SetViewportScaleOffset(0, side / 2, side / 2, side / 2, side / 2, 1, 0);
    registers.SetViewportZMax(0, 1);
    registers.SetScreenScissor(0, 0, side, side);
    registers.SetWindowScissor(0, 0, side, side, false);
    registers.SetGenericScissor(0, 0, side, side, false);
    registers.SetRenderTargetMask(0xf);
    registers.SetShaderMask(0xf);
    registers.SetTargetOutputMode(0, 9);
    registers.SetPsInControl(0x8001);
    registers.SetPsInputEna(2);
    registers.SetPsInputAddr(2);
    registers.SetPsInputSettings(0, 0);
    registers.SetColorBase(0, {.addr = target});
    registers.SetColorInfo(0, {.format = Prospero::ChannelLayout::k32_32_32_32,
                               .channel_type = Prospero::ChannelType::kFloat,
                               .channel_order = Prospero::ChannelOrder::kStandard});
    registers.SetColorAttrib2(0, {.height = side - 1, .width = side - 1});
    registers.SetColorAttrib3(0, {.tile_mode = Prospero::TileMode::kLinear, .dimension = 1});
    // Every instance covers the target, and adds up.
    HW::BlendControl adds{};
    adds.enable = true;
    adds.color_srcblend = adds.color_destblend = adds.alpha_srcblend = adds.alpha_destblend =
        static_cast<uint8_t>(Prospero::BlendFactor::kOne);
    registers.SetBlendControl(0, adds);
    processor.GetUcfg().SetPrimitiveType(Prospero::PrimitiveType::kPatch);
    processor.SetIndexType(1);
    processor.SetIndexBaseAddress(indices);
    processor.SetIndexBufferSize(static_cast<u32>(index_data.size()));
    processor.SetDrawIndirectArgsBaseAddress(records);
    shaders.SetLsShaderBase(reinterpret_cast<uint64_t>(local.data()));
    shaders.SetHsShaderResource2({.user_sgpr = 2});
    shaders.SetEsShaderBase(reinterpret_cast<uint64_t>(evaluation.data()));
    shaders.SetPsShaderBase(reinterpret_cast<uint64_t>(pixel.data()));

    const auto write = [&](uint64_t address, u32 value) {
      (void)cache.ObtainBuffer(address, sizeof(u32), true);
      cache.FillBuffer(address, sizeof(u32), value, false);
    };
    struct Case {
      bool indexed = false;
      u32 vertex_register = Pm4::SH_NOP, instance_register = Pm4::SH_NOP;
      std::optional<u32> count;    // In memory.
      bool reads_offset = false;   // In the HS.
      bool draw_index = false;     // Which only the CPU can write.
      bool then_direct = false;    // A draw that takes over the last record's instance count.
    };
    u32 run_count = 0;
    const auto run = [&](const Case &test) {
      const bool by_cpu = test.reads_offset || test.draw_index;
      const u32 listed = test.then_direct ? 2 : max_records;
      const u32 used = test.count.value_or(listed);
      const auto text = fmt::format("{} {:x}/{:x} count {} {}", test.indexed ? "indexed" : "auto",
                                     test.vertex_register, test.instance_register, used,
                                     test.reads_offset ? "offset read"
                                     : test.draw_index ? "draw index"
                                     : test.then_direct ? "then direct"
                                                        : "by the GPU");
      const char *label = text.c_str();
      // Guest memory holds records that draw nothing.
      static constexpr std::array<u32, max_records * stride / sizeof(u32)> zeros{};
      Require(name, label, LibKernel::Memory::TryWriteBacking(records, zeros.data(), sizeof(zeros)) &&
                               LibKernel::Memory::TryWriteBacking(draw_count, zeros.data(), sizeof(u32)),
              "guest memory could not be cleared");
      for (u32 i = 0; i < listed; ++i) {
        const auto &record = drawn[i];
        const auto at = records + i * stride;
        write(at, record.count);
        write(at + 4, record.instances);
        if (test.indexed) write(at + 8, record.first_index);
        write(at + (test.indexed ? 12 : 8), static_cast<u32>(record.vertex));
        write(at + (test.indexed ? 16 : 12), record.instance);
      }
      if (test.count) write(draw_count, *test.count);
      shaders.SetHsUserSgpr(0, unpatched);
      shaders.SetHsUserSgpr(1, unpatched);
      shaders.SetHsShaderBase(reinterpret_cast<uint64_t>(controls[test.reads_offset ? 1 : 0].data()));
      processor.BufferInit();
      RenderColorInfo resolved{};
      RenderExecutorTestAccess::ResolveRenderColorTarget(executor, scheduler.Current(), resolved, 0);
      RenderExecutorTestAccess::ResetBindings(executor);
      TextureCacheTestAccess::ClearImage(context.GetTextureCache(), scheduler.Current(), resolved.image_id,
                                         {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1}, {});

      std::vector<u32> list{
          KYTY_PM4(10, test.indexed ? Pm4::IT_DRAW_INDEX_INDIRECT_MULTI : Pm4::IT_DRAW_INDIRECT_MULTI, 0),
          0, test.vertex_register, test.instance_register,
          (test.draw_index ? 1u << 31u | (hs + 20) : Pm4::SH_NOP) | (test.count ? 1u << 30u : 0u),
          listed, static_cast<u32>(draw_count), static_cast<u32>(draw_count >> 32u), stride,
          test.indexed ? 0u : 2u};
      if (test.then_direct) {
        list.insert(list.end(), {KYTY_PM4(6, Pm4::IT_DRAW_INDEX_2, 0), 4, static_cast<u32>(indices),
                                 static_cast<u32>(indices >> 32u), 4, 0});
      }
      list.insert(list.end(), {KYTY_PM4(2, Pm4::IT_NUM_INSTANCES, 0), 1});
      const auto list_address = lists + run_count++ * 0x80;
      std::memcpy(reinterpret_cast<void *>(list_address), list.data(), list.size() * sizeof(u32));
      const std::span commands{reinterpret_cast<const u32 *>(list_address), list.size()};

      const auto reason = test.draw_index ? CpuRecords::DrawIndex : CpuRecords::Shaders;
      const auto before = RenderExecutorTestAccess::IndirectPatchCounts(executor, reason);
      PerfDiag::GetStats().indirect_noted = 0;
      const auto submitted = ahead->Submit(0, commands);
      ahead->Begin(submitted.get());
      Pm4Execution execution;
      const auto first = processor.Process(execution, commands);
      auto result = first;
      const auto start = std::chrono::steady_clock::now();
      while (result == Pm4ProcessResult::Blocked &&
             std::chrono::steady_clock::now() - start < std::chrono::seconds(5)) {
        result = processor.Process(execution, commands);
      }
      ahead->End(true);
      Require(name, label, result == Pm4ProcessResult::Complete, "the list did not come to its end");
      Require(name, label, (first == Pm4ProcessResult::Blocked) == (by_cpu || test.then_direct),
              "the queue was not suspended for words the CPU needs, or it was for others");
      const bool on_gpu = cache.HasGpuDirtyBytes(records, sizeof(u32));
      Require(name, label,
              on_gpu == (!(by_cpu || test.then_direct) || used == 0) &&
                  (!test.count || cache.HasGpuDirtyBytes(draw_count, sizeof(u32)) == !by_cpu),
              "arguments that the GPU can take were read back, or the others were not");
      const auto after = RenderExecutorTestAccess::IndirectPatchCounts(executor, reason);
      const u32 read = by_cpu && used != 0 ? 1 : 0;
      Require(name, label,
              after[0] - before[0] == (by_cpu ? 0u : 1u) && after[1] - before[1] == read &&
                  after[2] - before[2] == read,
              "the draw was counted as one of the other kind, or with another reason");
      const bool offsets = test.vertex_register != Pm4::SH_NOP || test.instance_register != Pm4::SH_NOP;
      Require(name, label,
              PerfDiag::GetStats().indirect_noted.load() == (by_cpu || test.count || offsets ? 0u : 1u),
              "a draw was noted that the CPU may have to do, or the other way round");

      std::vector<u32> segments;
      for (u32 i = 0; i < used; ++i) {
        const auto &record = drawn[i];
        if (record.count == 0) continue;
        const u32 vertex = test.indexed ? index_data[record.first_index] : 0;
        const u32 s8 = test.vertex_register == hs ? static_cast<u32>(record.vertex) : unpatched;
        const u32 s9 = test.instance_register == hs + 1 ? record.instance : unpatched;
        for (u32 instance = 0; instance < record.instances; ++instance) {
          segments.push_back(1 + vertex + s8 + 4 * (instance + s9) + (test.reads_offset ? s8 : 0));
        }
      }
      for (u32 instance = 0; test.then_direct && instance < drawn[1].instances; ++instance) {
        segments.push_back(1 + index_data[0] + unpatched + 4 * (instance + unpatched));
      }
      const auto pixels = vulkan.ReadCachedTexel(name, context, resolved.image_id, {}, {side, side, 1});
      for (u32 i = 0; i < side * side; ++i) {
        const float u = (static_cast<float>(i % side) + 0.5f) / static_cast<float>(side);
        float expected = 0;
        for (const u32 count : segments) {
          const auto parts = static_cast<float>(count);
          const float left = std::floor(u * parts) / parts, right = left + 1.f / parts;
          expected += left * left + (u - left) * (left + right);
        }
        const float value = std::bit_cast<float>(pixels[i * 4]);
        Require(name, label, std::abs(value - expected) < 0.002f,
                fmt::format("a record or its offsets were lost: {} instead of {} at {}", value, expected,
                            i % side));
      }
    };
    for (const bool indexed : {false, true}) {
      for (const auto [vertex, instance] :
           {std::pair{Pm4::SH_NOP, Pm4::SH_NOP}, std::pair{hs, hs + 1}, std::pair{hs, Pm4::SH_NOP},
            std::pair{Pm4::SH_NOP, hs + 1}, std::pair{gs + 9, gs + 10}}) {
        for (const auto count : {std::optional<u32>{}, std::optional<u32>{2}, std::optional<u32>{0}}) {
          for (const bool draw_index : {false, true}) {
            run({.indexed = indexed, .vertex_register = vertex, .instance_register = instance,
                 .count = count, .draw_index = draw_index});
          }
        }
      }
      // The HS reads the register too, and only the CPU can write it for that stage.
      run({.indexed = indexed, .vertex_register = hs, .instance_register = hs + 1, .reads_offset = true});
      run({.indexed = indexed, .then_direct = true});
    }
    context.UnmapMemory(base, size);
    scheduler.Finish();
  });
  LibKernel::Memory::InstallGpuResources(nullptr);
  context.ShutdownGpu();
  Require(name, "release",
          LibKernel::Memory::KernelMunmap(base, size) == 0 &&
              LibKernel::Memory::KernelReleaseDirectMemory(direct, size) == 0,
          "guest allocation release failed");
  Config::Load({.printf_direction = Config::LogDirection::Silent});
#if defined(_WIN32)
  _putenv_s("KYTY_READ_AHEAD", "");
#else
  unsetenv("KYTY_READ_AHEAD");
#endif
  std::printf("[gpu]     %-32s ok\n", name);
}

// Pages stored to on both sides of the border of two buffers that touch, and in one behind a gap. Each buffer
// gets its own bytes, though the pages of the first two are closed as one.
void CheckBdaTouchingBuffers(VulkanHarness &vulkan) {
  constexpr const char *name = "BdaTouchingBuffers";
  constexpr uint64_t base = 0x0000000207b00000ull, size = 0x100000, page = BufferCache::CACHING_PAGESIZE;
  constexpr uint64_t output = base + 0x80000;
  RenderContext context(vulkan.RuntimeContext());
  context.InitializeGpu(nullptr);
  void *mapped = reinterpret_cast<void *>(base);
  int64_t direct = -1;
  Require(name, "allocation",
          LibKernel::Memory::KernelAllocateDirectMemory(
              0, LibKernel::Memory::KernelGetDirectMemorySize(), size, 0x10000, 0, &direct) == 0 &&
              LibKernel::Memory::KernelMapDirectMemory(&mapped, size, 0x33, 0x10, direct, 0x10000) == 0,
          "guest allocation failed");
  std::memset(mapped, 0, size);
  LibKernel::Memory::InstallGpuResources(&context);
  context.GetGpu().SendCommandSync([&] {
    CommandProcessor processor(context, 0);
    processor.BufferInit();
    context.MapMemory(base, size);
    auto &cache = context.GetBufferCache();
    // The words around the border, the ends of both, and one behind the gap.
    constexpr std::array places{base, base + page - 4, base + page, base + 2 * page - 4, base + 3 * page + 8};
    const auto left = cache.FindBuffer(base, page), right = cache.FindBuffer(base + page, page);
    (void)cache.FindBuffer(base + 3 * page, page);
    Require(name, "buffers", left != right && cache.FindBuffer(base, page) == left, "the two buffers became one");
    context.PrepareBda();
    auto &joined = PerfDiag::GetStats().bda_buffers_joined;
    for (u32 round = 1; round <= 3; ++round) {
      for (u32 i = 0; i < places.size(); ++i) {
        *reinterpret_cast<volatile u32 *>(places[i]) = round * 100u + i;
      }
      const auto before = joined.load();
      context.PrepareBda();
      Require(name, "joined", joined.load() > before, "buffers that touch were not done as one");
      for (u32 i = 0; i < places.size(); ++i) {
        Require(name, "clean", !cache.IsRegionCpuModified(places[i], 4), "a stored page was not uploaded");
      }
      // From the buffers themselves: BufferCache::CopyBuffer would take the words from guest memory.
      const auto [target, offset] = cache.ObtainBuffer(output, sizeof(u32) * places.size(), true);
      for (u32 i = 0; i < places.size(); ++i) {
        auto &source = cache.GetBuffer(cache.FindBuffer(places[i], 4));
        const vk::BufferCopy copy{source.Offset(places[i]), offset + i * sizeof(u32), sizeof(u32)};
        context.GetCommandScheduler().Current().Handle().copyBuffer(source.Handle(), target->Handle(), 1, &copy);
      }
      (void)cache.StampGpuWrites();
      std::array<u32, places.size()> got{};
      cache.ReadMemory(output, sizeof(got));
      LibKernel::Memory::TryReadBacking(output, got.data(), sizeof(got));
      for (u32 i = 0; i < places.size(); ++i) {
        Require(name, "words", got[i] == round * 100u + i,
                fmt::format("round {} place {}: {}", round, i, got[i]));
      }
    }
    context.UnmapMemory(base, size);
    context.GetCommandScheduler().Finish();
  });
  LibKernel::Memory::InstallGpuResources(nullptr);
  context.ShutdownGpu();
  Require(name, "release",
          LibKernel::Memory::KernelMunmap(base, size) == 0 &&
              LibKernel::Memory::KernelReleaseDirectMemory(direct, size) == 0,
          "guest allocation release failed");
  std::printf("[gpu]     %-32s ok\n", name);
}

// What counts as a repeat of an earlier dispatch, in the same frame and in the one before.
void CheckDispatchRepeats() {
  constexpr const char *name = "DispatchRepeats";
  ShaderModule module;
  ShaderRecompiler::IR::ResourceSnapshot resources;
  resources.flattened_srt = {1, 2};
  const ShaderStageRuntime stage{.module = &module, .resources = &resources};
  HW::ComputeShaderInfo regs;
  regs.cs_regs.user_sgpr = 2;
  const auto note = [&](u32 groups) { DispatchRepeats::Note(nullptr, regs, stage, {groups, 1, 1}, 0x41u, nullptr); };
  const auto next_frame = [] { DispatchRepeats::EndFrame(); };
  next_frame();
  next_frame();
  (void)DispatchRepeats::Take();
  note(1);
  note(1); // Repeats the first.
  note(2);
  resources.flattened_srt[1] = 3;
  note(1); // Repeats it with other table words.
  resources.gpu_srt_words = {{0, 0x1000}};
  note(3);
  resources.flattened_srt[0] = 9; // A word that is left to the GPU.
  note(3);
  next_frame();
  note(3); // Repeats the one of the frame before.
  regs.cs_user_sgpr.value[1] = 5;
  note(3);
  regs.cs_user_sgpr.value[2] = 9; // Not one of its user registers.
  note(3);
  next_frame();
  next_frame();
  note(3); // Two frames later.
  const auto counts = DispatchRepeats::Take();
  const auto &same = counts.repeats[0], &before = counts.repeats[1];
  Require(name, "counts",
          counts.dispatches == 10 && counts.prepared == 0 && same.same == 4 && same.unchanged == 3 &&
              same.special == 2 && same.unread == 4 && same.held == 0 && before.same == 1 &&
              before.unchanged == 1 && before.special == 1 && before.unread == 1,
          "repeated dispatches were counted wrong");
}

// Both, also with the GPU thread checking what the others found.
void CheckRuns(VulkanHarness &vulkan) {
  CheckDispatchRepeats();
  CheckBdaTouchingBuffers(vulkan);
  const auto reads = g_worker_reads, dispatches = g_dispatch_runs, looks = g_look_ahead;
  CheckDrawRuns(vulkan);
  CheckDispatchRuns(vulkan);
  CheckDispatchRuns(vulkan, true);
  CheckRunsWithHostWords(vulkan);
  CheckReadbackRuns(vulkan);
  if (reads == 1 && dispatches == 1) {
    g_worker_reads = g_dispatch_runs = 2;
    if (looks == 1) g_look_ahead = 2;
    CheckDrawRuns(vulkan);
    CheckDispatchRuns(vulkan);
    CheckDispatchRuns(vulkan, true);
    CheckRunsWithHostWords(vulkan);
    CheckReadbackRuns(vulkan);
    g_worker_reads = g_dispatch_runs = 1;
    g_look_ahead = looks;
  }
}
