#ifndef _NBL_EXAMPLES_TESTS_37_SAMPLING_DISCRETE_SAMPLER_BENCHMARK_INCLUDED_
#define _NBL_EXAMPLES_TESTS_37_SAMPLING_DISCRETE_SAMPLER_BENCHMARK_INCLUDED_

#include <nabla.h>
#include "nbl/examples/examples.hpp"
#include <nbl/builtin/hlsl/sampling/alias_table_builder.h>
#include <nbl/builtin/hlsl/sampling/cumulative_probability_builder.h>
#include "app_resources/common/discrete_sampler_bench.hlsl" // sets NBL_LIGHTCUT_TREE_ARITY, must precede the library
#include <nbl/builtin/hlsl/sampling/stochastic_lightcut_tree.hlsl>
#include <nbl/builtin/hlsl/morton.hlsl>
#include "nbl/examples/Benchmark/IBenchmark.h"
#include "nbl/examples/Benchmark/GPUBenchmarkHelper.h"

#include <random>
#include <execution>

using namespace nbl;

class CDiscreteSamplerBenchmark : public GPUBenchmark
{
   public:
   // Declared up-front because it's used as the index domain for m_pipelineIdx[]
   // (a member-array bound needs the type complete in declaration order).
   enum class SamplerKind : uint32_t
   {
      AliasPackedA = 0,
      AliasPackedB,
      CumProbCompare,
      CumProbYolo,
      CumProbEytzinger,
      LightcutTree4,
      LightcutTree8,
      Count
   };

   struct SetupData
   {
      core::smart_refctd_ptr<IAssetManager> assetMgr;
      // Each pipeline is independent; main.cpp can pick precompiled or runtime per
      // pipeline by passing ShaderVariant::Precompiled(get_spirv_key<...>()) or
      // ShaderVariant::FromSource(path, defines) respectively.
      GPUBenchmarkHelper::ShaderVariant packedAliasAVariant;
      GPUBenchmarkHelper::ShaderVariant packedAliasBVariant;
      GPUBenchmarkHelper::ShaderVariant cumProbVariant;
      GPUBenchmarkHelper::ShaderVariant cumProbYoloVariant;
      GPUBenchmarkHelper::ShaderVariant cumProbEytzingerVariant;
      GPUBenchmarkHelper::ShaderVariant lightcutTree4Variant;
      GPUBenchmarkHelper::ShaderVariant lightcutTree8Variant;
      hlsl::uint32_t3                   dispatchGroupCount;
      uint64_t                          targetBudgetMs = 1; // wall-clock budget per sweep row
      // N values the sweep cycles through. Dispatch count per row is auto-sized
      // by runTimedBudgeted to hit the budget.
      std::span<const uint32_t> sweepNs;
   };

   // Shape is derivable from SetupData; expose it so the caller can use it
   // both to configure the bench and to build the matching RunContext for the
   // span that runs this bench
   static WorkloadShape shapeFor(const SetupData& data)
   {
      const uint32_t totalThreads       = data.dispatchGroupCount.x * data.dispatchGroupCount.y * data.dispatchGroupCount.z * WORKGROUP_SIZE;
      const uint64_t samplesPerDispatch = uint64_t(totalThreads) * uint64_t(BENCH_ITERS);
      return {
         .workgroupSize      = {WORKGROUP_SIZE, 1u, 1u},
         .dispatchGroupCount = data.dispatchGroupCount,
         .samplesPerDispatch = samplesPerDispatch,
      };
   }

   CDiscreteSamplerBenchmark(Aggregator& aggregator, const SetupData& data)
      : GPUBenchmark(aggregator, GPUBenchmark::SetupData{
                                    .name             = {}, // per-row names synthesized at run time
                                    .warmupDispatches = 0,
                                    .shape            = shapeFor(data),
                                    .targetBudgetMs   = data.targetBudgetMs,
                                 })
   {
      const uint32_t totalThreads = data.dispatchGroupCount.x * data.dispatchGroupCount.y * data.dispatchGroupCount.z * WORKGROUP_SIZE;

      m_assetMgr = data.assetMgr;
      m_sweepNs  = data.sweepNs;

      for (const uint32_t N : m_sweepNs)
      {
         const std::string nStr = std::format("N={}", N);
         for (const auto& v : kSweepVariants)
            registerVariant({nStr, v.family, v.leaf});
      }

      // Shared output buffer (size only depends on thread count). GPU writes via BDA and
      // nothing reads it on the CPU.
      m_outputBuf = createBdaOutputBuffer(totalThreads * sizeof(uint32_t)).buf;      // Pipelines (N-independent; only push constants change per run). Indices
      // into m_pipelines (GPUBenchmarkHelper) are stored in the same order as SamplerKind
      // so the sweep's variant table can index by enum directly.
      m_pipelineIdx[static_cast<size_t>(SamplerKind::AliasPackedA)]     = createPipeline(data.packedAliasAVariant, m_assetMgr, sizeof(PackedAliasABPushConstants), "alias-packed-A");
      m_pipelineIdx[static_cast<size_t>(SamplerKind::AliasPackedB)]     = createPipeline(data.packedAliasBVariant, m_assetMgr, sizeof(PackedAliasABPushConstants), "alias-packed-B");
      m_pipelineIdx[static_cast<size_t>(SamplerKind::CumProbCompare)]   = createPipeline(data.cumProbVariant, m_assetMgr, sizeof(CumProbPushConstants), "cumprob-comparator");
      m_pipelineIdx[static_cast<size_t>(SamplerKind::CumProbYolo)]      = createPipeline(data.cumProbYoloVariant, m_assetMgr, sizeof(CumProbPushConstants), "cumprob-yolo");
      m_pipelineIdx[static_cast<size_t>(SamplerKind::CumProbEytzinger)] = createPipeline(data.cumProbEytzingerVariant, m_assetMgr, sizeof(CumProbPushConstants), "cumprob-eytzinger");      m_pipelineIdx[static_cast<size_t>(SamplerKind::LightcutTree4)]    = createPipeline(data.lightcutTree4Variant, m_assetMgr, sizeof(LightcutTreePushConstants), "lightcut-tree-4ary");
      m_pipelineIdx[static_cast<size_t>(SamplerKind::LightcutTree8)]    = createPipeline(data.lightcutTree8Variant, m_assetMgr, sizeof(LightcutTreePushConstants), "lightcut-tree-8ary");   }

   // Rows are synthesized per (N, variant), not a single named entry, so
   // each row checks cli.focusVariants individually. The aggregator's silent
   // flag selects which half (focused / unfocused) we contribute to.
   void run() override
   {
      const bool focusedPhase = isFocusPhase();
      // Warmup is small and fixed; budgeted measurement auto-sizes the
      // measured-dispatch count to hit getTargetBudgetMs().
      constexpr uint32_t kWarmupDispatches = 64;

      for (const uint32_t N : m_sweepNs)
      {
         const std::string nStr = std::format("N={}", N);
         // only build the tables of rows that will actually run, the large-N trees cost GBs of host memory
         bool runs[size_t(SamplerKind::Count)] = {};
         bool any = false;
         for (const auto& [family, leaf, kind] : kSweepVariants)
         {
            const core::vector<core::string> name    = {nStr, family, leaf};
            const bool                       inFocus = isFocused(name);
            runs[size_t(kind)] = (focusedPhase ? inFocus : (!inFocus && !isFocusOnly())) && m_pipelineIdx[size_t(kind)] != InvalidPipelineIndex;
            any |= runs[size_t(kind)];
         }
         if (!any)
            continue;
         buildAndUpload(N, runs);
         for (const auto& [family, leaf, kind] : kSweepVariants)
            if (runs[size_t(kind)])
               runSingle(N, {nStr, family, leaf}, kind, kWarmupDispatches);
         releaseTables();
      }
   }

   private:
   // (family, leaf, kind) for every variant the sweep runs.
   struct SweepVariant
   {
      const char* family; // e.g. "AliasTable"
      const char* leaf;   // e.g. "packed A, 4 B"
      SamplerKind kind;
   };
   static constexpr SweepVariant kSweepVariants[] = {
      {"AliasTable", "packed A, 4 B", SamplerKind::AliasPackedA},
      {"AliasTable", "packed B, 8 B", SamplerKind::AliasPackedB},
      {"CumulativeProbability", "comparator", SamplerKind::CumProbCompare},
      {"CumulativeProbability", "YOLO", SamplerKind::CumProbYolo},
      {"CumulativeProbability", "Eytzinger", SamplerKind::CumProbEytzinger},      {"StochasticLightcutTree", "4-ary heap, unpacked BDA", SamplerKind::LightcutTree4},
      {"StochasticLightcutTree", "8-ary heap, unpacked BDA", SamplerKind::LightcutTree8},
   };

   // one packed tree per benched arity, over the same leaves
   struct LightcutTreeData
   {
      core::smart_refctd_ptr<IGPUBuffer> nodes;
      uint32_t                           firstLeafIdx = 0;
   };

   void buildAndUpload(const uint32_t N, const bool (&runs)[size_t(SamplerKind::Count)])
   {
      m_currentN = N;

      std::vector<float>                    weights(N);
      std::mt19937                          rng(42u + N);
      std::uniform_real_distribution<float> dist(0.001f, 100.0f);
      for (uint32_t i = 0; i < N; i++)
         weights[i] = dist(rng);

      if (runs[size_t(SamplerKind::AliasPackedA)] || runs[size_t(SamplerKind::AliasPackedB)])
      {
         // Build the alias table SoA, then pack it for variants A and B.
         std::vector<float>    aliasProb;
         std::vector<uint32_t> aliasIdx;
         std::vector<float>    aliasPdf;
         m_aliasTableN = sampling::AliasTableBuilder<float>::build({weights}, aliasProb, aliasIdx, aliasPdf);

         constexpr uint32_t                              kPackedLog2N = 26u;
         std::vector<uint32_t>                           packedA(m_aliasTableN);
         std::vector<sampling::PackedAliasEntryB<float>> packedB(m_aliasTableN);
         sampling::AliasTableBuilder<float>::packA<kPackedLog2N>({aliasProb}, {aliasIdx}, packedA.data(), {aliasPdf});
         sampling::AliasTableBuilder<float>::packB<kPackedLog2N>({aliasProb}, {aliasIdx}, {aliasPdf}, packedB.data());

         m_aliasPdfBuf     = createBdaBuffer(aliasPdf.data(), m_aliasTableN * sizeof(float));
         m_packedAliasABuf = createBdaBuffer(packedA.data(), m_aliasTableN * sizeof(uint32_t));
         m_packedAliasBBuf = createBdaBuffer(packedB.data(), m_aliasTableN * sizeof(sampling::PackedAliasEntryB<float>));
      }

      if (runs[size_t(SamplerKind::CumProbCompare)] || runs[size_t(SamplerKind::CumProbYolo)])
      {
         // Cumulative probability (N-1 entries, last bucket implicitly 1.0)
         std::vector<float> cumProb(N - 1u);
         sampling::computeNormalizedCumulativeHistogram({weights}, cumProb.data());
         m_cumProbBuf = createBdaBuffer(cumProb.data(), (N - 1u) * sizeof(float));
      }

      if (runs[size_t(SamplerKind::CumProbEytzinger)])
      {
         // Eytzinger level-order split keys: P entries where P = nextPot(N)
         const uint32_t     eytzingerTreeSize = sampling::eytzingerLeafCount(N);
         std::vector<float> cumProbEytzinger(eytzingerTreeSize);
         sampling::buildEytzinger({weights}, cumProbEytzinger.data());
         m_cumProbEytzingerBuf = createBdaBuffer(cumProbEytzinger.data(), eytzingerTreeSize * sizeof(float));
      }

      // Powers reuse the alias table's weights so the same N gives comparable signal scale.
      m_lightcutNumLeaves = N;
      if (runs[size_t(SamplerKind::LightcutTree4)] || runs[size_t(SamplerKind::LightcutTree8)])
      {
         const core::vector<SLightcutLeaf> leaves = makeSortedLeaves(N, weights);
         if (runs[size_t(SamplerKind::LightcutTree4)])
            m_lightcutTree4 = buildLightcutTree<4u>(leaves);
         if (runs[size_t(SamplerKind::LightcutTree8)])
            m_lightcutTree8 = buildLightcutTree<8u>(leaves);
      }
   }

   struct SLightcutLeaf
   {
      uint32_t code;
      uint32_t id;
      float    c[3];
      float    power;
   };

   // same Morton leaf order as ex40, or every interior bbox spans the whole cube
   static core::vector<SLightcutLeaf> makeSortedLeaves(const uint32_t N, const std::vector<float>& powers)
   {
      std::mt19937                          rng(0xC0FFEEu + N);
      std::uniform_real_distribution<float> posDist(-1.0f, 1.0f);
      core::vector<SLightcutLeaf>           leaves(N);
      const auto q = [](const float x) { return uint16_t(std::clamp((x + 1.f) * 512.f, 0.f, 1023.f)); };
      for (uint32_t i = 0; i < N; ++i)
      {
         SLightcutLeaf& l = leaves[i];
         l.c[0] = posDist(rng); l.c[1] = posDist(rng); l.c[2] = posDist(rng);
         l.power = powers[i];
         l.id    = i;
         l.code  = hlsl::morton::code<false, 10, 3>::create(hlsl::uint16_t3(q(l.c[0]), q(l.c[1]), q(l.c[2]))).value;
      }
      std::sort(std::execution::par_unseq, leaves.begin(), leaves.end(), [](const SLightcutLeaf& a, const SLightcutLeaf& b) { return a.code != b.code ? a.code < b.code : a.id < b.id; });
      return leaves;
   }

   void releaseTables()
   {
      m_aliasPdfBuf         = nullptr;
      m_packedAliasABuf     = nullptr;
      m_packedAliasBBuf     = nullptr;
      m_cumProbBuf          = nullptr;
      m_cumProbEytzingerBuf = nullptr;
      m_lightcutTree4       = {};
      m_lightcutTree8       = {};
   }

   // Pad to the next power of the arity; min 1.
   template<uint32_t Arity>
   static uint32_t nextPowerOfArity(uint32_t n)
   {
      if (n <= 1) return 1;
      const uint32_t log2Arity = std::countr_zero(Arity);
      uint32_t p = std::bit_ceil(n);
      while ((std::countr_zero(p) % log2Arity) != 0u)
         p <<= 1u;
      return p;
   }

   // Build a CWBVH-N packed light-cut tree. Two phases:
   //  1) bottom-up bbox-union + power-sum into a temporary decoded heap;
   //  2) per-wide-node, quantise the children's bboxes / powers into a packed
   //     record and emit. Mirrors ex40's CLightTree.cpp builder.
   template<uint32_t Arity>
   LightcutTreeData buildLightcutTree(const core::vector<SLightcutLeaf>& leaves)
   {
      // CWBVH-N packed wide nodes filled via the library pack helpers, so the bench runs the exact
      // encode/decode the renderer ships. No leaf records: leaf index == emitter id, same as ex40.
      using wide_node_t = nbl::hlsl::sampling::LightcutTreePackedWideNode<Arity>;
      static_assert(sizeof(wide_node_t) == 16u + 16u * wide_node_t::ChildTaps, "Wide-node record must be 16 B + one uint4 per 4 children");

      const uint32_t N               = uint32_t(leaves.size());
      const uint32_t numLeavesPadded = nextPowerOfArity<Arity>(N);
      const uint32_t numNodes        = (numLeavesPadded - 1u) / (Arity - 1u);
      // Real leaves are a prefix, so only the deepest level's first ceil(N/Arity) parents need storing.
      const uint32_t numNodesStored = numNodes == 0u ? 0u : numNodes - numLeavesPadded / Arity + (N + Arity - 1u) / Arity;

      struct Decoded { float mn[3]; float mx[3]; float power; };
      std::vector<Decoded> internals(numNodesStored);
      constexpr float kHalfExt = 0.025f;
      const auto node = [&](const uint32_t h) -> Decoded
      {
         if (h < numNodesStored)
            return internals[h];
         if (h >= numNodes && h - numNodes < N)
         {
            const SLightcutLeaf& l = leaves[h - numNodes];
            return Decoded{{l.c[0] - kHalfExt, l.c[1] - kHalfExt, l.c[2] - kHalfExt}, {l.c[0] + kHalfExt, l.c[1] + kHalfExt, l.c[2] + kHalfExt}, l.power};
         }
         return Decoded{};
      };

      // Bottom-up merge: each internal node is the bbox-union + power-sum of its children.
      for (int32_t W = int32_t(numNodesStored) - 1; W >= 0; --W)
      {
         Decoded& p = internals[uint32_t(W)];
         p.mn[0] = p.mn[1] = p.mn[2] = +std::numeric_limits<float>::infinity();
         p.mx[0] = p.mx[1] = p.mx[2] = -std::numeric_limits<float>::infinity();
         p.power = 0.f;
         for (uint32_t s = 0; s < Arity; ++s)
         {
            const Decoded c = node(Arity * uint32_t(W) + 1u + s);
            if (!(c.power > 0.f)) continue;
            for (uint32_t a = 0; a < 3; ++a)
            {
               p.mn[a] = std::min(p.mn[a], c.mn[a]);
               p.mx[a] = std::max(p.mx[a], c.mx[a]);
            }
            p.power += c.power;
         }
         if (!(p.power > 0.f))
         {
            p.mn[0] = p.mn[1] = p.mn[2] = 0.f;
            p.mx[0] = p.mx[1] = p.mx[2] = 0.f;
         }
      }

      // the leaf mask follows the full heap's numNodes, not the stored prefix
      std::vector<wide_node_t> wideNodes(numNodesStored, wide_node_t{});
      for (uint32_t W = 0; W < numNodesStored; ++W)
      {
         namespace pk = nbl::hlsl::sampling;
         const Decoded& parent = internals[W];
         const hlsl::float32_t3 ext(parent.mx[0] - parent.mn[0], parent.mx[1] - parent.mn[1], parent.mx[2] - parent.mn[2]);
         const hlsl::uint32_t3  expS  = pk::lightcutTreePickBiasedExp(ext);
         const hlsl::float32_t3 scale = pk::lightcutTreeBiasedExpToScale(expS);

         float maxSiblingPower = 0.f;
         for (uint32_t s = 0; s < Arity; ++s)
            maxSiblingPower = std::max(maxSiblingPower, node(Arity * W + 1u + s).power);
         const float maxSiblingPowerSafe = maxSiblingPower > 0.f ? maxSiblingPower : 1.f;
         uint32_t    childLeafMask       = 0u;
         // padded to whole uint4 taps, the slots past Arity stay zero
         uint32_t     childPacked[4u * wide_node_t::ChildTaps] = {};
         for (uint32_t s = 0; s < Arity; ++s)
         {
            const uint32_t childHeap = Arity * W + 1u + s;
            if (childHeap >= numNodes)
               childLeafMask |= (1u << s);
            const Decoded  ch = node(childHeap);
            const hlsl::float32_t3 loRel(ch.mn[0] - parent.mn[0], ch.mn[1] - parent.mn[1], ch.mn[2] - parent.mn[2]);
            const hlsl::float32_t3 hiRel(ch.mx[0] - parent.mn[0], ch.mx[1] - parent.mn[1], ch.mx[2] - parent.mn[2]);
            childPacked[s] = pk::lightcutTreePackChild(loRel, hiRel, scale, ch.power, maxSiblingPowerSafe);
         }

         wide_node_t& wn = wideNodes[W];
         wn.origin     = hlsl::float32_t3(parent.mn[0], parent.mn[1], parent.mn[2]);
         wn.expMask    = pk::lightcutTreePackExpMask(expS, childLeafMask);
         for (uint32_t q = 0; q < wide_node_t::ChildTaps; ++q)
            wn.childPacked[q] = hlsl::uint32_t4(childPacked[4u * q], childPacked[4u * q + 1u], childPacked[4u * q + 2u], childPacked[4u * q + 3u]);
      }

      LightcutTreeData tree;
      tree.nodes        = createBdaBuffer(wideNodes.data(), wideNodes.size() * sizeof(wide_node_t));
      tree.firstLeafIdx = numNodes;
      return tree;
   }

   void runSingle(uint32_t N, core::vector<core::string> name, SamplerKind kind, uint32_t warmupIterations)
   {
      // Pipeline + push constants are bound *once* in bindOnce, the inner loop is just
      // dispatch(...). Putting binds inside dispatchOne would inflate ps/sample on the
      // tighter samplers.
      const PipelineEntry* pe = getPipelineEntry(m_pipelineIdx[size_t(kind)], joinName(name));
      if (!pe)
         return;

      const DispatchFn bindOnce = [&](IGPUCommandBuffer* cb)
         {
            if (kind == SamplerKind::AliasPackedA || kind == SamplerKind::AliasPackedB)
            {
               PackedAliasABPushConstants pc = {};
               pc.entriesAddress             = (kind == SamplerKind::AliasPackedA ? m_packedAliasABuf : m_packedAliasBBuf)->getDeviceAddress();
               pc.pdfAddress                 = m_aliasPdfBuf->getDeviceAddress();
               pc.outputAddress              = m_outputBuf->getDeviceAddress();
               pc.tableSize                  = m_aliasTableN;
               defaultBindAndPush(cb, *pe, pc);
            }
            else if (kind == SamplerKind::LightcutTree4 || kind == SamplerKind::LightcutTree8)
            {
               const LightcutTreeData&   tree = kind == SamplerKind::LightcutTree4 ? m_lightcutTree4 : m_lightcutTree8;
               LightcutTreePushConstants pc   = {};
               pc.nodesAddress                = tree.nodes->getDeviceAddress();
               pc.outputAddress               = m_outputBuf->getDeviceAddress();
               pc.firstLeafIdx                = tree.firstLeafIdx;
               pc.numLeaves                 = m_lightcutNumLeaves;
               defaultBindAndPush(cb, *pe, pc);
            }
            else
            {
               CumProbPushConstants pc  = {};
               const auto&          buf = (kind == SamplerKind::CumProbEytzinger) ? m_cumProbEytzingerBuf : m_cumProbBuf;
               pc.cumProbAddress        = buf->getDeviceAddress();
               pc.outputAddress         = m_outputBuf->getDeviceAddress();
               pc.tableSize             = N;
               defaultBindAndPush(cb, *pe, pc);
            }
         };
      const DispatchFn dispatchOne = [this](IGPUCommandBuffer* cb) { defaultDispatch(cb); };

      const TimingResult timingResult = runTimedBudgeted(warmupIterations, getTargetBudgetMs(), bindOnce, dispatchOne, std::max(samplesForCurrentRow(), DiscreteBenchWindowsPerRow));

      // table bytes for the row, same buffers the push constants point at
      uint64_t tableBytes = 0;
      if (kind == SamplerKind::AliasPackedA)
         tableBytes = m_packedAliasABuf->getSize() + m_aliasPdfBuf->getSize();
      else if (kind == SamplerKind::AliasPackedB)
         tableBytes = m_packedAliasBBuf->getSize() + m_aliasPdfBuf->getSize();
      else if (kind == SamplerKind::LightcutTree4)
         tableBytes = m_lightcutTree4.nodes->getSize();
      else if (kind == SamplerKind::LightcutTree8)
         tableBytes = m_lightcutTree8.nodes->getSize();
      else if (kind == SamplerKind::CumProbEytzinger)
         tableBytes = m_cumProbEytzingerBuf->getSize();
      else
         tableBytes = m_cumProbBuf->getSize();

      record(std::move(name), timingResult, pe->stats, tableBytes);
   }

   core::smart_refctd_ptr<IAssetManager> m_assetMgr;

   // Indices into m_pipelines (GPUBenchmarkHelper), indexed by SamplerKind.
   uint32_t m_pipelineIdx[size_t(SamplerKind::Count)] = {};

   // Per-N data buffers (rebuilt each sweep step). pdf[] is shared between A and B.
   core::smart_refctd_ptr<IGPUBuffer> m_aliasPdfBuf;
   core::smart_refctd_ptr<IGPUBuffer> m_packedAliasABuf;
   core::smart_refctd_ptr<IGPUBuffer> m_packedAliasBBuf;
   core::smart_refctd_ptr<IGPUBuffer> m_cumProbBuf;
   core::smart_refctd_ptr<IGPUBuffer> m_cumProbEytzingerBuf;

   LightcutTreeData m_lightcutTree4;
   LightcutTreeData m_lightcutTree8;
   uint32_t         m_lightcutNumLeaves = 0;

   // Shared
   core::smart_refctd_ptr<IGPUBuffer> m_outputBuf;
   uint32_t                           m_currentN    = 0;
   uint32_t                           m_aliasTableN = 0;
   std::span<const uint32_t>          m_sweepNs;
};

#endif
