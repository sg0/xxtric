#pragma once
#ifndef XXTRIC_GPU_VMM_HYBRID_MPI_HPP
#define XXTRIC_GPU_VMM_HYBRID_MPI_HPP

// xxtric-gpu-vmm-hybrid-mpi.hpp
//
// Hybrid MPI + VMM distributed triangle counting: ONE MPI RANK PER GPU (as in
// xxtric-gpu-ipc-mpi.hpp), so each rank gets its own NIC under Cray MPICH's
// NIC policies, but node-local graph data is accessed zero-copy through CUDA
// VMM instead of CUDA IPC:
//
//  * Each rank owns one GPU (device = node-local rank; every rank must see
//    all GPUs of the node) and one contiguous vertex range.
//  * Each rank's CSR lives in one VMM chunk on its GPU, exported as a POSIX
//    file descriptor; the descriptors are exchanged among the node's ranks
//    (vmm::NodeSharedBuffer) and every rank maps ALL chunks of the node into
//    one virtual range of its own. Any rank's GPU reads any node-local
//    adjacency list in place (NVLink / PCIe P2P).
//  * Wedges whose middle vertex v is on the same node are counted locally
//    (no messages, also across ranks of the node). Off-node wedges use the
//    GPU-buffered, GPUDirect-RDMA exchange of xxtric-gpu-vmm-mpi.hpp, now
//    per (GPU -> rank) stream: pairs are generated on the GPU into VMM send
//    slots, moved device-to-device by CUDA-aware MPI, and counted in place.
//
// Node-local handle exchange: POSIX file descriptors over Unix sockets by
// default; with -DXXTRIC_VMM_FABRIC_HANDLES (Hopper-class and newer, CUDA >=
// 12.3, IMEX channel) fabric handles exchanged with MPI_Allgather, falling back
// to POSIX fds on any node that cannot use them (see vmm_node_shared.h).
//
// Launch: #ranks per node == #GPUs per node, ranks of a node consecutive
// (default block placement, e.g. mpiexec --ppn 4 / srun --ntasks-per-node=4),
// all GPUs visible to every rank (no per-rank CUDA_VISIBLE_DEVICES).

// Compile-time options
//   XXTRIC_VMM_NO_ERANGE_FILTER   skip the min/max-neighbour pruning (saves the
//                                 O(2*nv) replicated array, sends more pairs)
//   XXTRIC_VMM_NO_GDR             do not request GPUDirect-RDMA-capable memory
//   XXTRIC_VMM_DECOUPLED_ROUNDS   progress every stream independently instead of
//                                 in global lockstep rounds (see exchange below)
//
// Run-time environment
//   XXTRIC_VMM_COMM_MB            comm buffer budget per GPU in MB, or
//   XXTRIC_VMM_COMM_FRAC          fraction of free GPU memory (default 0.5);

#include <mpi.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "vmm_mpi.h"         // vmm::DistributedBuffer (includes vmm_multigpu.h)
#include "vmm_node_shared.h" // vmm::NodeSharedBuffer (node-wide VMM across ranks)
#include "counting.cuh"  

#ifndef XXTRIC_VMM_TAG_BASE
#define XXTRIC_VMM_TAG_BASE (100)
#endif

/// Node-local rank from the launcher's environment, or -1 if unknown.
inline int vmm_hybrid_env_local_rank()
{
  static const char* vars[] = {"PALS_LOCAL_RANKID",          // Polaris (PALS mpiexec)
                               "SLURM_LOCALID",              // Perlmutter (srun)
                               "OMPI_COMM_WORLD_LOCAL_RANK", // Open MPI
                               "MPI_LOCALRANKID",            // MPICH Hydra
                               "MV2_COMM_WORLD_LOCAL_RANK",  // MVAPICH2
                               "FLUX_TASK_LOCAL_ID"};        // Flux
  for (const char* v : vars)
    if (const char* x = std::getenv(v)) return std::atoi(x);
  return -1;
}

inline int& vmm_hybrid_preselected_device()
{
  static int dev = -1;
  return dev;
}

/// Call BEFORE MPI_Init (main.cpp does for this variant). Selects this rank's
/// GPU (= node-local rank) up front, so the MPI library's GPU support and its
/// GPU-based NIC selection (MPICH_OFI_NIC_POLICY=GPU) initialise on the GPU the
/// rank will actually use. Otherwise every rank initialises on GPU 0, Cray
/// MPICH reports "not using the same device it did during gtl_init", and the
/// GPU policy picks the same NIC for all ranks of a node.
inline void vmm_hybrid_preselect_device()
{
  const int lr = vmm_hybrid_env_local_rank();
  int n = 0;
  if (lr < 0 || cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) return;
  const int dev = lr % n;
  if (cudaSetDevice(dev) == cudaSuccess && cudaFree(0) == cudaSuccess)
    vmm_hybrid_preselected_device() = dev;
}

class TriangleCounting
{
  public:
    explicit TriangleCounting(Graph* g, const GraphElem bufsize = -1)
      : g_(g), comm_(g->get_comm())
    {
      MPI_Comm_size(comm_, &size_);
      MPI_Comm_rank(comm_, &rank_);
      try {
        setup(bufsize);
      } catch (const std::exception& e) {
        std::cerr << "[rank " << rank_ << "] TriangleCounting (VMM) setup failed: "
                  << e.what() << std::endl;
        MPI_Abort(comm_, -99);
      }
    }

    ~TriangleCounting() { clear(); }

    TriangleCounting(const TriangleCounting&) = delete;
    TriangleCounting& operator=(const TriangleCounting&) = delete;

    /// Must be called before MPI_Finalize (main.cpp does).
    void clear()
    {
      if (cleared_) return;
      cleared_ = true;
      for (auto& G : gpus_) {
        cudaSetDevice(G.dev);
        cudaDeviceSynchronize();
        vmm_plan_free(G.plan);
        cudaFree(G.d_count);
        cudaFree(G.d_parts);
        cudaFree(G.d_slots);
        cudaFree(G.d_tab);
        if (G.ev_gen) cudaEventDestroy(G.ev_gen);
        for (auto& ev : G.ev_rcv) if (ev) cudaEventDestroy(ev);
        if (G.s_cmp) cudaStreamDestroy(G.s_cmp);
        if (G.s_gen) cudaStreamDestroy(G.s_gen);
        if (G.s_rcv) cudaStreamDestroy(G.s_rcv);
      }
      gpus_.clear();
      ncsr_.clear();
      outs_.clear();
      ins_.clear();
      comm_buf_.reset();  // frees the VMM comm chunks; MPI_Comm_free inside is collective
      if (d_erange_) { cudaSetDevice(lrank_); cudaFree(d_erange_); d_erange_ = nullptr; }
      csr_.reset();       // unmaps the node's CSR chunks in this process
      if (node_comm_ != MPI_COMM_NULL) {
        int finalized = 0;
        MPI_Finalized(&finalized);
        if (!finalized) MPI_Comm_free(&node_comm_);
        node_comm_ = MPI_COMM_NULL;
      }
    }

    /// Returns the global count on rank 0 (as the original).
    GraphElem count()
    {
      const double t0 = MPI_Wtime();

      // 1. Node-local wedges: all GPUs, concurrently with the exchange below.
      for (int h = 0; h < ngpus_; h++) {
        Gpu& G = gpus_[h];
        CudaCall(cudaSetDevice(G.dev));
        CudaCall(cudaMemsetAsync(G.d_count, 0, sizeof(VmmCount), G.s_cmp));
        CudaCall(cudaStreamSynchronize(G.s_cmp));  // s_rcv also adds into d_count
        vmm_count_intranode(ncsr_[h], gbase_ + h, G.ne, G.d_count, G.s_cmp);
      }

      // 2. Inter-node wedges: GPU-generated pairs, GPU-to-GPU transfers.
      if (comm_buf_ && max_rounds_ > 0)
        exchange_and_count();

      // 3. Gather.
      VmmCount local = 0;
      for (auto& G : gpus_) {
        CudaCall(cudaSetDevice(G.dev));
        CudaCall(cudaDeviceSynchronize());
        VmmCount c = 0;
        CudaCall(cudaMemcpy(&c, G.d_count, sizeof(c), cudaMemcpyDeviceToHost));
        local += c;
      }
      const double t1 = MPI_Wtime();

      unsigned long long ltc = local, ttc = 0;
      MPI_Reduce(&ltc, &ttc, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, comm_);

      double tl = t1 - t0, tmax = 0.0;
      MPI_Reduce(&tl, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, comm_);
      if (rank_ == 0)
        std::cout << "VMM hybrid counting: max per-rank time (secs.): " << tmax
                  << ", rounds (max over nodes): " << global_rounds_
#if defined(XXTRIC_VMM_DECOUPLED_ROUNDS)
                  << ", progression: per stream (decoupled)"
#else
                  << ", progression: lockstep rounds"
#endif
                  << std::endl;

      ntriangles_ = (GraphElem)ttc;
      return ntriangles_;
    }

  private:
    // ------------------------------------------------------------------ types
    struct Gpu
    {
      int dev = -1;
      GraphElem nv = 0, ne = 0;
      cudaStream_t s_cmp = nullptr, s_gen = nullptr, s_rcv = nullptr;
      cudaEvent_t ev_gen = nullptr;
      cudaEvent_t ev_rcv[2] = {nullptr, nullptr};
      VmmCount* d_count = nullptr;
      GraphElem* d_parts = nullptr;
      void* d_tab = nullptr;  // this GPU's copy of the NodeCSR tables
      VmmRemotePlan plan;
      std::vector<GraphElem> dbeg, doff, dtot;  // host copies of the plan's dest table
      VmmSendSlot* d_slots = nullptr;
      int nslots = 0;
      GraphElem max_cap = 0;
      size_t comm_bytes = 0;
    };

    struct OutSlot { int g, dest; GraphElem tot, cap; int nsets, rounds; size_t off; };
    struct InSlot  { int g, src, srcgpu; GraphElem tot, cap; int nsets, rounds; size_t off; };

    static constexpr size_t kAlign = 256;
#if defined(XXTRIC_VMM_NO_GDR)
    static constexpr bool kGDR = false;
#else
    static constexpr bool kGDR = true;
#endif

    static size_t align_up(size_t x) { return (x + kAlign - 1) / kAlign * kAlign; }
    static GraphElem round_len(GraphElem tot, GraphElem cap, int k)
    {
      const GraphElem start = (GraphElem)k * cap;
      return start >= tot ? 0 : std::min(cap, tot - start);
    }
    int tag_of(int srcgpu) const { return XXTRIC_VMM_TAG_BASE + srcgpu; }
    int chunk_of(int h) const { return comm_buf_->firstLocalChunk() + h; }

    // ------------------------------------------------------------------ setup
    void setup(const GraphElem bufsize)
    {
      double t0 = MPI_Wtime();

      // 0. Node topology: one rank per GPU, ranks of a node consecutive.
      MPI_Comm_split_type(comm_, MPI_COMM_TYPE_SHARED, rank_, MPI_INFO_NULL, &node_comm_);
      MPI_Comm_rank(node_comm_, &lrank_);
      MPI_Comm_size(node_comm_, &nlr_);
      {
        int leader = (lrank_ == 0);
        MPI_Allreduce(&leader, &nnodes_, 1, MPI_INT, MPI_SUM, comm_);
        std::vector<int> wr(nlr_);
        MPI_Allgather(&rank_, 1, MPI_INT, wr.data(), 1, MPI_INT, node_comm_);
        int bad = 0;
        for (int i = 0; i < nlr_; i++) bad |= (wr[i] != wr[0] + i);
        int anybad = 0;
        MPI_Allreduce(&bad, &anybad, 1, MPI_INT, MPI_LOR, comm_);
        if (anybad) {
          if (rank_ == 0)
            std::cerr << "*Error*: the ranks of each node must be consecutive in MPI_COMM_WORLD "
                         "(block placement, e.g. mpiexec --ppn <#GPUs> or "
                         "srun --ntasks-per-node=<#GPUs> --distribution=block)." << std::endl;
          MPI_Abort(comm_, -99);
        }
        node_first_ = wr[0];
      }

      // 1. One GPU per rank: device = node-local rank (as xxtric-gpu-ipc-mpi.hpp).
      {
        int gvis = 0;
        CudaCall(cudaGetDeviceCount(&gvis));
        // Every rank must see the SAME GPUs in the same order, or the VMM
        // chunks exchanged on the node would be mapped to the wrong devices.
        std::string ids;
        for (int d = 0; d < gvis; d++) {
          char b[32] = {0};
          if (cudaDeviceGetPCIBusId(b, (int)sizeof b, d) != cudaSuccess) b[0] = '?';
          ids += b;
          ids += ';';
        }
        const unsigned long long hsh = std::hash<std::string>{}(ids);
        unsigned long long h0 = hsh;
        MPI_Bcast(&h0, 1, MPI_UNSIGNED_LONG_LONG, 0, node_comm_);
        int bad = (gvis != nlr_) ? 1 : (hsh != h0 ? 2 : 0), worst = 0;
        MPI_Allreduce(&bad, &worst, 1, MPI_INT, MPI_MAX, comm_);
        if (worst) {
          if (rank_ == 0)
            std::cerr << (worst == 1
                ? "*Error*: #ranks per node must equal #GPUs per node (VMM hybrid version)."
                : "*Error*: ranks of a node see different GPU lists; do not set a per-rank "
                  "CUDA_VISIBLE_DEVICES for the VMM hybrid version.") << std::endl;
          MPI_Abort(comm_, -99);
        }
      }
      if (vmm_hybrid_preselected_device() >= 0 && vmm_hybrid_preselected_device() != lrank_)
        std::cerr << "*Warning* [rank " << rank_ << "]: GPU " << vmm_hybrid_preselected_device()
                  << " was selected before MPI_Init but node-local rank is " << lrank_
                  << "; the launcher's local rank order differs from MPI's." << std::endl;
      ngpus_ = 1;
      devs_.assign(1, lrank_);
      gbase_ = lrank_;  // this rank's GPU index within the node (= its CSR chunk)
      CudaCall(cudaSetDevice(lrank_));
      MPI_Allreduce(&ngpus_, &maxg_, 1, MPI_INT, MPI_MAX, comm_);  // Alltoall stride (= 1)
      gpus_.resize(ngpus_);

      // 2. This rank's CSR in its chunk of the node-wide VMM range
      //    [ ind (nv+1) | lst (ne) ], neighbour ids global.
      const GraphElem lnv = g_->get_lnv(), lne = g_->get_lne();
      const std::vector<GraphElem>& ei = g_->edge_indices_;
      const GraphElem* parts = g_->get_parts();
      const size_t max_elems = (size_t)(lnv + 1 + lne);
      {
        Gpu& G = gpus_[0];
        G.dev = lrank_;
        G.nv  = lnv;
        G.ne  = ei[lnv] - ei[0];
      }
      {
        mem_report("CSR (node-shared, per GPU)", max_elems * sizeof(GraphElem));
        vmm::NodeSharedBufferOptions o;
        o.bytesPerDevice = std::max<size_t>(max_elems, 1) * sizeof(GraphElem);
        o.localDevices   = devs_;
        o.accessDevices  = devs_;
        csr_.emplace(node_comm_, o);  // collective over the node: export/import/map
        if (csr_->numChunks() != nlr_ || csr_->firstLocalChunk() != lrank_)
          throw std::runtime_error("unexpected node-shared CSR layout");
        // Handle type per node (fabric where every GPU of the node allows it).
        int fab = (csr_->handleType() == vmm::NodeSharedBuffer::Handle::Fabric), nfab = 0;
        int lead = (lrank_ == 0) ? fab : 0;
        MPI_Allreduce(&lead, &nfab, 1, MPI_INT, MPI_SUM, comm_);
        if (rank_ == 0) {
          std::cout << "VMM node-shared CSR handles: fabric on " << nfab << " of " << nnodes_
                    << " node(s), POSIX fd over Unix sockets elsewhere" << std::endl;
          if (!fab && !csr_->fabricFallbackReason().empty())
            std::cout << "  (fabric handles not used on node 0: "
                      << csr_->fabricFallbackReason() << ")" << std::endl;
        }
      }
      {
        std::vector<GraphElem> buf(max_elems);
        const GraphElem e0 = ei[0];
        for (GraphElem j = 0; j <= lnv; j++) buf[j] = ei[j] - e0;
        for (GraphElem e = 0; e < lne; e++) buf[lnv + 1 + e] = g_->get_edge(e0 + e).tail_;
        CudaCall(cudaMemcpy(csr_->chunk(lrank_), buf.data(), buf.size() * sizeof(GraphElem),
                            cudaMemcpyHostToDevice));
      }
      MPI_Barrier(node_comm_);  // every chunk of the node is filled before anyone reads it

      // NodeCSR tables over ALL GPUs (= ranks) of the node, with pointers into
      // this process's own mapping. GPU g of the node owns world rank
      // node_first_ + g, i.e. vertices [parts[node_first_+g], parts[node_first_+g+1]).
      {
        const int G = nlr_;
        std::vector<GraphElem> h_vsplit(G + 1);
        std::vector<const GraphElem*> h_ind(G), h_lst(G);
        for (int g = 0; g <= G; g++) h_vsplit[g] = parts[node_first_ + g];
        for (int g = 0; g < G; g++) {
          const GraphElem* base = static_cast<const GraphElem*>(csr_->chunk(g));
          h_ind[g] = base;
          h_lst[g] = base + (h_vsplit[g + 1] - h_vsplit[g]) + 1;
        }
        const size_t b_vs  = (G + 1) * sizeof(GraphElem);
        const size_t b_ptr = G * sizeof(const GraphElem*);
        std::vector<char> tab(b_vs + 2 * b_ptr);
        std::memcpy(tab.data(), h_vsplit.data(), b_vs);
        std::memcpy(tab.data() + b_vs, h_ind.data(), b_ptr);
        std::memcpy(tab.data() + b_vs + b_ptr, h_lst.data(), b_ptr);
        ncsr_.assign(ngpus_, NodeCSR{});
        Gpu& Gp = gpus_[0];
        CudaCall(cudaMalloc(&Gp.d_tab, tab.size()));
        CudaCall(cudaMemcpy(Gp.d_tab, tab.data(), tab.size(), cudaMemcpyHostToDevice));
        char* d = static_cast<char*>(Gp.d_tab);
        ncsr_[0].ngpus  = G;
        ncsr_[0].vsplit = reinterpret_cast<const GraphElem*>(d);
        ncsr_[0].ind    = reinterpret_cast<const GraphElem* const*>(d + b_vs);
        ncsr_[0].lst    = reinterpret_cast<const GraphElem* const*>(d + b_vs + b_ptr);
      }

      // 3. Per-GPU streams, events, counters, partition table.
      for (int h = 0; h < ngpus_; h++) {
        Gpu& G = gpus_[h];
        CudaCall(cudaSetDevice(G.dev));
        CudaCall(cudaStreamCreateWithFlags(&G.s_cmp, cudaStreamNonBlocking));
        CudaCall(cudaStreamCreateWithFlags(&G.s_gen, cudaStreamNonBlocking));
        CudaCall(cudaStreamCreateWithFlags(&G.s_rcv, cudaStreamNonBlocking));
        CudaCall(cudaEventCreateWithFlags(&G.ev_gen, cudaEventDisableTiming));
        CudaCall(cudaEventCreateWithFlags(&G.ev_rcv[0], cudaEventDisableTiming));
        CudaCall(cudaEventCreateWithFlags(&G.ev_rcv[1], cudaEventDisableTiming));
        CudaCall(cudaMalloc(&G.d_count, sizeof(VmmCount)));
        CudaCall(cudaMemset(G.d_count, 0, sizeof(VmmCount)));
        CudaCall(cudaMalloc(&G.d_parts, (size_ + 1) * sizeof(GraphElem)));
        CudaCall(cudaMemcpy(G.d_parts, g_->get_parts(), (size_ + 1) * sizeof(GraphElem),
                           cudaMemcpyHostToDevice));
      }

      if (nnodes_ == 1) {  // everything is node-local
        report_setup(MPI_Wtime() - t0, 0, max_elems * sizeof(GraphElem), 0);
        return;
      }

      // 4. Optional erange (min/max neighbour of every vertex), replicated per
      //    node but striped over the node's GPUs in one VMM range. Built on the
      //    GPUs, reduced across nodes with CUDA-aware MPI (no host copy).
      const GraphElem* d_erange = nullptr;
#if !defined(XXTRIC_VMM_NO_ERANGE_FILTER)
      d_erange = build_erange();
#endif

      // 5. GPU-built remote plans: exact #pairs per (GPU -> rank) stream;
      //    ranks on this node get none (their wedges are counted locally).
      GraphElem pairs_out = 0;
      for (int h = 0; h < ngpus_; h++) {
        Gpu& G = gpus_[h];
        CudaCall(cudaSetDevice(G.dev));
        vmm_plan_remote(ncsr_[h], gbase_ + h, G.ne, G.d_parts, size_, rank_, d_erange, G.plan,
                        G.s_gen);
        G.dbeg.assign(size_ + 1, 0);
        G.doff.assign(size_, 0);
        G.dtot.assign(size_, 0);
        CudaCall(cudaMemcpy(G.dbeg.data(), G.plan.dbeg, (size_ + 1) * sizeof(GraphElem), cudaMemcpyDeviceToHost));
        CudaCall(cudaMemcpy(G.doff.data(), G.plan.doff, size_ * sizeof(GraphElem), cudaMemcpyDeviceToHost));
        CudaCall(cudaMemcpy(G.dtot.data(), G.plan.dtot, size_ * sizeof(GraphElem), cudaMemcpyDeviceToHost));
        pairs_out += G.plan.npairs;
      }

      // 6. Stream totals: sendT[s] = pairs this rank's GPU sends to rank s
      //    (stride maxg_ = 1 GPU per rank).
      std::vector<GraphElem> sendT((size_t)size_ * maxg_, 0), recvT((size_t)size_ * maxg_, 0);
      for (int h = 0; h < ngpus_; h++)
        for (int s = 0; s < size_; s++) sendT[(size_t)s * maxg_ + h] = gpus_[h].dtot[s];
      MPI_Alltoall(sendT.data(), maxg_, MPI_GRAPH_TYPE, recvT.data(), maxg_, MPI_GRAPH_TYPE, comm_);

      // Pairs per message (cap). Must be identical on all ranks: sender and
      // receiver derive message sizes from it independently.
      //
      // The comm chunk of GPU h holds one slot per non-empty stream (outgoing
      // and incoming), each nsets(<=2) x cap pairs x 2 GraphElem. Sizing slots
      // by stream totals (cap = "unlimited") makes the chunk as large as all
      // inter-node wedge pairs of the GPU -- typically many times the edge
      // count -- and every GPU then allocates the MAX over all ranks
      // (DistributedBuffer agrees on one chunk size). So cap is bounded by a
      // per-GPU memory budget:
      //     max_h nslots_h * 2 * cap * 2 * sizeof(GraphElem) <= min_h budget_h
      // budget_h = XXTRIC_VMM_COMM_MB (env) if set, else
      //            XXTRIC_VMM_COMM_FRAC (env, default 0.5) x free memory now.
      std::vector<int> nslots(ngpus_, 0);
      for (int h = 0; h < ngpus_; h++)
        for (int s = 0; s < size_; s++) nslots[h] += (gpus_[h].dtot[s] > 0);
      for (int s = 0; s < size_; s++)
        for (int gp = 0; gp < maxg_; gp++)
          nslots[gp % ngpus_] += (recvT[(size_t)s * maxg_ + gp] > 0);

      unsigned long long budget = comm_budget_bytes();
      int maxslots = *std::max_element(nslots.begin(), nslots.end());
      MPI_Allreduce(MPI_IN_PLACE, &budget, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, comm_);
      MPI_Allreduce(MPI_IN_PLACE, &maxslots, 1, MPI_INT, MPI_MAX, comm_);

      long long capll = (bufsize > 0) ? std::max<long long>(1, (long long)bufsize / 2)
                                      : std::numeric_limits<long long>::max();
      if (maxslots > 0) {
        const unsigned long long per_pair = 2ull * 2ull * sizeof(GraphElem);  // 2 sets x (v,w)
        const unsigned long long slack    = (unsigned long long)maxslots * kAlign;
        const long long mem_cap = budget > slack
            ? (long long)((budget - slack) / ((unsigned long long)maxslots * per_pair)) : 0;
        if (mem_cap < 1024) {
          if (rank_ == 0)
            std::cerr << "*Error*: comm budget " << budget / 1048576.0 << " MB/GPU is too small for "
                      << maxslots << " streams per GPU; raise XXTRIC_VMM_COMM_MB/_FRAC or use more GPUs."
                      << std::endl;
          MPI_Abort(comm_, -99);
        }
        capll = std::min(capll, mem_cap);
      }
      MPI_Allreduce(MPI_IN_PLACE, &capll, 1, MPI_LONG_LONG, MPI_MIN, comm_);
      cap_pairs_ = (GraphElem)std::min<long long>(capll, std::numeric_limits<GraphElem>::max());
      comm_budget_ = budget;
      max_slots_   = maxslots;

      // 7. Lay out each GPU's comm chunk: [out slots | in slots], each slot
      //    = nsets x cap pairs. Double-buffered only if the stream needs >1 round.
      std::vector<size_t> used(ngpus_, 0);
      auto make = [&](GraphElem tot, GraphElem& cap, int& rounds, int& nsets, size_t& off, int h) {
        cap    = std::min(cap_pairs_, tot);
        rounds = (int)((tot + cap - 1) / cap);
        nsets  = rounds > 1 ? 2 : 1;
        off    = used[h];
        used[h] = align_up(used[h] + (size_t)nsets * (size_t)cap * 2 * sizeof(GraphElem));
      };
      for (int h = 0; h < ngpus_; h++)
        for (int s = 0; s < size_; s++) {
          const GraphElem tot = gpus_[h].dtot[s];
          if (tot <= 0) continue;
          OutSlot o{h, s, tot, 0, 0, 0, 0};
          make(tot, o.cap, o.rounds, o.nsets, o.off, h);
          outs_.push_back(o);
        }
      for (int s = 0; s < size_; s++)
        for (int gp = 0; gp < maxg_; gp++) {
          const GraphElem tot = recvT[(size_t)s * maxg_ + gp];
          if (tot <= 0) continue;
          InSlot in{gp % ngpus_, s, gp, tot, 0, 0, 0, 0};  // rail-aligned: GPU gp -> GPU gp mod G
          make(tot, in.cap, in.rounds, in.nsets, in.off, in.g);
          ins_.push_back(in);
        }
      size_t comm_bytes = 1;
      for (int h = 0; h < ngpus_; h++) comm_bytes = std::max(comm_bytes, used[h]);

      // 8. Comm buffers: one RDMA-capable VMM chunk per GPU, all GPUs of all
      //    nodes (vmm::DistributedBuffer; collective, sizes agreed inside).
      {
        mem_report("comm buffer", comm_bytes);
        vmm::DistributedBufferOptions o;
        o.bytesPerDevice        = comm_bytes;
        o.devices               = devs_;
        o.requireFullPeerAccess = true;
        o.gpuDirectRDMA         = kGDR;
        o.requireOneRankPerNode = false;  // one rank per GPU
        comm_buf_ = std::make_unique<vmm::DistributedBuffer>(comm_, o);
      }

      // 9. Device-side send-slot tables (read by the generation kernel).
      max_rounds_ = 0;
      for (const auto& o : outs_) max_rounds_ = std::max(max_rounds_, o.rounds);
      for (const auto& i : ins_)  max_rounds_ = std::max(max_rounds_, i.rounds);
      for (int h = 0; h < ngpus_; h++) {
        Gpu& G = gpus_[h];
        std::vector<VmmSendSlot> slots;
        for (const auto& o : outs_) {
          if (o.g != h) continue;
          VmmSendSlot S;
          S.dbeg = G.dbeg[o.dest];
          S.dend = G.dbeg[o.dest + 1];
          S.doff = G.doff[o.dest];
          S.tot = o.tot;
          S.cap = o.cap;
          S.bufoff = (GraphElem)(o.off / sizeof(GraphElem));
          S.nsets = o.nsets;
          S.dest = o.dest;
          slots.push_back(S);
          G.max_cap = std::max(G.max_cap, o.cap);
        }
        G.nslots = (int)slots.size();
        if (G.nslots) {
          CudaCall(cudaSetDevice(G.dev));
          CudaCall(cudaMalloc(&G.d_slots, slots.size() * sizeof(VmmSendSlot)));
          CudaCall(cudaMemcpy(G.d_slots, slots.data(), slots.size() * sizeof(VmmSendSlot),
                             cudaMemcpyHostToDevice));
        }
      }
      MPI_Allreduce(&max_rounds_, &global_rounds_, 1, MPI_INT, MPI_MAX, comm_);

      report_setup(MPI_Wtime() - t0, pairs_out, max_elems * sizeof(GraphElem),
                   comm_buf_->chunkSize());
    }

    // erange is reduced with MPI across ALL ranks, including the other ranks
    // of this node. Cray MPICH moves on-node GPU buffers with legacy CUDA IPC
    // (cuIpcGetMemHandle), which rejects VMM (cuMemCreate) allocations, so this
    // buffer is a plain cudaMalloc allocation (IPC- and RDMA-capable), not VMM.
    // (The counting exchange only ever messages ranks on OTHER nodes, so its
    // VMM comm buffers never take the on-node IPC path.)
    const GraphElem* build_erange()
    {
      const GraphElem nv = g_->get_nv();
      const size_t total = (size_t)nv * 2;

      mem_report("erange (replicated min/max neighbours, per rank)",
                 std::max<size_t>(total, 1) * sizeof(GraphElem));
      Gpu& G = gpus_[0];
      CudaCall(cudaSetDevice(G.dev));
      CudaCall(cudaMalloc(&d_erange_, std::max<size_t>(total, 1) * sizeof(GraphElem)));
      CudaCall(cudaMemsetAsync(d_erange_, 0, std::max<size_t>(total, 1) * sizeof(GraphElem), G.s_cmp));
      vmm_build_erange(ncsr_[0], gbase_, G.nv, d_erange_, G.s_cmp);
      CudaCall(cudaStreamSynchronize(G.s_cmp));  // MPI is not stream-ordered

      const size_t piece = size_t(1) << 28;  // keep each count well below INT_MAX
      for (size_t x = 0; x < total; x += piece) {
        const int n = (int)std::min(piece, total - x);
        MPI_Allreduce(MPI_IN_PLACE, d_erange_ + x, n, MPI_GRAPH_TYPE, MPI_SUM, comm_);
      }
      return d_erange_;
    }

    /// Smallest free device memory on this node right now (bytes).
    size_t min_free_bytes()
    {
      size_t mn = std::numeric_limits<size_t>::max();
      for (int d : devs_) {
        size_t fr = 0, tot = 0;
        CudaCall(cudaSetDevice(d));
        CudaCall(cudaMemGetInfo(&fr, &tot));
        mn = std::min(mn, fr);
      }
      return mn;
    }

    /// Per-GPU byte budget for the comm chunk (see setup step 6).
    unsigned long long comm_budget_bytes()
    {
      if (const char* mb = std::getenv("XXTRIC_VMM_COMM_MB"))
        return (unsigned long long)std::max(1.0, std::atof(mb)) * 1048576ull;
      double frac = 0.5;
      if (const char* f = std::getenv("XXTRIC_VMM_COMM_FRAC")) frac = std::atof(f);
      frac = std::min(0.95, std::max(0.01, frac));
      return (unsigned long long)(frac * (double)min_free_bytes());
    }

    /// Collective. Prints (rank 0) the per-GPU size about to be allocated,
    /// max over ranks, against the smallest free memory over all GPUs.
    void mem_report(const char* what, size_t bytes)
    {
      unsigned long long b = bytes, bmax = 0;
      unsigned long long fr = min_free_bytes(), frmin = 0;
      MPI_Reduce(&b, &bmax, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, 0, comm_);
      MPI_Reduce(&fr, &frmin, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, 0, comm_);
      if (rank_ == 0)
        std::cout << "VMM alloc [" << what << "]: " << bmax / 1048576.0
                  << " MB per GPU (max over ranks); min free GPU memory "
                  << frmin / 1048576.0 << " MB" << std::endl;
    }

    void sync_all(cudaStream_t Gpu::*s)
    {
      for (auto& G : gpus_) {
        CudaCall(cudaSetDevice(G.dev));
        CudaCall(cudaStreamSynchronize(G.*s));
      }
    }

    void report_setup(double t, GraphElem pairs_out, size_t csr_bytes, size_t comm_bytes)
    {
      double tmax = 0.0;
      unsigned long long p = (unsigned long long)pairs_out, psum = 0, pmax = 0;
      MPI_Reduce(&t, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, comm_);
      MPI_Reduce(&p, &psum, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, comm_);
      MPI_Reduce(&p, &pmax, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, 0, comm_);
      if (rank_ == 0) {
        std::cout << "VMM hybrid setup: " << nnodes_ << " node(s) x " << nlr_
                  << " rank(s)/GPU(s) per node (" << size_ << " ranks), max time (secs.): "
                  << tmax << std::endl;
        std::cout << "VMM CSR chunk/GPU (MB): " << csr_bytes / 1048576.0
                  << ", comm chunk/GPU (MB): " << comm_bytes / 1048576.0 << std::endl;
        std::cout << "Inter-node wedge pairs: total " << psum << ", max per rank " << pmax
                  << ", comm budget/GPU (MB): " << comm_budget_ / 1048576.0
                  << ", max streams/GPU: " << max_slots_
                  << ", pairs per message: "
                  << (cap_pairs_ == std::numeric_limits<GraphElem>::max() ? std::string("unlimited")
                                                                           : std::to_string(cap_pairs_))
                  << std::endl;
      }
    }

    // --------------------------------------------------------------- exchange
    static size_t set_off(size_t off, GraphElem cap, int nsets, int k)
    {
      return off + (size_t)(k % nsets) * (size_t)cap * 2 * sizeof(GraphElem);
    }

#if defined(XXTRIC_VMM_DECOUPLED_ROUNDS)
    //
    // Per-stream progression. Every stream (outgoing: GPU h -> node s,
    // incoming: (node s, GPU g) -> local GPU g mod G) advances through its OWN
    // rounds as soon as its own buffer sets free up; nothing waits for other
    // streams to finish round k. Each set of a slot cycles through:
    //
    //   outgoing:  free -> generating (CUDA event) -> sending (MPI) -> free
    //   incoming:  free -> receiving (MPI) -> counting (CUDA event) -> free
    //
    // With nsets = 2, up to two rounds of a stream are in flight. Rounds of a
    // stream are posted strictly in order on both sides, so MPI's
    // non-overtaking rule matches round k with round k (one (source, tag)
    // pair per stream). Receivers never wait on their own sends, so there is
    // no cyclic dependency. Message sizes and offsets are unchanged.

    struct OutProg
    {
      int slot = 0;           // index of this stream in its GPU's d_slots
      int next_gen = 0;       // next round to generate
      int next_send = 0;      // next round to post (in order)
      int sent = 0;           // rounds whose sends have completed
      int state[2] = {0, 0};  // 0 free, 1 generating, 2 sending
      cudaEvent_t ev[2] = {nullptr, nullptr};
      std::vector<MPI_Request> req[2];
    };

    struct InProg
    {
      int next_post = 0;      // next round to post a receive for (in order)
      int counted = 0;        // rounds whose count kernel has completed
      int state[2] = {0, 0};  // 0 free, 1 receiving, 2 counting
      int round[2] = {-1, -1};
      cudaEvent_t ev[2] = {nullptr, nullptr};
      std::vector<MPI_Request> req[2];
    };

    static bool mpi_done(std::vector<MPI_Request>& r)
    {
      if (r.empty()) return true;
      int flag = 0;
      MPI_Testall((int)r.size(), r.data(), &flag, MPI_STATUSES_IGNORE);
      if (flag) r.clear();
      return flag != 0;
    }

    static bool event_done(int dev, cudaEvent_t ev)
    {
      CudaCall(cudaSetDevice(dev));
      const cudaError_t q = cudaEventQuery(ev);
      if (q == cudaErrorNotReady) {
        (void)cudaGetLastError();  // "not ready" is a status, not an error
        return false;
      }
      if (q != cudaSuccess) {
        std::cerr << "cudaEventQuery failed: " << cudaGetErrorString(q) << std::endl;
        MPI_Abort(MPI_COMM_WORLD, -99);
      }
      return true;
    }

    void exchange_and_count()
    {
      std::vector<OutProg> op(outs_.size());
      std::vector<InProg>  ip(ins_.size());

      // index of each outgoing stream in its GPU's slot table (setup step 9
      // builds d_slots in outs_ order, filtered by GPU)
      {
        std::vector<int> per(ngpus_, 0);
        for (size_t i = 0; i < outs_.size(); i++) op[i].slot = per[outs_[i].g]++;
      }
      for (size_t i = 0; i < outs_.size(); i++) {
        CudaCall(cudaSetDevice(gpus_[outs_[i].g].dev));
        for (int b = 0; b < outs_[i].nsets; b++)
          CudaCall(cudaEventCreateWithFlags(&op[i].ev[b], cudaEventDisableTiming));
      }
      for (size_t i = 0; i < ins_.size(); i++) {
        CudaCall(cudaSetDevice(gpus_[ins_[i].g].dev));
        for (int b = 0; b < ins_[i].nsets; b++)
          CudaCall(cudaEventCreateWithFlags(&ip[i].ev[b], cudaEventDisableTiming));
      }

      size_t out_left = outs_.size(), in_left = ins_.size();
      while (out_left > 0 || in_left > 0) {

        // ---- incoming streams: receive -> count in place -> reuse the set
        for (size_t i = 0; i < ins_.size(); i++) {
          const InSlot& in = ins_[i];
          InProg& P = ip[i];
          if (P.counted == in.rounds) continue;
          Gpu& G = gpus_[in.g];

          for (int b = 0; b < in.nsets; b++) {
            if (P.state[b] == 2 && event_done(G.dev, P.ev[b])) {
              P.state[b] = 0;
              if (++P.counted == in.rounds) --in_left;
            }
            if (P.state[b] == 1 && mpi_done(P.req[b])) {
              const int k = P.round[b];
              CudaCall(cudaSetDevice(G.dev));
              vmm_count_recv(ncsr_[in.g],
                             static_cast<const GraphElem*>(comm_buf_->localPtr(
                                 chunk_of(in.g), set_off(in.off, in.cap, in.nsets, k))),
                             round_len(in.tot, in.cap, k), G.d_count, G.s_rcv);
              CudaCall(cudaEventRecord(P.ev[b], G.s_rcv));
              P.state[b] = 2;
            }
          }
          // keep every free set pre-posted, rounds in order
          while (P.next_post < in.rounds && P.state[P.next_post % in.nsets] == 0) {
            const int k = P.next_post, b = k % in.nsets;
            comm_buf_->irecv(chunk_of(in.g), set_off(in.off, in.cap, in.nsets, k),
                             (size_t)round_len(in.tot, in.cap, k) * 2 * sizeof(GraphElem),
                             in.src, tag_of(in.srcgpu), P.req[b]);
            P.round[b] = k;
            P.state[b] = 1;
            ++P.next_post;
          }
        }

        // ---- outgoing streams: generate -> send -> reuse the set
        for (size_t i = 0; i < outs_.size(); i++) {
          const OutSlot& o = outs_[i];
          OutProg& P = op[i];
          if (P.sent == o.rounds) continue;
          Gpu& G = gpus_[o.g];

          for (int b = 0; b < o.nsets; b++)
            if (P.state[b] == 2 && mpi_done(P.req[b])) {
              P.state[b] = 0;
              if (++P.sent == o.rounds) --out_left;
            }
          // post generated rounds, strictly in round order
          while (P.next_send < P.next_gen) {
            const int k = P.next_send, b = k % o.nsets;
            if (!event_done(G.dev, P.ev[b])) break;
            comm_buf_->isend(chunk_of(o.g), set_off(o.off, o.cap, o.nsets, k),
                             (size_t)round_len(o.tot, o.cap, k) * 2 * sizeof(GraphElem),
                             o.dest, tag_of(o.g), P.req[b]);
            P.state[b] = 2;
            ++P.next_send;
          }
          // generate the next round(s) into free sets
          while (P.next_gen < o.rounds && P.state[P.next_gen % o.nsets] == 0) {
            const int k = P.next_gen, b = k % o.nsets;
            CudaCall(cudaSetDevice(G.dev));
            GraphElem* sbuf = static_cast<GraphElem*>(comm_buf_->localPtr(chunk_of(o.g)));
            vmm_generate_pairs(ncsr_[o.g], gbase_ + o.g, G.plan, G.d_slots + P.slot, 1, o.cap,
                               k, sbuf, G.s_gen);
            CudaCall(cudaEventRecord(P.ev[b], G.s_gen));
            P.state[b] = 1;
            ++P.next_gen;
          }
        }
      }

      for (size_t i = 0; i < outs_.size(); i++)
        for (auto& ev : op[i].ev) if (ev) cudaEventDestroy(ev);
      for (size_t i = 0; i < ins_.size(); i++)
        for (auto& ev : ip[i].ev) if (ev) cudaEventDestroy(ev);
    }

#else  // lockstep rounds (default)
    //
    // Round k of every stream uses set b = k % nsets of its slot. Overlap:
    //   recv kernels of round k  || exchange of round k+1
    //   sends of round k         || generation/exchange of round k+1
    // Reuse of a set at round k+2 waits for the round-k sends (MPI) or the
    // round-k receive kernels (CUDA events).

    void post_recvs(int k, std::vector<MPI_Request>& rreq, std::vector<int>& rslot,
                    std::vector<int>& rleft)
    {
      for (size_t i = 0; i < ins_.size(); i++) {
        const InSlot& in = ins_[i];
        const GraphElem len = round_len(in.tot, in.cap, k);
        if (len <= 0) continue;
        const size_t off = in.off + (size_t)(k % in.nsets) * in.cap * 2 * sizeof(GraphElem);
        const size_t before = rreq.size();
        comm_buf_->irecv(chunk_of(in.g), off, (size_t)len * 2 * sizeof(GraphElem), in.src,
                         tag_of(in.srcgpu), rreq);
        rslot.insert(rslot.end(), rreq.size() - before, (int)i);
        rleft[i] = (int)(rreq.size() - before);
      }
    }

    void post_sends(int k, int h, std::vector<MPI_Request>& sreq)
    {
      for (const OutSlot& o : outs_) {
        if (o.g != h) continue;
        const GraphElem len = round_len(o.tot, o.cap, k);
        if (len <= 0) continue;
        const size_t off = o.off + (size_t)(k % o.nsets) * o.cap * 2 * sizeof(GraphElem);
        comm_buf_->isend(chunk_of(h), off, (size_t)len * 2 * sizeof(GraphElem), o.dest,
                         tag_of(h), sreq);
      }
    }

    void exchange_and_count()
    {
      std::vector<MPI_Request> sreq[2];
      std::vector<MPI_Request> rreq;
      std::vector<int> rslot, rleft(ins_.size(), 0), idx;
      std::vector<char> gen_active(ngpus_, 0);

      for (int k = 0; k < max_rounds_; k++) {
        const int b = k & 1;

        // (a) receive sets of round k-2 consumed?
        if (k >= 2)
          for (auto& G : gpus_) {
            CudaCall(cudaSetDevice(G.dev));
            CudaCall(cudaEventSynchronize(G.ev_rcv[b]));
          }

        // (b) receives first: data lands directly in GPU memory
        rreq.clear(); rslot.clear();
        std::fill(rleft.begin(), rleft.end(), 0);
        post_recvs(k, rreq, rslot, rleft);

        // (c) send sets of round k-2 drained?
        if (!sreq[b].empty()) {
          MPI_Waitall((int)sreq[b].size(), sreq[b].data(), MPI_STATUSES_IGNORE);
          sreq[b].clear();
        }

        // (d) every GPU fills its round-k send buffers (no host buffering)
        for (int h = 0; h < ngpus_; h++) {
          Gpu& G = gpus_[h];
          gen_active[h] = 0;
          if (!G.nslots) continue;
          bool any = false;
          for (const OutSlot& o : outs_)
            if (o.g == h && round_len(o.tot, o.cap, k) > 0) { any = true; break; }
          if (!any) continue;
          CudaCall(cudaSetDevice(G.dev));
          GraphElem* sbuf = static_cast<GraphElem*>(comm_buf_->localPtr(chunk_of(h)));
          vmm_generate_pairs(ncsr_[h], gbase_ + h, G.plan, G.d_slots, G.nslots, G.max_cap, k,
                             sbuf, G.s_gen);
          CudaCall(cudaEventRecord(G.ev_gen, G.s_gen));
          gen_active[h] = 1;
        }

        // (e) post sends as each GPU's buffers complete
        //     [single host post point -> replace with a device-triggered transport]
        for (int h = 0; h < ngpus_; h++) {
          if (!gen_active[h]) continue;
          CudaCall(cudaSetDevice(gpus_[h].dev));
          CudaCall(cudaEventSynchronize(gpus_[h].ev_gen));
          post_sends(k, h, sreq[b]);
        }

        // (f) count each incoming stream on its GPU as soon as it has landed
        int pending = 0;
        for (int c : rleft) pending += (c > 0);
        idx.resize(rreq.size());
        while (pending > 0) {
          int nout = 0;
          MPI_Waitsome((int)rreq.size(), rreq.data(), &nout, idx.data(), MPI_STATUSES_IGNORE);
          if (nout == MPI_UNDEFINED) break;
          for (int t = 0; t < nout; t++) {
            const int i = rslot[idx[t]];
            if (--rleft[i] > 0) continue;
            const InSlot& in = ins_[i];
            Gpu& G = gpus_[in.g];
            const size_t off = in.off + (size_t)(k % in.nsets) * in.cap * 2 * sizeof(GraphElem);
            CudaCall(cudaSetDevice(G.dev));
            vmm_count_recv(ncsr_[in.g], static_cast<const GraphElem*>(comm_buf_->localPtr(chunk_of(in.g), off)),
                           round_len(in.tot, in.cap, k), G.d_count, G.s_rcv);
            --pending;
          }
        }
        for (auto& G : gpus_) {
          CudaCall(cudaSetDevice(G.dev));
          CudaCall(cudaEventRecord(G.ev_rcv[b], G.s_rcv));
        }
      }

      for (auto& s : sreq)
        if (!s.empty()) MPI_Waitall((int)s.size(), s.data(), MPI_STATUSES_IGNORE);
    }
#endif  // XXTRIC_VMM_DECOUPLED_ROUNDS

    // ------------------------------------------------------------------ state
    Graph* g_;
    MPI_Comm comm_;
    int rank_ = 0, size_ = 1;
    bool cleared_ = false;

    std::vector<int> devs_;
    int ngpus_ = 0, maxg_ = 0;
    MPI_Comm node_comm_ = MPI_COMM_NULL;
    int lrank_ = 0, nlr_ = 1, nnodes_ = 1, node_first_ = 0, gbase_ = 0;
    std::vector<Gpu> gpus_;
    std::vector<NodeCSR> ncsr_;  // per GPU: tables in that GPU's memory

    std::optional<vmm::NodeSharedBuffer> csr_;    // node CSR: one chunk per rank/GPU, mapped by all
    GraphElem* d_erange_ = nullptr;               // min/max neighbours (cudaMalloc, see build_erange)
    std::unique_ptr<vmm::DistributedBuffer> comm_buf_;  // send/recv slots, all GPUs, all nodes

    std::vector<OutSlot> outs_;
    std::vector<InSlot> ins_;
    GraphElem cap_pairs_ = std::numeric_limits<GraphElem>::max();
    int max_rounds_ = 0, global_rounds_ = 0, max_slots_ = 0;
    unsigned long long comm_budget_ = 0;
    GraphElem ntriangles_ = 0;
};

#endif
