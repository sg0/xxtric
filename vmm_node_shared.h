// vmm_node_shared.h — header-only
//
// NodeSharedBuffer: one contiguous CUDA VMM virtual range per PROCESS that
// maps the physical memory of ALL GPUs of a node, when the node runs SEVERAL
// MPI processes (e.g. one per NIC). Each process creates the chunks of its own
// GPUs, exports them as POSIX file descriptors, and passes them to the other
// processes of the node over Unix-domain sockets (SCM_RIGHTS). Every process
// then imports the peers' chunks and maps all of them, in node order, into its
// own range, so any of its GPUs can load/store any node-local chunk directly
// (zero copy over NVLink / PCIe P2P) without CUDA IPC.
//
//   chunk:   0      1    |   2      3      <- node order (local rank, then device)
//   owner:   local rank 0 |  local rank 1
//   memory:  GPU0   GPU1 |  GPU2   GPU3
//   mapped:  in every process of the node (addresses differ per process)
//
// Usage (collective over a node communicator, e.g. MPI_COMM_TYPE_SHARED):
//   vmm::NodeSharedBufferOptions o;
//   o.bytesPerDevice = bytes;          // max over the node is used
//   o.localDevices   = {2, 3};         // chunks THIS process creates
//   vmm::NodeSharedBuffer buf(nodeComm, o);
//   void* p = buf.chunk(i);            // any chunk of the node, valid on o.accessDevices
//
// Handle types:
//   * POSIX file descriptors (default; any VMM-capable GPU on Linux): an fd
//     is only meaningful inside its own process, so the descriptors are passed
//     between the node's processes over Unix-domain sockets (SCM_RIGHTS).
//   * Fabric handles (CU_MEM_HANDLE_TYPE_FABRIC; Hopper-class GPUs and newer,
//     CUDA >= 12.3, IMEX channel available to the job): a 64-byte opaque
//     handle that is exchanged with a plain MPI_Allgather, like a
//     cudaIpcMemHandle_t. Enabled by default when compiled with
//     -DXXTRIC_VMM_FABRIC_HANDLES (or per buffer via options.preferFabric).
//     If any GPU of the node cannot create, export or import fabric handles,
//     all processes of the node fall back to POSIX file descriptors together.
//
// Requirements:
//   * Linux, CUDA driver API (-lcuda), VMM support on every GPU, and
//     POSIX-FD (fallback) or fabric handle support.
//   * All processes of the node see the same GPUs with the same ordinals
//     (do NOT give each rank a different CUDA_VISIBLE_DEVICES).
//   * P2P access between each process's access devices and every GPU that
//     owns a chunk.
//   * Destroy before MPI_Finalize. Physical memory stays alive until every
//     process has unmapped it, so peers may tear down in any order.

#pragma once

#include "vmm_multigpu.h"

#include <cuda.h>
#include <mpi.h>

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace vmm {

// ===========================================================================
// File-descriptor exchange between the processes of a node
// ===========================================================================
namespace fdx {

[[noreturn]] inline void sys_fail(const char* what)
{
  throw std::runtime_error(std::string("NodeSharedBuffer: ") + what + ": " + std::strerror(errno));
}

/// Abstract-namespace address (Linux): no file is created, and the name
/// disappears with the socket. `token` makes it unique per buffer and job.
inline socklen_t make_addr(sockaddr_un& a, unsigned long long token, int who)
{
  std::memset(&a, 0, sizeof a);
  a.sun_family = AF_UNIX;
  char name[80];
  const int n = std::snprintf(name, sizeof name, "xxtric-vmm-%016llx-%d", token, who);
  a.sun_path[0] = '\0';
  std::memcpy(a.sun_path + 1, name, (size_t)n);
  return (socklen_t)(offsetof(sockaddr_un, sun_path) + 1 + (size_t)n);
}

inline int listen_on(unsigned long long token, int me, int backlog)
{
  const int s = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (s < 0) sys_fail("socket");
  sockaddr_un a;
  const socklen_t len = make_addr(a, token, me);
  if (::bind(s, reinterpret_cast<sockaddr*>(&a), len) != 0) { ::close(s); sys_fail("bind"); }
  if (::listen(s, backlog) != 0) { ::close(s); sys_fail("listen"); }
  return s;
}

/// Send {me, #fds} plus the descriptors themselves to process `to`.
inline void send_fds(unsigned long long token, int to, int me, const std::vector<int>& fds)
{
  const int s = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (s < 0) sys_fail("socket");
  sockaddr_un a;
  const socklen_t len = make_addr(a, token, to);
  for (int tries = 0; ::connect(s, reinterpret_cast<sockaddr*>(&a), len) != 0; ++tries) {
    if ((errno == ECONNREFUSED || errno == ENOENT || errno == EAGAIN || errno == EINTR) &&
        tries < 5000) {
      ::usleep(1000);
      continue;
    }
    ::close(s);
    sys_fail("connect");
  }

  int32_t hdr[2] = {me, (int32_t)fds.size()};
  iovec iov{hdr, sizeof hdr};
  msghdr m{};
  m.msg_iov = &iov;
  m.msg_iovlen = 1;
  std::vector<char> ctrl(CMSG_SPACE(sizeof(int) * std::max<size_t>(fds.size(), 1)), 0);
  if (!fds.empty()) {
    m.msg_control = ctrl.data();
    m.msg_controllen = CMSG_SPACE(sizeof(int) * fds.size());
    cmsghdr* c = CMSG_FIRSTHDR(&m);
    c->cmsg_level = SOL_SOCKET;
    c->cmsg_type = SCM_RIGHTS;
    c->cmsg_len = CMSG_LEN(sizeof(int) * fds.size());
    std::memcpy(CMSG_DATA(c), fds.data(), sizeof(int) * fds.size());
  }
  ssize_t r;
  do r = ::sendmsg(s, &m, MSG_NOSIGNAL); while (r < 0 && errno == EINTR);
  if (r != (ssize_t)sizeof hdr) { ::close(s); sys_fail("sendmsg"); }
  ::close(s);  // the descriptors are already in flight in the peer's queue
}

/// Accept one connection on `lfd` and receive a sender id and its descriptors.
inline void recv_fds(int lfd, int& from, std::vector<int>& fds, int maxfds)
{
  int c;
  do c = ::accept4(lfd, nullptr, nullptr, SOCK_CLOEXEC); while (c < 0 && errno == EINTR);
  if (c < 0) sys_fail("accept");

  int32_t hdr[2] = {-1, -1};
  iovec iov{hdr, sizeof hdr};
  std::vector<char> ctrl(CMSG_SPACE(sizeof(int) * (size_t)std::max(maxfds, 1)), 0);
  msghdr m{};
  m.msg_iov = &iov;
  m.msg_iovlen = 1;
  m.msg_control = ctrl.data();
  m.msg_controllen = ctrl.size();
  ssize_t r;
  do r = ::recvmsg(c, &m, MSG_WAITALL | MSG_CMSG_CLOEXEC); while (r < 0 && errno == EINTR);
  if (r != (ssize_t)sizeof hdr) { ::close(c); sys_fail("recvmsg"); }

  fds.clear();
  for (cmsghdr* cm = CMSG_FIRSTHDR(&m); cm; cm = CMSG_NXTHDR(&m, cm))
    if (cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_RIGHTS) {
      const size_t k = (cm->cmsg_len - CMSG_LEN(0)) / sizeof(int);
      const size_t old = fds.size();
      fds.resize(old + k);
      std::memcpy(fds.data() + old, CMSG_DATA(cm), k * sizeof(int));
    }
  ::close(c);
  if (m.msg_flags & MSG_CTRUNC) {
    for (int fd : fds) ::close(fd);
    throw std::runtime_error("NodeSharedBuffer: descriptor message truncated");
  }
  if ((int)fds.size() != hdr[1]) {
    for (int fd : fds) ::close(fd);
    throw std::runtime_error("NodeSharedBuffer: expected " + std::to_string(hdr[1]) +
                             " descriptors, got " + std::to_string(fds.size()));
  }
  from = hdr[0];
}

/// All-to-all exchange of descriptor lists among the `n` processes of a node.
/// Returns out[p] = the descriptors received from process p (out[me] empty).
/// `barrier()` must be a barrier over the same n processes.
template <class Barrier>
inline std::vector<std::vector<int>> exchange(unsigned long long token, int me, int n,
                                              const std::vector<int>& mine, int maxfds,
                                              Barrier barrier)
{
  std::vector<std::vector<int>> out(n);
  if (n <= 1) return out;
  const int lfd = listen_on(token, me, n);
  try {
    barrier();  // every process is listening
    // connect() completes once queued in the peer's backlog and the 8-byte
    // message is buffered, so all sends finish without waiting for accepts.
    for (int p = 1; p < n; p++) send_fds(token, (me + p) % n, me, mine);
    std::vector<char> seen(n, 0);
    for (int p = 1; p < n; p++) {
      int from = -1;
      std::vector<int> f;
      recv_fds(lfd, from, f, maxfds);
      if (from < 0 || from >= n || from == me || seen[from]) {
        for (int fd : f) ::close(fd);
        throw std::runtime_error("NodeSharedBuffer: unexpected sender " + std::to_string(from));
      }
      seen[from] = 1;
      out[from] = std::move(f);
    }
    barrier();  // nobody connects any more
  } catch (...) {
    ::close(lfd);
    for (auto& v : out) for (int fd : v) ::close(fd);
    throw;
  }
  ::close(lfd);
  return out;
}

}  // namespace fdx

// ===========================================================================
// NodeSharedBuffer
// ===========================================================================

#if defined(XXTRIC_VMM_FABRIC_HANDLES) && (!defined(CUDA_VERSION) || CUDA_VERSION < 12030)
#error "XXTRIC_VMM_FABRIC_HANDLES needs CUDA 12.3 or newer (CU_MEM_HANDLE_TYPE_FABRIC)"
#endif
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12030
#define VMM_NSB_HAVE_FABRIC 1
#else
#define VMM_NSB_HAVE_FABRIC 0
#endif

struct NodeSharedBufferOptions {
  // Bytes per chunk; the maximum over the node is used, rounded up to an
  // allocation granularity valid for every GPU of the node.
  std::size_t bytesPerDevice = 0;
  // CUDA ordinals whose chunks THIS process creates (in chunk order). May be
  // empty for a process that only maps the others' chunks.
  std::vector<int> localDevices;
  // CUDA ordinals of THIS process that get read/write access to the whole
  // range. Empty = localDevices.
  std::vector<int> accessDevices;
  bool useRecommendedGranularity = true;
  // Try fabric handles first (exchanged with MPI_Allgather); fall back to
  // POSIX file descriptors over Unix sockets if the node cannot use them.
#if defined(XXTRIC_VMM_FABRIC_HANDLES)
  bool preferFabric = true;
#else
  bool preferFabric = false;
#endif
};

class NodeSharedBuffer {
public:
  enum class Handle { PosixFd, Fabric };

  // Collective over nodeComm (all processes of one node).
  NodeSharedBuffer(MPI_Comm nodeComm, const NodeSharedBufferOptions& options);
  ~NodeSharedBuffer() { destroy(); }

  NodeSharedBuffer(const NodeSharedBuffer&) = delete;
  NodeSharedBuffer& operator=(const NodeSharedBuffer&) = delete;
  NodeSharedBuffer(NodeSharedBuffer&&) = delete;
  NodeSharedBuffer& operator=(NodeSharedBuffer&&) = delete;

  void* data() const noexcept { return reinterpret_cast<void*>(base_); }
  template <typename T> T* as() const noexcept { return reinterpret_cast<T*>(base_); }
  void* chunk(int i) const;

  int numChunks() const noexcept { return (int)chunkDevice_.size(); }
  std::size_t chunkSize() const noexcept { return chunk_; }
  std::size_t size() const noexcept { return size_; }
  int firstLocalChunk() const noexcept { return first_; }
  int numLocalChunks() const noexcept { return nlocal_; }
  int ownerOf(int i) const { check(i); return chunkOwner_[i]; }    // node-local rank
  int deviceOf(int i) const { check(i); return chunkDevice_[i]; }  // CUDA ordinal

  // Handle type actually used (the same on every process of the node), and,
  // if fabric handles were requested but not used, why.
  Handle handleType() const noexcept { return type_; }
  const char* handleName() const noexcept {
    return type_ == Handle::Fabric ? "fabric (MPI_Allgather)" : "POSIX fd (Unix socket)";
  }
  const std::string& fabricFallbackReason() const noexcept { return fabricWhy_; }

private:
  void build(MPI_Comm comm, const NodeSharedBufferOptions& opt, Handle type);
  void destroy() noexcept;
  void check(int i) const {
    if (i < 0 || i >= numChunks()) throw std::out_of_range("NodeSharedBuffer: chunk index");
  }
  void agree(MPI_Comm comm, bool ok, const std::string& err, const char* stage);

  Handle type_ = Handle::PosixFd;
  std::string fabricWhy_;
  std::vector<int> chunkDevice_, chunkOwner_;
  int first_ = 0, nlocal_ = 0;
  std::vector<CUmemGenericAllocationHandle> handles_;  // per chunk (created or imported)
  std::vector<char> haveHandle_, mapped_;
  std::vector<int> exported_;                          // own exported descriptors (POSIX)
  std::vector<CUdevice> cuDevices_;
  std::vector<CUcontext> contexts_;                    // retained primary contexts
  CUcontext ctx0_ = nullptr;
  CUdeviceptr base_ = 0;
  std::size_t size_ = 0, chunk_ = 0, gran_ = 0;  // gran_: common allocation granularity
};

// ---------------------------------------------------------------------------
namespace nsb_detail {
inline void ck(CUresult r, const char* what) { ::vmm::detail::check(r, what, __FILE__, __LINE__); }

inline CUmemAllocationHandleType cu_type(NodeSharedBuffer::Handle t)
{
#if VMM_NSB_HAVE_FABRIC
  if (t == NodeSharedBuffer::Handle::Fabric) return CU_MEM_HANDLE_TYPE_FABRIC;
#else
  (void)t;
#endif
  return CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
}

inline CUmemAllocationProp prop(int ordinal, NodeSharedBuffer::Handle t)
{
  CUmemAllocationProp p = {};
  p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  p.location.id = ordinal;
  p.requestedHandleTypes = cu_type(t);
  return p;
}
}  // namespace nsb_detail

inline void NodeSharedBuffer::agree(MPI_Comm comm, bool ok, const std::string& err,
                                    const char* stage)
{
  int mine = ok ? 1 : 0, all = 0;
  MPI_Allreduce(&mine, &all, 1, MPI_INT, MPI_LAND, comm);
  if (all) return;
  throw std::runtime_error(std::string("NodeSharedBuffer (") + stage + "): " +
                           (ok ? std::string("failed on another process of this node") : err));
}

inline NodeSharedBuffer::NodeSharedBuffer(MPI_Comm comm, const NodeSharedBufferOptions& opt)
{
  if (opt.preferFabric) {
#if VMM_NSB_HAVE_FABRIC
    // Every failure inside build() is agreed on collectively (agree()), so
    // all processes of the node take the same branch here.
    try {
      build(comm, opt, Handle::Fabric);
      return;
    } catch (const std::exception& e) {
      fabricWhy_ = e.what();
      destroy();
    }
#else
    fabricWhy_ = "built with CUDA < 12.3 (no fabric handles)";
#endif
  }
  try {
    build(comm, opt, Handle::PosixFd);
  } catch (...) {
    destroy();
    throw;
  }
}

inline void NodeSharedBuffer::build(MPI_Comm comm, const NodeSharedBufferOptions& opt, Handle type)
{
  using nsb_detail::ck;
  type_ = type;
  const CUmemAllocationHandleType htype = nsb_detail::cu_type(type);
  int me = 0, n = 1;
  MPI_Comm_rank(comm, &me);
  MPI_Comm_size(comm, &n);

  std::vector<int> access = opt.accessDevices.empty() ? opt.localDevices : opt.accessDevices;
  unsigned long long gran = 1;

  // 1. Validate devices, retain primary contexts, granularity.
  {
    bool ok = true;
    std::string err;
    try {
      if (opt.bytesPerDevice == 0) throw std::invalid_argument("bytesPerDevice must be > 0");
      if (access.empty()) throw std::invalid_argument("no access device in this process");
      ck(cuInit(0), "cuInit");
      std::vector<int> all = opt.localDevices;
      for (int d : access)
        if (std::find(all.begin(), all.end(), d) == all.end()) all.push_back(d);
      for (int d : all) {
        CUdevice dev;
        ck(cuDeviceGet(&dev, d), "cuDeviceGet");
        CUcontext ctx;
        ck(cuDevicePrimaryCtxRetain(&ctx, dev), "cuDevicePrimaryCtxRetain");
        cuDevices_.push_back(dev);
        contexts_.push_back(ctx);
        if (d == access[0]) ctx0_ = ctx;
      }
      for (int d : opt.localDevices) {
        CUdevice dev;
        ck(cuDeviceGet(&dev, d), "cuDeviceGet");
        int v = 0, h = 0;
        ck(cuDeviceGetAttribute(&v, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev),
           "cuDeviceGetAttribute");
        CUdevice_attribute hattr = CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED;
#if VMM_NSB_HAVE_FABRIC
        if (type == Handle::Fabric) hattr = CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED;
#endif
        ck(cuDeviceGetAttribute(&h, hattr, dev), "cuDeviceGetAttribute");
        if (!v) throw std::runtime_error("GPU " + std::to_string(d) + " lacks VMM support");
        if (!h)
          throw std::runtime_error("GPU " + std::to_string(d) + " lacks " +
                                   (type == Handle::Fabric ? "fabric" : "POSIX-FD") +
                                   " handle support");
        CUmemAllocationProp p = nsb_detail::prop(d, type);
        std::size_t g = 0;
        ck(cuMemGetAllocationGranularity(&g, &p,
                                         opt.useRecommendedGranularity
                                             ? CU_MEM_ALLOC_GRANULARITY_RECOMMENDED
                                             : CU_MEM_ALLOC_GRANULARITY_MINIMUM),
           "cuMemGetAllocationGranularity");
        gran = std::lcm(gran, (unsigned long long)g);
      }
    } catch (const std::exception& e) {
      ok = false;
      err = e.what();
    }
    agree(comm, ok, err, "device setup");
  }

  // 2. Node layout: chunk order = (local rank, device order); common size.
  {
    const int nl = (int)opt.localDevices.size();
    std::vector<int> counts(n), displs(n + 1, 0);
    MPI_Allgather(&nl, 1, MPI_INT, counts.data(), 1, MPI_INT, comm);
    for (int r = 0; r < n; r++) displs[r + 1] = displs[r] + counts[r];
    chunkDevice_.resize(displs[n]);
    chunkOwner_.resize(displs[n]);
    MPI_Allgatherv(opt.localDevices.data(), nl, MPI_INT, chunkDevice_.data(), counts.data(),
                   displs.data(), MPI_INT, comm);
    for (int r = 0; r < n; r++)
      for (int i = displs[r]; i < displs[r + 1]; i++) chunkOwner_[i] = r;
    first_ = displs[me];
    nlocal_ = nl;

    std::vector<unsigned long long> grans(n);
    MPI_Allgather(&gran, 1, MPI_UNSIGNED_LONG_LONG, grans.data(), 1, MPI_UNSIGNED_LONG_LONG, comm);
    unsigned long long common = 1;
    for (auto g : grans) common = std::lcm(common, g);
    unsigned long long req = opt.bytesPerDevice, mx = 0;
    MPI_Allreduce(&req, &mx, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, comm);
    gran_ = (std::size_t)common;  // lcm of power-of-two granularities: a power of two
    chunk_ = (std::size_t)(((mx + common - 1) / common) * common);
    size_ = chunk_ * chunkDevice_.size();
    // identical on every process, so these throws are collective
    if (chunkDevice_.empty())
      throw std::runtime_error("NodeSharedBuffer: no process of the node owns a GPU");
    for (size_t a = 0; a < chunkDevice_.size(); a++)
      for (size_t b = a + 1; b < chunkDevice_.size(); b++)
        if (chunkDevice_[a] == chunkDevice_[b])
          throw std::runtime_error("NodeSharedBuffer: GPU " + std::to_string(chunkDevice_[a]) +
                                   " is claimed by two chunks (overlapping GPU sets)");

    handles_.assign(chunkDevice_.size(), 0);
    haveHandle_.assign(chunkDevice_.size(), 0);
    mapped_.assign(chunkDevice_.size(), 0);
  }

  // 3. Reserve the range, create and export this process's chunks.
#if VMM_NSB_HAVE_FABRIC
  std::vector<CUmemFabricHandle> fab(nlocal_);
#endif
  {
    bool ok = true;
    std::string err;
    try {
      detail::ScopedContext guard(ctx0_);
      // alignment must be a power of two (the granularity), NOT the chunk size
      ck(cuMemAddressReserve(&base_, size_, gran_, 0, 0), "cuMemAddressReserve");
      for (int i = 0; i < nlocal_; i++) {
        const int c = first_ + i;
        CUmemAllocationProp p = nsb_detail::prop(chunkDevice_[c], type);
        ck(cuMemCreate(&handles_[c], chunk_, &p, 0), "cuMemCreate");
        haveHandle_[c] = 1;
        if (type == Handle::PosixFd) {
          int fd = -1;
          ck(cuMemExportToShareableHandle(&fd, handles_[c], htype, 0), "cuMemExportToShareableHandle");
          exported_.push_back(fd);
        }
#if VMM_NSB_HAVE_FABRIC
        else {
          ck(cuMemExportToShareableHandle(&fab[i], handles_[c], htype, 0),
             "cuMemExportToShareableHandle(fabric)");
        }
#endif
      }
    } catch (const std::exception& e) {
      ok = false;
      err = e.what();
    }
    agree(comm, ok, err, "allocation/export");
  }

  // 4./5. Exchange handles, import the peers' chunks, map, grant access.
  if (type == Handle::PosixFd) {
    unsigned long long token = 0;
    if (me == 0) {
      std::random_device rd;
      token = ((unsigned long long)rd() << 32) ^ rd() ^ (unsigned long long)::getpid();
    }
    MPI_Bcast(&token, 1, MPI_UNSIGNED_LONG_LONG, 0, comm);
    int maxfds = 0;
    MPI_Allreduce(&nlocal_, &maxfds, 1, MPI_INT, MPI_MAX, comm);
    std::vector<std::vector<int>> got =
        fdx::exchange(token, me, n, exported_, maxfds, [comm] { MPI_Barrier(comm); });

    bool ok = true;
    std::string err;
    try {
      detail::ScopedContext guard(ctx0_);
      for (int r = 0; r < n; r++) {
        if (r == me) continue;
        int c = 0;
        for (int i = 0; i < (int)chunkOwner_.size(); i++)
          if (chunkOwner_[i] == r) {
            if (c >= (int)got[r].size())
              throw std::runtime_error("missing descriptor from local rank " + std::to_string(r));
            const int fd = got[r][c];
            got[r][c++] = -1;
            const CUresult res = cuMemImportFromShareableHandle(
                &handles_[i], reinterpret_cast<void*>(static_cast<uintptr_t>(fd)), htype);
            ::close(fd);  // the imported handle holds its own reference
            ck(res, "cuMemImportFromShareableHandle");
            haveHandle_[i] = 1;
          }
      }
    } catch (const std::exception& e) {
      ok = false;
      err = e.what();
    }
    for (auto& v : got) for (int fd : v) if (fd >= 0) ::close(fd);
    for (int fd : exported_) ::close(fd);  // peers hold their own references now
    exported_.clear();
    agree(comm, ok, err, "import");
  }
#if VMM_NSB_HAVE_FABRIC
  else {
    // A fabric handle is self-contained (like cudaIpcMemHandle_t): plain MPI.
    const int hb = (int)sizeof(CUmemFabricHandle);
    std::vector<int> counts(n), displs(n);
    for (int r = 0; r < n; r++) {
      int c = 0;
      for (int o : chunkOwner_) c += (o == r);
      counts[r] = c * hb;
    }
    for (int r = 0, acc = 0; r < n; r++) { displs[r] = acc; acc += counts[r]; }
    std::vector<CUmemFabricHandle> allfab(chunkDevice_.size());
    MPI_Allgatherv(fab.data(), nlocal_ * hb, MPI_BYTE, allfab.data(), counts.data(),
                   displs.data(), MPI_BYTE, comm);

    bool ok = true;
    std::string err;
    try {
      detail::ScopedContext guard(ctx0_);
      for (int i = 0; i < numChunks(); i++) {
        if (chunkOwner_[i] == me) continue;
        ck(cuMemImportFromShareableHandle(&handles_[i], &allfab[i], htype),
           "cuMemImportFromShareableHandle(fabric)");
        haveHandle_[i] = 1;
      }
    } catch (const std::exception& e) {
      ok = false;
      err = e.what();
    }
    agree(comm, ok, err, "import(fabric)");
  }
#endif

  {
    bool ok = true;
    std::string err;
    try {
      detail::ScopedContext guard(ctx0_);
      for (int i = 0; i < numChunks(); i++) {
        ck(cuMemMap(base_ + (CUdeviceptr)i * chunk_, chunk_, 0, handles_[i], 0), "cuMemMap");
        mapped_[i] = 1;
      }
      for (int i = 0; i < numChunks(); i++) {
        std::vector<CUmemAccessDesc> descs;
        for (int d : access) {
          if (!MultiGpuBuffer::peerAccessible(d, chunkDevice_[i]))
            throw std::runtime_error("GPU " + std::to_string(d) + " cannot access GPU " +
                                     std::to_string(chunkDevice_[i]) + " (no P2P)");
          CUmemAccessDesc a = {};
          a.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
          a.location.id = d;
          a.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
          descs.push_back(a);
        }
        ck(cuMemSetAccess(base_ + (CUdeviceptr)i * chunk_, chunk_, descs.data(), descs.size()),
           "cuMemSetAccess");
      }
    } catch (const std::exception& e) {
      ok = false;
      err = e.what();
    }
    agree(comm, ok, err, "map/access");
  }
}

inline void* NodeSharedBuffer::chunk(int i) const
{
  check(i);
  return reinterpret_cast<void*>(base_ + (CUdeviceptr)i * chunk_);
}

inline void NodeSharedBuffer::destroy() noexcept
{
  bool pushed = false;
  if (ctx0_ && (base_ || !handles_.empty())) pushed = (cuCtxPushCurrent(ctx0_) == CUDA_SUCCESS);
  for (size_t i = 0; i < mapped_.size(); i++)
    if (mapped_[i]) cuMemUnmap(base_ + (CUdeviceptr)i * chunk_, chunk_);
  for (size_t i = 0; i < haveHandle_.size(); i++)
    if (haveHandle_[i]) cuMemRelease(handles_[i]);
  if (base_) cuMemAddressFree(base_, size_);
  if (pushed) {
    CUcontext tmp;
    cuCtxPopCurrent(&tmp);
  }
  for (int fd : exported_) ::close(fd);
  for (CUdevice d : cuDevices_) cuDevicePrimaryCtxRelease(d);
  exported_.clear();
  cuDevices_.clear();
  contexts_.clear();
  chunkDevice_.clear();
  chunkOwner_.clear();
  handles_.clear();
  haveHandle_.clear();
  mapped_.clear();
  first_ = nlocal_ = 0;
  ctx0_ = nullptr;
  base_ = 0;
  size_ = chunk_ = gran_ = 0;
}

}  // namespace vmm
