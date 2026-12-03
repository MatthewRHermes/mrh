/* -*- c++ -*- */

#ifndef DEVICE_CACHE_H
#define DEVICE_CACHE_H

#include <vector>
#include <set>

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

namespace py = pybind11;

#include "../pm/pm.h"
#include "../mathlib/mathlib.h"
#include "device_context.h"

using namespace PM_NS;
using namespace MATHLIB_NS;

// Shared ERI-block and pack/unpack-map cache.
//
// Owns the ERI cache bookkeeping (per block: dfobj addr + block index as key,
// count/update/size/extra/device + the d_eri_cache/d_eri_host device pointers)
// plus the update_dfobj flag. Blocks of a dfobj are evicted when the Python DF
// object is reset or garbage collected (mrh.my_pyscf.gpu.eri_cache). The pack/unpack maps themselves are stored
// per-device in my_device_data::fci (borrowed via ctx.device_data); only the
// fetch/allocate logic lives here. Everything else is borrowed through the
// DeviceContext provided by the Device facade.
//
// It used to live on Device and was reached from subdomains via
// ctx.owner->dd_fetch_eri / dd_fetch_pumap; it is now an owned subdomain
// reachable via ctx.cache->dd_fetch_eri / dd_fetch_pumap.
// The former ctx.owner back-reference no longer exists.
class DeviceCache {

public:

  DeviceCache(DeviceContext & ctx);
  ~DeviceCache();

  void set_update_dfobj_(int _val);
  void get_dfobj_status(size_t addr_dfobj, py::array_t<int> _arg);
  // every block of the given partition cached with matching shape, and no refresh pending
  bool dfobj_cached(size_t addr_dfobj, const std::vector<int> & block_naux, int nao_pair);
  int evict_dfobj(size_t addr_dfobj);

  // process-wide registry of dfobjs whose lifetime Python tracks (mrh.my_pyscf.gpu.eri_cache.track);
  // blocks of an unregistered dfobj are refused, because nothing would evict them when id(dfobj) is reused
  static void register_dfobj(size_t addr_dfobj);
  static void unregister_dfobj(size_t addr_dfobj);

  int * dd_fetch_pumap(my_device_data *, int, int);
  // Packed (naux, nao_pair) block. will_write: the caller overwrites the block on the device
  // (e.g. the impurity Hamiltonian), so its unpacked copy is dropped. Every writer must pass it.
  double * dd_fetch_eri(my_device_data *, double *, int, int, size_t, int, bool will_write = false);
  double * dd_fetch_eri_debug(my_device_data *, double *, int, int, size_t, int);

  // Unpacked (naux, nao, nao) copy of a cached block (get_jk K), kept on the same device and
  // rebuilt only after the packed block changed (host push, refresh, will_write). Requires the
  // _PUMAP_2D_UNPACK map for nao in dd->fci.d_pumap_ptr. nullptr if disabled
  // (LIBGPU_JK_UNPACKED_CACHE=0) or the block is not cached: the caller unpacks into a buffer.
  double * dd_fetch_eri_unpacked(my_device_data *, int naux, int nao, size_t addr_dfobj, int count);

  int update_dfobj; // reset to zero in DeviceJk::pull_get_jk

private:

  DeviceContext & ctx;

  int find_eri(size_t addr_dfobj, int count);
  double * insert_eri(my_device_data *, double *, int, int, size_t, int);

  size_t full_dfobj; // first dfobj cached into an empty cache (full molecule in LAS); not refreshed by update_dfobj
  int num_evicted = 0; // # blocks evicted (statistics)

  static std::set<size_t> registered_dfobj;

  std::vector<size_t> eri_addr; // key, part 1: addr of dfobj (id(dfobj) in Python)
  std::vector<int> eri_block; // key, part 2: block index within dfobj.loop()

  std::vector<int> eri_count; // # times particular cache used
  std::vector<int> eri_update; // # times particular cache updated
  std::vector<int> eri_size; // # size of particular cache

  std::vector<int> eri_extra; // per-block data: {naux, nao_pair}
  std::vector<int> eri_device; // device id holding cache

  std::vector<double *> d_eri_cache; // pointers for device caches
  std::vector<double *> d_eri_unpacked; // unpacked copies (nullptr if none)
  std::vector<int> eri_unpacked_valid; // unpacked copy matches the packed block
  bool unpacked_enabled = true; // LIBGPU_JK_UNPACKED_CACHE (default 1)
  int num_unpack = 0; // # times a block was unpacked into the cache (statistics)
  void drop_unpacked(int id);
  std::vector<double *> d_eri_host; // values on host for checking if update
};

#endif
