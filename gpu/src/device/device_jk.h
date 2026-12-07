/* -*- c++ -*- */

#ifndef DEVICE_JK_H
#define DEVICE_JK_H

#include <vector>
#include <map>
#include <utility>

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

namespace py = pybind11;

#include "../pm/pm.h"
#include "../mathlib/mathlib.h"
#include "device_context.h"

using namespace PM_NS;
using namespace MATHLIB_NS;

// J/K Coulomb + exchange build orchestration.
//
// Owns no PM/MATHLIB/device state; everything is borrowed through the
// DeviceContext provided by the Device facade. Per-device buffers live in
// my_device_data::jk (DeviceJkData); the pinned host staging buffers
// buf_vj/buf_vk for the multi-device pull/reduce live here. The kernel
// launchers declared here are implemented per platform in pm/<platform>/jk.cpp.
class DeviceJk {

public:

  DeviceJk(DeviceContext & ctx);
  ~DeviceJk();

  // orchestration (invoked through the Device facade)
  void init_get_jk(py::array_t<double> _eri1, py::array_t<double> _dmtril,
                   int blksize, int nset, int nao, int naux, int count);
  void get_jk(int naux, int nao, int nset,
              py::array_t<double> _eri1, py::array_t<double> _dmtril, py::list & _dms_list,
              py::array_t<double> _vj, py::array_t<double> _vk,
              int with_k, int count, size_t addr_dfobj, int with_j);
  void pull_get_jk(py::array_t<double> _vj, py::array_t<double> _vk,
                   int nao, int nset, int with_k, int with_j);

  // all DF blocks of a dfobj from the device cache in one call (init + compute per block);
  // returns the # of blocks, or -1 (nothing launched) if the cache cannot supply all of them
  int get_jk_cached(int blksize, int naoaux, int nao, int nset,
                    py::array_t<double> _dmtril, py::list & _dms_list,
                    int with_k, size_t addr_dfobj, int with_j);

  // get_jk_cached device dispatch: true (default) = one OpenMP thread per device launches that
  // device's blocks; false = one host thread launches all devices' blocks in turn (env
  // LIBGPU_JK_THREADS=0, or master LIBGPU_THREADS=0). Results are bitwise identical.
  void set_jk_threads(int val);

  // kernel launchers (implemented in pm/<platform>/jk.cpp)
  void getjk_rho(double *, double *, double *, int, int, int);
  void getjk_vj(double *, double *, double *, int, int, int, int);

private:

  // pointer-level bodies of init_get_jk()/get_jk(), shared with get_jk_cached()
  void init_get_jk_block(int blksize, int nset, int nao, int count);
  void get_jk_block(int naux, int nao, int nset, double * eri1,
                    int with_k, int count, size_t addr_dfobj, int with_j);

  // get_jk_block = prepare_block (host thread only: shared bookkeeping, buffers, ERI cache)
  // + compute_block (kernel launches on the block's device; safe to run concurrently for
  // different devices from different host threads)
  void prepare_block(int naux, int nao, int nset, double * eri1,
                     int with_k, int count, size_t addr_dfobj, int with_j,
                     double * & d_eri, double * & d_eri_unp);
  void compute_block(int naux, int nao, int nset, double * d_eri, double * d_eri_unp,
                     int with_k, int count, int with_j);

  bool jk_threads = true;

  // Input staging: on the first block (count == 0) of a get_jk, dmtril and dms are copied
  // once into pinned host buffers, and async H->D pushes to all participating devices are
  // issued right away (each device's in-order queue runs them before its blocks' kernels).
  // Pushing pageable numpy memory per device and array, or the blocking mgpu_bcast, stalled
  // the host.
  void stage_inputs(double * dmtril, py::list & _dms_list, int nset, int nao, int with_j, int with_k);
  void push_inputs(int ndev, int nset, int nao, int with_j, int with_k);

  // multi-device vj/vk pull, selected at run time by ctx.enable_p2p:
  // *_p2p reduces through peer-accessible device buffers (mgpu_reduce),
  // *_staged stages through the pinned host buffers buf_vj/buf_vk.
  void pull_get_jk_p2p(py::array_t<double>, py::array_t<double>, int, int, int, int);
  void pull_get_jk_staged(py::array_t<double>, py::array_t<double>, int, int, int, int);

  DeviceContext & ctx;

  double * buf_vj, * buf_vk;
  int size_buf_vj, size_buf_vk;

  double * h_dmtril, * h_dms; // pinned staging of the get_jk inputs
  int size_h_dmtril, size_h_dms;
  std::vector<int> pushed; // devices with pushes from h_dmtril/h_dms that may be in flight

  // K input per dm k, set by stage_inputs: dms[k] is either the dense dm (nao, nao) or a factor
  // F (nao, r) with r < nao and D = F.F^T (factorized K); both Fortran order. k_rank[k] = nao
  // means dense. k_off[k] is the offset of input k in h_dms/d_dms, k_size the total.
  std::vector<int> k_rank, k_off;
  int k_size = 0;
  long n_kfact = 0, n_kdense = 0; // # get_jk calls with K, by mode (teardown summary)

  // block-partition summary printed once at teardown (~DeviceJk): per get_jk call the
  // (naux, blksize) partition, accumulated as # calls and the largest nao seen
  void print_block_summary();
  int cur_nblk = 0, cur_naux = 0, cur_blksize = 0, cur_nao = 0;
  struct JkPartition { long calls = 0; int nblk = 0; int nao_max = 0; };
  std::map<std::pair<int,int>, JkPartition> partitions; // key: (naux, blksize)
};

#endif
