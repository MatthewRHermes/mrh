/* -*- c++ -*- */

#include <stdio.h>
#include <stdlib.h>

#include "device.h"

/* ---------------------------------------------------------------------- */

DeviceJk::DeviceJk(DeviceContext & _ctx)
  : ctx(_ctx)
{
  buf_vj = nullptr;
  buf_vk = nullptr;
  size_buf_vj = 0;
  size_buf_vk = 0;

  h_dmtril = nullptr;
  h_dms = nullptr;
  size_h_dmtril = 0;
  size_h_dms = 0;

  // threaded dispatch is the default; LIBGPU_JK_THREADS=0 (or LIBGPU_THREADS=0) selects serial
  jk_threads = libgpu_env_threads("LIBGPU_JK_THREADS");
}

void DeviceJk::set_jk_threads(int val)
{
  jk_threads = (val != 0);
  if(ctx.verbose_level) printf("LIBGPU :: get_jk_cached :: %s device dispatch\n", jk_threads ? "per-thread" : "serial");
}

DeviceJk::~DeviceJk()
{
  print_block_summary();
  
  if(buf_vj) ctx.pm->dev_free_host(buf_vj);
  if(buf_vk) ctx.pm->dev_free_host(buf_vk);
  if(h_dmtril) ctx.pm->dev_free_host(h_dmtril);
  if(h_dms) ctx.pm->dev_free_host(h_dms);
  buf_vj = nullptr;
  buf_vk = nullptr;
  h_dmtril = nullptr;
  h_dms = nullptr;
}

/* ---------------------------------------------------------------------- */

// One line at teardown: the DF block partition used by get_jk (most frequent one), how it spread
// over the devices, and the blockdim that gives one block per device with its work-buffer cost.
// Always printed (if get_jk ran) so the choice of blockdim can be checked for any workload.
void DeviceJk::print_block_summary()
{
  if(partitions.empty()) return;
  
  long calls = 0;
  auto best = partitions.begin();
  for(auto it = partitions.begin(); it != partitions.end(); ++it) {
    calls += it->second.calls;
    if(it->second.calls > best->second.calls) best = it;
  }
  
  const int naux = best->first.first;
  const int blksize = best->first.second;
  const int nblk = best->second.nblk;
  const int nao = best->second.nao_max;
  const int ndev = ctx.num_devices;
  const int per_lo = nblk / ndev;
  const int per_hi = (nblk + ndev - 1) / ndev;
  
  const int blk1 = (naux + ndev - 1) / ndev; // one block per device
  const double gb1 = 3.0 * blk1 * (double) nao * nao * sizeof(double) / 1e9; // buf1..3 in init_get_jk_block
  
  char other[128] = "";
  int len = 0;
  if(partitions.size() > 1) len = snprintf(other, sizeof(other), " (+%zu other partitions)", partitions.size() - 1);
  if(n_kfact + n_kdense > 0) snprintf(other + len, sizeof(other) - len, "; K: %ld factorized, %ld dense", n_kfact, n_kdense);
  
  if(per_lo == per_hi)
    printf("LIBGPU :: get_jk :: %ld calls, naux= %i blockdim= %i -> %i blocks on %i devices (%i per device): balanced%s\n",
	   calls, naux, blksize, nblk, ndev, per_hi, other);
  else
    printf("LIBGPU :: get_jk :: %ld calls, naux= %i blockdim= %i -> %i blocks on %i devices (%i-%i per device): "
	   "blockdim= %i gives 1 per device (3 x %.2f GB buffers per device at nao= %i)%s\n",
	   calls, naux, blksize, nblk, ndev, per_lo, per_hi, blk1, gb1 / 3.0, nao, other);
  fflush(stdout);
}

/* ---------------------------------------------------------------------- */

// Copy this get_jk's dmtril and dms into the pinned staging buffers (count == 0 only).
// Pushes from the previous get_jk may still be reading them, so drain those queues first
// (normally already drained by pull_get_jk, in which case the wait returns immediately).
void DeviceJk::stage_inputs(double * dmtril, py::list & _dms_list, int nset, int nao, int with_j, int with_k)
{
  if((int) pushed.size() != ctx.num_devices) pushed.assign(ctx.num_devices, 0);
  
  for(int i=0; i<ctx.num_devices; ++i) {
    if(!pushed[i]) continue;
    ctx.pm->dev_set_device(i);
    ctx.pm->dev_stream_wait();
    pushed[i] = 0;
  }
  
  if(with_j) {
    const int nao_pair = nao * (nao+1) / 2;
    const int n = nset * nao_pair;
    grow_array_host(ctx.pm, h_dmtril, n, size_h_dmtril, "h:dmtril");
#pragma omp parallel for
    for(int j=0; j<n; ++j) h_dmtril[j] = dmtril[j];
  }
  
  k_rank.clear();
  k_off.clear();
  k_size = 0;
  
  if(with_k) {
    // each element of the (nset) list is a dense dm (nao, nao) or a factor F (nao, r), r < nao
    std::vector<double *> src(nset);
    k_rank.resize(nset);
    k_off.resize(nset);
    bool fact = false;
    for(int k=0; k<nset; ++k) {
      py::array_t<double> _dms = static_cast<py::array_t<double>>(_dms_list[k]);
      py::buffer_info info_dms = _dms.request();
      const int r = (info_dms.ndim == 2) ? (int) info_dms.shape[1] : -1;
      if(info_dms.ndim != 2 || info_dms.shape[0] != nao || r < 1 || r > nao) {
	printf("LIBGPU :: get_jk :: K input %i must be (nao, nao) or (nao, r) with 0 < r < nao; nao= %i\n",k,nao);
	exit(1);
      }
      src[k] = static_cast<double*>(info_dms.ptr);
      k_rank[k] = r;
      k_off[k] = k_size;
      k_size += nao * r;
      if(r < nao) fact = true;
    }
    if(fact) n_kfact++;
    else n_kdense++;
    
    grow_array_host(ctx.pm, h_dms, k_size, size_h_dms, "h:dms");
    
    for(int k=0; k<nset; ++k) {
      double * dst = &(h_dms[k_off[k]]);
      const double * s = src[k];
      const int n = nao * k_rank[k];
#pragma omp parallel for
      for(int j=0; j<n; ++j) dst[j] = s[j];
    }
  }
}

/* ---------------------------------------------------------------------- */

// Push the staged inputs to devices 0..ndev-1, all async from pinned memory, issued together
// at the start of the get_jk so the H->D copies of all devices overlap. Buffers are grown here
// because a device's init_get_jk_block may not have run yet.
void DeviceJk::push_inputs(int ndev, int nset, int nao, int with_j, int with_k)
{
  const int nao_pair = nao * (nao+1) / 2;
  
  for(int i=0; i<ndev; ++i) {
    ctx.pm->dev_set_device(i);
    my_device_data * dd = &(ctx.device_data[i]);
    
    if(with_j) {
      grow_array(ctx.pm, dd->jk.d_dmtril, nset * nao_pair, dd->jk.size_dmtril, "dmtril", FLERR);
      int err = ctx.pm->dev_push_async(dd->jk.d_dmtril, h_dmtril, nset * nao_pair * sizeof(double));
      if(err) {
	printf("LIBGPU:: dev_push_async(d_dmtril) failed on device= %i\n",i);
	exit(1);
      }
    }
    
    if(with_k) {
      // sized for dense dms (>= k_size) as in init_get_jk_block, so it is not reallocated after the push
      grow_array(ctx.pm, dd->jk.d_dms, nset * nao * nao, dd->jk.size_dms, "dms", FLERR);
      int err = ctx.pm->dev_push_async(dd->jk.d_dms, h_dms, k_size * sizeof(double));
      if(err) {
	printf("LIBGPU:: dev_push_async(d_dms) failed on device= %i  nset= %i  nao= %i\n",i,nset,nao);
	exit(1);
      }
    }
    
    pushed[i] = 1;
  }
}

/* ---------------------------------------------------------------------- */

void DeviceJk::init_get_jk(py::array_t<double> _eri1, py::array_t<double> _dmtril, int blksize, int nset, int nao, int naux, int count)
{
  init_get_jk_block(blksize, nset, nao, count);
}

void DeviceJk::init_get_jk_block(int blksize, int nset, int nao, int count)
{
#ifdef _DEBUG_DEVICE
  printf("LIBGPU :: Inside Device::init_get_jk() :: blksize= %i  nset= %i  nao= %i  count= %i\n",blksize,nset,nao,count);
#endif

  ctx.pm->dev_profile_start("init_get_jk");
  
  double t0 = omp_get_wtime();

  const int device_id = count % ctx.num_devices;
  
  if(count == 0) { cur_nblk = 0; cur_naux = 0; cur_blksize = blksize; cur_nao = nao; }
  
  ctx.pm->dev_set_device(device_id);

  my_device_data * dd = &(ctx.device_data[device_id]);
  
  int nao_pair = nao * (nao+1) / 2;
  
  int _size_vj = nset * nao_pair;

  grow_array(ctx.pm, dd->jk.d_vj, _size_vj, dd->jk.size_vj, "vj", FLERR);
  
  int _size_vk = nset * nao * nao;

  grow_array(ctx.pm, dd->jk.d_vkk, _size_vk, dd->jk.size_vk, "vkk", FLERR);

  int _size_buf = blksize * nao * nao;
  if(_size_vj > _size_buf) _size_buf = _size_vj;
  if(_size_vk > _size_buf) _size_buf = _size_vk;
  
  grow_array(ctx.pm, dd->jk.d_buf1, _size_buf, dd->jk.size_buf1, "buf1", FLERR);
  grow_array(ctx.pm, dd->jk.d_buf2, _size_buf, dd->jk.size_buf2, "buf2", FLERR);
  grow_array(ctx.pm, dd->jk.d_buf3, _size_buf, dd->jk.size_buf3, "buf3", FLERR);
  
  int _size_dms = nset * nao * nao;
  grow_array(ctx.pm, dd->jk.d_dms, _size_dms, dd->jk.size_dms, "dms", FLERR);

  int _size_dmtril = nset * nao_pair;
  grow_array(ctx.pm, dd->jk.d_dmtril, _size_dmtril, dd->jk.size_dmtril, "dmtril", FLERR);

  int _size_buf_vj = ctx.num_devices * nset * nao_pair;
  grow_array_host(ctx.pm, buf_vj, _size_buf_vj, size_buf_vj, "h:buf_vj");

  int _size_buf_vk = ctx.num_devices * nset * nao * nao;
  grow_array_host(ctx.pm, buf_vk, _size_buf_vk, size_buf_vk, "h:buf_vk");

  // 1-time initialization
  
  ctx.cache->dd_fetch_pumap(dd, nao, _PUMAP_2D_UNPACK);
  
  // do all devices participate in calculation?
  
  if(count == 0) 
    for(int i=0; i<ctx.num_devices; ++i) ctx.device_data[i].active = 0;
  
  ctx.pm->dev_profile_stop();
  
  double t1 = omp_get_wtime();
  LIBGPU_PROFILE(ctx, t1 - t0);
 //counts in pull_get_jk

#ifdef _DEBUG_DEVICE
  printf("LIBGPU :: -- Leaving Device::init_get_jk()\n");
#endif
}

/* ---------------------------------------------------------------------- */

// The _vj and _vk arguements aren't actually used anymore and could be removed.

void DeviceJk::get_jk(int naux, int nao, int nset,
		    py::array_t<double> _eri1, py::array_t<double> _dmtril, py::list & _dms_list,
		    py::array_t<double> _vj, py::array_t<double> _vk,
		    int with_k, int count, size_t addr_dfobj, int with_j)
{
  py::buffer_info info_eri1 = _eri1.request(); // 2D array (naux, nao_pair)
  py::buffer_info info_dmtril = _dmtril.request(); // 2D array (nset, nao_pair)

  // an empty host block means "use the cached device block" (no host data; a cache miss is an error)
  double * eri1 = (info_eri1.size > 0) ? static_cast<double*>(info_eri1.ptr) : nullptr;
  double * dmtril = static_cast<double*>(info_dmtril.ptr);

  // per-block API: the # of blocks is not known here, so push to every device
  if(count == 0) {
    ctx.pm->dev_profile_start("get_jk :: stage");
    stage_inputs(dmtril, _dms_list, nset, nao, with_j, with_k);
    push_inputs(ctx.num_devices, nset, nao, with_j, with_k);
    ctx.pm->dev_profile_stop();
  }
  
  get_jk_block(naux, nao, nset, eri1, with_k, count, addr_dfobj, with_j);
}

/* ---------------------------------------------------------------------- */

int DeviceJk::get_jk_cached(int blksize, int naoaux, int nao, int nset,
			    py::array_t<double> _dmtril, py::list & _dms_list,
			    int with_k, size_t addr_dfobj, int with_j)
{
  // same partition as dfobj.loop(blksize)
  std::vector<int> block_naux;
  for(int b0=0; b0<naoaux; b0+=blksize) block_naux.push_back(MIN(blksize, naoaux-b0));
  
  const int nao_pair = nao * (nao+1) / 2;
  
  if(block_naux.empty() || !ctx.cache->dfobj_cached(addr_dfobj, block_naux, nao_pair)) return -1;
  
  py::buffer_info info_dmtril = _dmtril.request(); // 2D array (nset, nao_pair)
  double * dmtril = static_cast<double*>(info_dmtril.ptr);

  const int nblk = block_naux.size();
  
  ctx.pm->dev_profile_start("get_jk :: stage");
  stage_inputs(dmtril, _dms_list, nset, nao, with_j, with_k);
  push_inputs(MIN(nblk, ctx.num_devices), nset, nao, with_j, with_k);
  ctx.pm->dev_profile_stop();
  
  double t0 = omp_get_wtime();
  
  // serial: buffers, cache lookups (shared bookkeeping) and any cache-side unpack
  
  std::vector<double *> d_eri(nblk), d_eri_unp(nblk);
  for(int count=0; count<nblk; ++count) {
    init_get_jk_block(blksize, nset, nao, count);
    prepare_block(block_naux[count], nao, nset, nullptr, with_k, count, addr_dfobj, with_j,
		  d_eri[count], d_eri_unp[count]);
  }
  
  // launches: device d runs blocks d, d+ndev, ... in order (same per-device sequence and
  // accumulation order either way, so results do not depend on the mode)
  
  const int ndev = MIN(nblk, ctx.num_devices);
  
  auto launch_device = [&](int d) {
    for(int count=d; count<nblk; count+=ndev)
      compute_block(block_naux[count], nao, nset, d_eri[count], d_eri_unp[count], with_k, count, with_j);
  };
  
  if(jk_threads && ndev > 1) {
#pragma omp parallel num_threads(ndev)
    {
      const int nthr = omp_get_num_threads();
      for(int d=omp_get_thread_num(); d<ndev; d+=nthr) launch_device(d);
    }
  } else {
    for(int d=0; d<ndev; ++d) launch_device(d);
  }
  
  double t1 = omp_get_wtime();
  LIBGPU_PROFILE(ctx, t1 - t0);
  
  return nblk;
}

/* ---------------------------------------------------------------------- */

void DeviceJk::get_jk_block(int naux, int nao, int nset, double * eri1,
			    int with_k, int count, size_t addr_dfobj, int with_j)
{
#ifdef _DEBUG_DEVICE
  printf("LIBGPU :: Inside Device::get_jk() w/ with_j= %i  with_k= %i\n",with_j,with_k);
#endif
  
  double t0 = omp_get_wtime();

  double * d_eri = nullptr, * d_eri_unp = nullptr;
  prepare_block(naux, nao, nset, eri1, with_k, count, addr_dfobj, with_j, d_eri, d_eri_unp);
  compute_block(naux, nao, nset, d_eri, d_eri_unp, with_k, count, with_j);
  
  double t1 = omp_get_wtime();
  LIBGPU_PROFILE(ctx, t1 - t0);
  // counts in pull jk
  
#ifdef _DEBUG_DEVICE
  printf("LIBGPU :: -- Leaving Device::get_jk()\n");
#endif
}

/* ---------------------------------------------------------------------- */

// Everything for one block that touches shared host state: device bookkeeping, buffer growth
// and the ERI cache (lookup, refresh from host, cached unpacked copy). Host thread only.
void DeviceJk::prepare_block(int naux, int nao, int nset, double * eri1,
			     int with_k, int count, size_t addr_dfobj, int with_j,
			     double * & d_eri, double * & d_eri_unp)
{
  ctx.pm->dev_profile_start("get_jk :: init");

  const int device_id = count % ctx.num_devices;
  
  ctx.pm->dev_set_device(device_id);

  my_device_data * dd = &(ctx.device_data[device_id]);

  dd->active = 1;

  cur_naux += naux;
  cur_nblk = count + 1;
  
  int nao_pair = nao * (nao+1) / 2;

  // dmtril (J) and dms (K) were pushed to this device at count == 0 (push_inputs)
  
  // dmtril, rho and vj are only needed for J (K uses dms)
  
  if(with_j) {
    int _size_rho = nset * naux;
    grow_array(ctx.pm, dd->jk.d_rho, _size_rho, dd->jk.size_rho, "rho", FLERR);
  }
  
  d_eri = ctx.cache->dd_fetch_eri(dd, eri1, naux, nao_pair, addr_dfobj, count);

  // unpacked block for K: kept in the ERI cache (unpacked once per change of the block); nullptr
  // means compute_block unpacks into buf2
  d_eri_unp = with_k ? ctx.cache->dd_fetch_eri_unpacked(dd, naux, nao, addr_dfobj, count) : nullptr;

  ctx.pm->dev_profile_stop();
}

/* ---------------------------------------------------------------------- */

// Kernel launches for one block on its device: J (rho, vj) and K. Touches only this device's
// buffers and read-only inputs (k_rank/k_off), so different devices may run it concurrently
// from different host threads (get_jk_cached with jk_threads).
void DeviceJk::compute_block(int naux, int nao, int nset, double * d_eri, double * d_eri_unp,
			     int with_k, int count, int with_j)
{
  const int device_id = count % ctx.num_devices;
  
  ctx.pm->dev_set_device(device_id);

  my_device_data * dd = &(ctx.device_data[device_id]);
  
  int nao_pair = nao * (nao+1) / 2;
  
#ifdef _DEBUG_DEVICE
  printf("LIBGPU :: Starting with_j calculation\n");
#endif

  if (with_j){
    
    ctx.pm->dev_profile_start("get_jk :: with_j");
    
    // rho = numpy.einsum('ix,px->ip', dmtril, eri1)
    
    getjk_rho(dd->jk.d_rho, dd->jk.d_dmtril, d_eri, nset, naux, nao_pair);
    
    // vj += numpy.einsum('ip,px->ix', rho, eri1)
   
    int init = (count < ctx.num_devices) ? 1 : 0;
  
    getjk_vj(dd->jk.d_vj, dd->jk.d_rho, d_eri, nset, nao_pair, naux, init);
    
    ctx.pm->dev_profile_stop();
  }
    
  if(!with_k) return;
  
  // buf2 = lib.unpack_tril(eri1, out=buf[1])
    
  ctx.pm->dev_profile_start("get_jk :: with_k");

  // unpacked block from the ERI cache (prepare_block), else unpack into this device's buf2
  if(!d_eri_unp) {
    ctx.utils->getjk_unpack_buf2(dd->jk.d_buf2, d_eri, dd->fci.d_pumap_ptr, naux, nao, nao_pair);
    d_eri_unp = dd->jk.d_buf2;
  }

#ifdef _DEBUG_DEVICE
  printf("LIBGPU ::  -- finished\n");
  printf("LIBGPU :: Starting with_k calculation\n");
#endif
    
  for(int indxK=0; indxK<nset; ++indxK) {

    const int vk_offset = indxK * nao*nao;
    const double beta_vk = (count < ctx.num_devices) ? 0.0 : 1.0; // first pass by each device initializes array, otherwise accumulate
    
    if(k_rank[indxK] < nao) {
      
      // factorized K: D = F.F^T, F (nao, r) column-major
      //   Y[:, P*r:(P+1)*r] = buf2[P] . F   (nao x r per aux function P; buf2[P] symmetric)
      //   vk += Y . Y^T                      (k = naux*r; no transpose of the block needed)
      
      const int r = k_rank[indxK];
      double * d_f = &(dd->jk.d_dms[k_off[indxK]]);
      
      {
	const double alpha = 1.0;
	const double beta = 0.0;
	const int nao2 = nao * nao;
	const int stride_y = nao * r;
	const int zero = 0;
	
	ctx.ml->set_handle();
	ctx.ml->gemm_batch((char *) "N", (char *) "N", &nao, &r, &nao,
			   &alpha, d_eri_unp, &nao, &nao2, d_f, &nao, &zero, &beta, dd->jk.d_buf1, &nao, &stride_y, &naux);
      }
      
      {
	const double alpha = 1.0;
	const int k = naux * r;
	
	ctx.ml->set_handle();
	ctx.ml->gemm((char *) "N", (char *) "T", &nao, &nao, &k, &alpha, dd->jk.d_buf1, &nao, dd->jk.d_buf1, &nao,
		     &beta_vk, (dd->jk.d_vkk)+vk_offset, &nao);
      }
      
      continue;
    }

    double * d_dms = &(dd->jk.d_dms[k_off[indxK]]);

    {
      const double alpha = 1.0;
      const double beta = 0.0;
      const int nao2 = nao * nao;
      const int zero = 0;

      ctx.ml->set_handle();
      ctx.ml->gemm_batch((char *) "T", (char *) "T", &nao, &nao, &nao,
		     &alpha, d_eri_unp, &nao, &nao2, d_dms, &nao, &zero, &beta, dd->jk.d_buf1, &nao, &nao2, &naux);
    }
    
    // dgemm of (nao X blksize*nao) and (blksize*nao X nao) matrices - can refactor later...
    // vk[k] += lib.dot(buf1.reshape(-1,nao).T, buf2.reshape(-1,nao))  // vk[k] is nao x nao array
  
    // buf3 = buf1.reshape(-1,nao).T
    // buf4 = buf2.reshape(-1,nao)
    
    ctx.utils->transpose(dd->jk.d_buf3, dd->jk.d_buf1, naux*nao, nao);
    
    // vk[k] += lib.dot(buf3, buf4)
    // gemm(A,B,C) : C = alpha * A.B + beta * C
    // A is (m, k) matrix
    // B is (k, n) matrix
    // C is (m, n) matrix
    // Column-ordered: (A.B)^T = B^T.A^T

    {
      const double alpha = 1.0;
      
      const int m = nao; // # of rows of first matrix buf4^T
      const int n = nao; // # of cols of second matrix buf3^T
      const int k = naux*nao; // # of cols of first matrix buf4^
      
      const int lda = naux * nao;
      const int ldb = nao;
      const int ldc = nao;
      
      ctx.ml->set_handle();
      ctx.ml->gemm((char *) "N", (char *) "N", &m, &n, &k, &alpha, d_eri_unp, &ldb, dd->jk.d_buf3, &lda, &beta_vk, (dd->jk.d_vkk)+vk_offset, &ldc);
    }
  
  } // for(nset)
    
  ctx.pm->dev_profile_stop();
}
  
/* ---------------------------------------------------------------------- */

void DeviceJk::pull_get_jk(py::array_t<double> _vj, py::array_t<double> _vk, int nao, int nset, int with_k, int with_j)
{
#ifdef _DEBUG_DEVICE
  printf("LIBGPU :: -- Inside Device::pull_get_jk()\n");
#endif
 
  double t0 = omp_get_wtime();
  
  ctx.pm->dev_profile_start("pull_get_jk");

  if (ctx.enable_p2p) pull_get_jk_p2p(_vj, _vk, nao, nset, with_k, with_j);
  else                pull_get_jk_staged(_vj, _vk, nao, nset, with_k, with_j);
  
  if(cur_nblk > 0) {
    JkPartition & jp = partitions[std::make_pair(cur_naux, cur_blksize)];
    jp.calls++;
    jp.nblk = cur_nblk;
    if(cur_nao > jp.nao_max) jp.nao_max = cur_nao;
    cur_nblk = 0;
  }
  
  ctx.pm->dev_profile_stop();
  
  double t1 = omp_get_wtime();
  LIBGPU_PROFILE(ctx, t1 - t0); // just doing this addition in pull, not in init or compute
  
#ifdef _DEBUG_DEVICE
  printf("LIBGPU :: -- Leaving Device::pull_get_jk()\n");
#endif
}

/* ---------------------------------------------------------------------- */

void DeviceJk::pull_get_jk_p2p(py::array_t<double> _vj, py::array_t<double> _vk, int nao, int nset, int with_k, int with_j)
{
  py::buffer_info info_vj = _vj.request(); // 2D array (nset, nao_pair)
  
  double * vj = static_cast<double*>(info_vj.ptr);
  
  int nao_pair = nao * (nao+1) / 2;
  
  int N = nset * nao_pair;
  
  std::vector<double *> v_vec(ctx.num_devices);
  std::vector<double *> buf_vec(ctx.num_devices);
  std::vector<int> active(ctx.num_devices);
  
  for(int i=0; i<ctx.num_devices; ++i) {
    my_device_data * dd = &(ctx.device_data[i]);
    v_vec[i] = dd->jk.d_vj;
    buf_vec[i] = dd->jk.d_buf3;
    active[i] = dd->active;
  }
  
  if(with_j && v_vec[0]) {
    ctx.comm->mgpu_reduce(v_vec, buf_vj, N, true, buf_vec, active);
    
#pragma omp parallel for
    for(int j=0; j<N; ++j) vj[j] += buf_vj[j];
  }
  
  ctx.cache->update_dfobj = 0;
  
  if(!with_k) return;
  
  py::buffer_info info_vk = _vk.request(); // 3D array (nset, nao, nao)
  
  double * vk = static_cast<double*>(info_vk.ptr);
  
  N = nset * nao * nao;
  
  for(int i=0; i<ctx.num_devices; ++i) {
    my_device_data * dd = &(ctx.device_data[i]);
    v_vec[i] = dd->jk.d_vkk;
  }
  
  if(v_vec[0]) {
    ctx.comm->mgpu_reduce(v_vec, buf_vk, N, true, buf_vec, active);
    
#pragma omp parallel for
    for(int j=0; j<N; ++j) vk[j] += buf_vk[j];
  }
}

/* ---------------------------------------------------------------------- */

void DeviceJk::pull_get_jk_staged(py::array_t<double> _vj, py::array_t<double> _vk, int nao, int nset, int with_k, int with_j)
{
  py::buffer_info info_vj = _vj.request(); // 2D array (nset, nao_pair)
  
  double * vj = static_cast<double*>(info_vj.ptr);

  int nao_pair = nao * (nao+1) / 2;
  
  int size = nset * nao_pair * sizeof(double);

  double * tmp;
  
  for(int i=0; with_j && i<ctx.num_devices; ++i) {
    ctx.pm->dev_set_device(i);
    
    my_device_data * dd = &(ctx.device_data[i]);

    if(i == 0) tmp = vj;
    else tmp = &(buf_vj[i * nset * nao_pair]);
    
    if(dd->active) ctx.pm->dev_pull_async(dd->jk.d_vj, tmp, size);
  }
  
  for(int i=0; with_j && i<ctx.num_devices; ++i) {
    ctx.pm->dev_set_device(i);
    
    my_device_data * dd = &(ctx.device_data[i]);
    
    ctx.pm->dev_stream_wait();

    if(i > 0 && dd->active) {
      
      tmp = &(buf_vj[i * nset * nao_pair]);
#pragma omp parallel for
      for(int j=0; j<nset*nao_pair; ++j) vj[j] += tmp[j];
      
    }
  }
  
  ctx.cache->update_dfobj = 0;
  
  if(!with_k) return;
    
  py::buffer_info info_vk = _vk.request(); // 3D array (nset, nao, nao)
    
  double * vk = static_cast<double*>(info_vk.ptr);

  size = nset * nao * nao * sizeof(double);

  for(int i=0; i<ctx.num_devices; ++i) {
    ctx.pm->dev_set_device(i);
      
    my_device_data * dd = &(ctx.device_data[i]);

    if(i == 0) tmp = vk;
    else tmp = &(buf_vk[i * nset * nao * nao]);

    if(dd->active) ctx.pm->dev_pull_async(dd->jk.d_vkk, tmp, size);
  }

  for(int i=0; i<ctx.num_devices; ++i) {
    ctx.pm->dev_set_device(i);
    
    my_device_data * dd = &(ctx.device_data[i]);
    
    ctx.pm->dev_stream_wait();

    if(i > 0 && dd->active) {
      
      tmp = &(buf_vk[i * nset * nao * nao]);
#pragma omp parallel for
      for(int j=0; j<nset*nao*nao; ++j) vk[j] += tmp[j];
    
    }

  }
}

/* ---------------------------------------------------------------------- */
/* Device facade forwarders (Phase 5 Option A: keep the flat Python API)    */
/* ---------------------------------------------------------------------- */

void Device::init_get_jk(py::array_t<double> _eri1, py::array_t<double> _dmtril, int blksize, int nset, int nao, int naux, int count)
{ _jk->init_get_jk(_eri1, _dmtril, blksize, nset, nao, naux, count); }

void Device::get_jk(int naux, int nao, int nset,
		    py::array_t<double> _eri1, py::array_t<double> _dmtril, py::list & _dms_list,
		    py::array_t<double> _vj, py::array_t<double> _vk,
		    int with_k, int count, size_t addr_dfobj, int with_j)
{ _jk->get_jk(naux, nao, nset, _eri1, _dmtril, _dms_list, _vj, _vk, with_k, count, addr_dfobj, with_j); }

void Device::pull_get_jk(py::array_t<double> _vj, py::array_t<double> _vk, int nao, int nset, int with_k, int with_j)
{ _jk->pull_get_jk(_vj, _vk, nao, nset, with_k, with_j); }

void Device::set_jk_threads(int val)
{ _jk->set_jk_threads(val); }

void Device::set_reduce_threads(int val)
{ _comm->set_reduce_threads(val); }

int Device::get_jk_cached(int blksize, int naoaux, int nao, int nset,
			  py::array_t<double> _dmtril, py::list & _dms_list,
			  int with_k, size_t addr_dfobj, int with_j)
{ return _jk->get_jk_cached(blksize, naoaux, nao, nset, _dmtril, _dms_list, with_k, addr_dfobj, with_j); }
