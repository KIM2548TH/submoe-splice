# patch.py ggml-backend.cpp : adds timers to every point where llama.cpp hands work between CPU and card (llama.cpp b13385, commit 451ada1).
# Each moment belongs to one label only (time spent in an inner label is taken off the outer one). Totals live in the file named by SCHEDPROF.
import re,sys
p=sys.argv[1]; s=open(p).read()
head='''
#include <chrono>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
// labels: 0 other scheduler work, 1 prepare graph, 2 record+send commands, 3 wait: router result, 4 wait: before next split, 5 wait: end of step,
// 6 CPU experts, 7 other CPU ops, 8 expert upload call, 9 small copies card<->RAM, 10 cache bookkeeping, 11 reading results
struct sprof_mem { double ms[2][16]; long n[2][16]; double bytes[2][16]; };
static sprof_mem * sprof_m() { static sprof_mem * m = [] { const char * f = getenv("SCHEDPROF"); static sprof_mem dummy; if (!f) { return &dummy; } int fd = open(f, O_RDWR|O_CREAT, 0644); if (ftruncate(fd, sizeof(sprof_mem))) { abort(); } return (sprof_mem *) mmap(0, sizeof(sprof_mem), PROT_READ|PROT_WRITE, MAP_SHARED, fd, 0); }(); return m; }
static thread_local struct sprof * sprof_top = nullptr; static thread_local int sprof_cb = 0, sprof_in = 0; static int sprof_ctx = 0;
struct sprof { sprof * up; int k; double t0, child = 0; static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    sprof(int k, size_t b = 0) : up(sprof_top), k(k), t0(now()) { sprof_top = this; sprof_m()->n[sprof_ctx][k]++; sprof_m()->bytes[sprof_ctx][k] += b; }
    ~sprof() { double d = now() - t0; sprof_m()->ms[sprof_ctx][k] += d - child; if (up) { up->child += d; } sprof_top = up; } };
struct sprof_flag { int & f; sprof_flag(int & f) : f(f) { f++; } ~sprof_flag() { f--; } };
static bool sprof_cpu(ggml_backend_t b) { return ggml_backend_dev_type(ggml_backend_get_device(b)) == GGML_BACKEND_DEVICE_TYPE_CPU; }
static void sprof_sched(void * s) { static void * first = nullptr; if (!first) { first = s; } sprof_ctx = s != first; }
'''
s=s.replace('\n\n// backend buffer type\n',head+'\n\n// backend buffer type\n',1)
def ins(sig,code):
    global s
    i=s.index('\n'+sig); j=s.index('{\n',i)+2; s=s[:j]+'    '+code+'\n'+s[j:]
W='sprof sp_(sprof_cb ? 3 : sprof_in ? 4 : 5);'
ins('void ggml_backend_synchronize(',W); ins('void ggml_backend_event_synchronize(',W); ins('void ggml_backend_event_wait(',W)
ins('enum ggml_status ggml_backend_graph_compute_async(','int k_ = 2; if (sprof_cpu(backend)) { k_ = 7; for (int i = 0; i < cgraph->n_nodes; i++) { if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT_ID) { k_ = 6; } } } sprof sp_(k_);')
for f in ('set_async','set'): ins(f'void ggml_backend_tensor_{f}(','sprof sp_(sprof_cb && size > 65536 ? 8 : 9, size);')
for f in ('get_async','get'): ins(f'void ggml_backend_tensor_{f}(','sprof sp_(sprof_in ? 9 : 11, size);')
ins('void ggml_backend_tensor_copy(','sprof sp_(9, ggml_nbytes(src));')
ins('bool ggml_backend_sched_alloc_graph(','sprof sp_(1);'); ins('void ggml_backend_sched_reset(','sprof sp_(1);')
ins('enum ggml_status ggml_backend_sched_graph_compute_async(','sprof_sched(sched); sprof sp_(0); sprof_flag fl_(sprof_in);')
a='''        sched->callback_copy(split_backend, input, input_cpy, &split->graph, sched->callback_copy_user_data)) {'''
assert a in s
s=s.replace(a,'''        [&] { sprof sp_(10); sprof_flag fl_(sprof_cb); return sched->callback_copy(split_backend, input, input_cpy, &split->graph, sched->callback_copy_user_data); }()) {''',1)
open(p,'w').write(s)
