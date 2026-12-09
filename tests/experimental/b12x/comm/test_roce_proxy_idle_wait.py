"""The RoCE proxy's idle doorbell wait: WFET gating, and dispatch and stop while idle."""

import shutil
import subprocess
from pathlib import Path

import pytest

_HARNESS = r"""
// Test-only hook: proxy_main reports each idle iteration and latches the wait it selected on
// the first one (a WFET proxy may already nap by the time the test looks). The proxy
// source sets _GNU_SOURCE before its own includes, so the hook uses compiler builtins only.
static int idle_wait_mode = -1;  // -1 not idle yet, 0 polling, 1 parking in WFET
static unsigned long long idle_iterations;
#define ROCE_PROXY_IDLE_HOOK(ctx, parking, idle)                      \
  do {                                                                \
    (void)(ctx);                                                      \
    if ((idle) == 1) {                                                \
      __atomic_store_n(&idle_wait_mode, (parking), __ATOMIC_RELAXED); \
    }                                                                 \
    __atomic_store_n(&idle_iterations, (idle), __ATOMIC_RELEASE);     \
  } while (0)
#include ROCE_PROXY_SOURCE
#undef NDEBUG  // the checks below must run in every build
#include <assert.h>
#include <unistd.h>

// One proxy context without HCAs: the idle loop's CQ drains and ring service are no-ops.
typedef struct {
  roce_ctx_t ctx;
  uint32_t control[ROCE_CTRL_BYTES / sizeof(uint32_t)];
} idle_rig_t;

static idle_rig_t rig;

static void* run_proxy(void* arg) { return proxy_main(arg); }

// Start proxy_main on its own thread and return once it has idled at least `iterations` times.
static pthread_t start_idle(uint64_t iterations) {
  memset(&rig, 0, sizeof(rig));
  rig.ctx.world = 2;
  rig.ctx.rank = 0;
  rig.ctx.region = (uint8_t*)rig.control;
  atomic_init(&rig.ctx.running, 1);
  atomic_init(&rig.ctx.failed, 0);
  __atomic_store_n(&idle_wait_mode, -1, __ATOMIC_RELEASE);
  __atomic_store_n(&idle_iterations, 0, __ATOMIC_RELEASE);
  pthread_t thread;
  int rc = pthread_create(&thread, NULL, run_proxy, &rig.ctx);
  assert(rc == 0);
  (void)rc;
  for (int i = 0; i < 5000 && __atomic_load_n(&idle_iterations, __ATOMIC_ACQUIRE) < iterations;
       i++) {
    usleep(1000);
  }
  assert(__atomic_load_n(&idle_iterations, __ATOMIC_ACQUIRE) >= iterations);
  assert(!roce_failed(&rig.ctx));
  return thread;
}

static void join_within(pthread_t thread, int seconds) {
  struct timespec deadline;
  clock_gettime(CLOCK_REALTIME, &deadline);
  deadline.tv_sec += seconds;
  int rc = pthread_timedjoin_np(thread, NULL, &deadline);
  assert(rc == 0);
  (void)rc;
}

int main(void) {
  // Gating: parks only on non-ring, non-hairpin-paced transports of cores that report FEAT_WFxT.
  roce_ctx_t gate;
  memset(&gate, 0, sizeof(gate));
  assert(roce_wfe_eligible(&gate, ROCE_HWCAP2_WFXT) == 1);
  assert(roce_wfe_eligible(&gate, ~0ull) == 1);
  assert(roce_wfe_eligible(&gate, 0) == 0);
  assert(roce_wfe_eligible(&gate, ~ROCE_HWCAP2_WFXT) == 0);
  gate.hairpin_pacing = 1;
  assert(roce_wfe_eligible(&gate, ~0ull) == 0);
  gate.hairpin_pacing = 0;
  uint8_t ring = 1;
  gate.ring = &ring;
  assert(roce_wfe_eligible(&gate, ROCE_HWCAP2_WFXT) == 0);
  assert(roce_wfe_eligible(&gate, ~0ull) == 0);

  // An idle proxy dispatches a doorbell store (kind 10 is rejected by dispatch). This checks
  // dispatch and liveness, not that the store itself ends a WFET park before its deadline.
  pthread_t thread = start_idle(16);
  // Expected wait, derived from the Linux arm64 ABI rather than through the proxy's own lookup:
  // AT_HWCAP2 bit 31 is HWCAP2_WFXT (FEAT_WFxT).
#if defined(__aarch64__)
  const int expect_park = (int)((getauxval(AT_HWCAP2) >> 31) & 1u);
#else
  const int expect_park = 0;
#endif
  assert(__atomic_load_n(&idle_wait_mode, __ATOMIC_ACQUIRE) == expect_park);
  rig.control[CTRL_SLOT_KIND + 1] = 10u;
  __atomic_store_n(&rig.control[CTRL_SEQ], 1u, __ATOMIC_RELEASE);
  join_within(thread, 5);
  assert(roce_failed(&rig.ctx));
  assert(strstr(roce_error(&rig.ctx), "unknown op kind 10 at seq 1") != NULL);

  // Clearing running while the proxy idles ends the thread without an error.
  thread = start_idle(16);
  atomic_store(&rig.ctx.running, 0);
  join_within(thread, 5);
  assert(!roce_failed(&rig.ctx));

  printf("idle wait: %s\n",
         __atomic_load_n(&idle_wait_mode, __ATOMIC_ACQUIRE) == 1 ? "WFET" : "poll");
  printf("OK\n");
  return 0;
}
"""


def test_idle_wait_gating_doorbell_dispatch_and_stop(tmp_path):
    """The proxy parks only on non-ring, non-hairpin-paced transports of cores with FEAT_WFxT,
    and an idle proxy still dispatches a doorbell and stops promptly.

    On cores with FEAT_WFxT (DGX Spark / GB10) the idle checks run on the WFET path, elsewhere on
    the polling loop. This is a liveness check of dispatch and stop: it does not show that a
    store ends a park before its 1 ms deadline.
    """
    from b12x.comm.roce import _proxy

    compiler = shutil.which("cc") or shutil.which("gcc")
    if compiler is None:
        pytest.skip("RoCE proxy C checks require a C compiler")
    proxy_src = Path(_proxy.__file__).with_name("_roce_proxy.c")
    harness = tmp_path / "check_idle_wait.c"
    binary = tmp_path / "check_idle_wait"
    harness.write_text(_HARNESS, encoding="utf-8")
    proc = subprocess.run(
        [
            compiler,
            "-std=gnu11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pthread",
            f'-DROCE_PROXY_SOURCE="{proxy_src}"',
            str(harness),
            "-libverbs",
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 and "infiniband/verbs.h" in proc.stderr:
        pytest.skip("libibverbs headers not available")
    assert proc.returncode == 0, proc.stderr
    run = subprocess.run(
        [str(binary)], check=True, capture_output=True, text=True, timeout=60
    )
    assert run.stdout.splitlines()[-1] == "OK"
