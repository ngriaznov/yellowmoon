#!/usr/bin/env bash
# Cargo test runner for the gpu-lavapipe crash diagnostics (ci.yml, input `crash_diagnostics`; docs/STATUS.md, "The lavapipe job
# can crash with SIGSEGV"). Cargo calls it as `crash-runner.sh <test binary> <args...>`. It runs the binary as usual (no debugger
# attached, so the timing is the normal one) with core dumps on. If the binary dies from a signal, it prints the backtrace of every
# thread from the core to the log, then compresses the core into $YM_CORE_DIR/keep with a copy of the binary, for the artifact.
# The exit status is the binary's own, so a crash still fails the job and a clean run is untouched.
set -u
ulimit -c unlimited 2>/dev/null || true
"$@"
rc=$?
if [ "$rc" -ge 128 ]; then
  bin=$1
  dir=${YM_CORE_DIR:-/tmp/ym-cores}
  mkdir -p "$dir/keep"
  sleep 2 # the kernel may still be writing the core
  core=$(find "$dir" -maxdepth 1 -name 'core.*' -type f -printf '%T@ %p\n' 2>/dev/null | sort -rn | head -n 1 | cut -d' ' -f2-)
  echo "::group::SIGNAL: $(basename "$bin") ended with status $rc (128 + signal $((rc - 128))); core: ${core:-none}"
  echo "Mesa: $(dpkg-query -W -f='${Version}' mesa-vulkan-drivers 2>/dev/null)  libLLVM: $(find /usr/lib/x86_64-linux-gnu -maxdepth 1 -name 'libLLVM*' -printf '%f ' 2>/dev/null | head -c 200)"
  if [ -n "$core" ] && command -v gdb >/dev/null; then
    gdb -batch \
      -ex "set debuginfod enabled on" -ex "set pagination off" -ex "set print thread-events off" \
      -ex "info threads" \
      -ex "thread apply all bt full" \
      -ex "info sharedlibrary" \
      -ex "thread 1" -ex "info registers" -ex "x/12i \$pc-24" \
      "$bin" "$core" 2>&1 | head -c 4000000
    cp "$bin" "$dir/keep/"
    gzip -1 -c "$core" > "$dir/keep/$(basename "$core").gz" && rm -f "$core"
  else
    echo "no core file or no gdb: nothing to show (core_pattern: $(cat /proc/sys/kernel/core_pattern))"
  fi
  echo "::endgroup::"
fi
exit "$rc"
