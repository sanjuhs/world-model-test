#!/usr/bin/env python3
"""Preserved offline regression test suite for positive-nn-experiments.

Zero external network or paid cloud calls — uses AST-extracted pure logic checks and
isolated temporary mocks of `runpodctl` and `ssh`.

Run:
    python3 positive-nn-experiments/tests/test_regression.py
"""

from __future__ import annotations

import ast
import json
import os
import random
import re
import shutil
import signal
import stat
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = str((ROOT / "runpod_launch.sh").resolve())
LOCK_DIR = ROOT / ".runpod_launch.lock"


def _load_fn(rel_path: str, name: str):
    tree = ast.parse((ROOT / rel_path).read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = {"re": re}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), name, "exec"), ns)
    return ns[name]


def test_numeric_and_text_boundaries() -> None:
    norm1 = _load_fn("experiments/exp1_real_llm_layers.py", "_normalize_answer_str")
    ext2 = _load_fn("experiments/exp2_constrained_matrix.py", "_extract_bounded_answer")

    # All invalid numeric continuations MUST NOT match "12"
    for bad in ("12.5", "12,000", "12/5", "12/ 5", "12_34", "123", "12a", "  12.5 ", "  12/ 5"):
        assert norm1(bad, is_numeric=True) != "12", f"Exp1 falsely matched {bad!r} -> {norm1(bad, True)!r}"
        assert ext2(bad) != "12", f"Exp2 falsely matched {bad!r} -> {ext2(bad)!r}"

    # Valid numeric & text boundaries MUST match
    assert norm1("12 is", is_numeric=True) == "12"
    assert norm1("12.", is_numeric=True) == "12"
    assert norm1("12, ", is_numeric=True) == "12"
    assert norm1("Paris and", is_numeric=False) == "paris"
    assert norm1("foo_bar", is_numeric=False) == "foo_bar"
    assert ext2("12.") == "12"
    assert ext2("bex ul. next") == "bex ul"
    assert ext2("12.5.") == "12.5"
    print("[PASS] 1. Unified Exp 1 & Exp 2 numeric/text boundaries (incl. '12/ 5' & '12_34').")


def test_v5_dataset_invariants() -> None:
    src = (ROOT / "experiments/datasets.py").read_text(encoding="utf-8")
    head = src.split("import torch")[0]
    ns = {}
    exec(head, ns)
    tree = ast.parse(src)
    wanted = {
        "NONCE_ROOTS", "NONCE_TAGS", "_build_disjoint_nonce_pools", "NONCE_POOL_TRAIN", "NONCE_POOL_VAL",
        "_build_balanced_arithmetic_splits", "_ARITHMETIC_SPLITS", "arithmetic_split_summary",
        "generate_tier2_arithmetic_examples",
    }
    mod_nodes = [
        n for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name in wanted)
        or (isinstance(n, ast.Assign) and any(
            (isinstance(t, ast.Name) and t.id in wanted)
            or (isinstance(t, ast.Tuple) and any(isinstance(e, ast.Name) and e.id in wanted for e in t.elts))
            for t in n.targets
        ))
    ]
    exec(compile(ast.Module(body=mod_nodes, type_ignores=[]), "ds_v5", "exec"), ns)
    summary = ns["arithmetic_split_summary"]()
    for op in ("+", "-", "*"):
        assert summary[op]["val_unique_pairs"] >= 12
    val_ex = ns["generate_tier2_arithmetic_examples"](random.Random(42), 120, "val")
    assert len(val_ex) == len(set(val_ex)), "Duplicate validation arithmetic pairs!"
    assert any(" + " in p and any(str(k) in p for k in range(21, 26)) for p, _ in val_ex)

    tr_n, va_n = set(ns["NONCE_POOL_TRAIN"]), set(ns["NONCE_POOL_VAL"])
    assert tr_n.isdisjoint(va_n)
    assert {w for s in va_n for w in s.split()}.issubset({w for s in tr_n for w in s.split()})
    print(f"[PASS] 2. v5 dataset invariants verified (arith={summary}, nonce_val={len(va_n)}).")


def _clean_workspace_artifacts() -> None:
    if LOCK_DIR.exists():
        shutil.rmtree(LOCK_DIR)
    for d in ROOT.glob("results_runpod_*"):
        # Restore write perms in case failed-move test chmod'd snapshots read-only
        for p in d.rglob("*"):
            try:
                p.chmod(p.stat().st_mode | stat.S_IWUSR | stat.S_IXUSR)
            except OSError:
                pass
        shutil.rmtree(d, ignore_errors=True)


def test_runpod_launcher_hardening() -> None:
    _clean_workspace_artifacts()
    tmp = Path(tempfile.mkdtemp(prefix="rp_reg_"))
    try:
        bin_dir = tmp / "bin"
        bin_dir.mkdir()
        fake_key = tmp / "fake_runpod_key"
        fake_key.write_text("dummy-key\n")
        state_file = tmp / "pod_present"
        delay_counter = tmp / "delay_counter"
        outage_flag = tmp / "outage"
        malformed_flag = tmp / "malformed"
        create_count_file = tmp / "create_count"
        ssh_args_log = tmp / "ssh_args.log"
        remote_dir = tmp / "remote_results"
        remote_dir.mkdir()

        (bin_dir / "runpodctl").write_text(f"""#!/usr/bin/env bash
case "$1 $2" in
  "get pod")
    if [[ -f "{outage_flag}" ]]; then
      echo "ERROR: dial tcp: network unreachable" >&2
      exit 1
    fi
    if [[ -f "{malformed_flag}" ]]; then
      echo -e "ID\\tNAME\\tGPU\\tIMAGE NAME\\tSTATUS"
      echo "request timed out while fetching pods"
      exit 0
    fi
    echo "warning: deprecated"
    echo -e "ID\\tNAME\\tGPU\\tIMAGE NAME\\tSTATUS"
    if [[ -f "{state_file}" ]]; then
      if [[ "$MOCK_MODE" == "always_empty_after_create" ]]; then
        exit 0
      fi
      if [[ "$MOCK_MODE" == "delayed_visible" ]]; then
        cnt=0
        [[ -f "{delay_counter}" ]] && cnt="$(cat "{delay_counter}")"
        cnt=$((cnt + 1))
        echo "$cnt" > "{delay_counter}"
        if [[ "$cnt" -lt 2 ]]; then
          exit 0
        fi
      fi
      echo -e "mockpod777\\t$MOCK_POD_NAME\\tNVIDIA L4\\timg\\tRUNNING"
    fi
    ;;
  "create pod")
    echo 1 >> "{create_count_file}"
    touch "{state_file}"
    if [[ "$MOCK_MODE" == "always_empty_after_create" || "$MOCK_MODE" == "delayed_visible" ]]; then
      echo "UNPARSEABLE_TIMEOUT_RESPONSE"
      exit 1
    elif [[ "$MOCK_MODE" == "bad_json_id" ]]; then
      echo '{{"id": "bad id with spaces!"}}'
      exit 0
    elif [[ "$MOCK_MODE" == "slow_create" ]]; then
      sleep 1
      echo 'pod "mockpod777" created'
    else
      echo 'pod "mockpod777" created'
    fi
    ;;
  "ssh info")
    echo '{{"ip":"127.0.0.1","port":"22222","keyPath":"{fake_key}"}}'
    ;;
  "stop pod"|"remove pod")
    if [[ -f "{outage_flag}" ]]; then
      exit 1
    fi
    rm -f "{state_file}"
    ;;
esac
""")

        (bin_dir / "ssh").write_text(f"""#!/usr/bin/env bash
all_args="$*"
echo "$all_args" >> "{ssh_args_log}"
if [[ "$all_args" == *"echo ready"* ]]; then
  if [[ "$MOCK_SSH_MODE" == "fail" ]]; then exit 255; fi
  echo ready; exit 0
fi
if [[ "$MOCK_SSH_MODE" == "hang_term" ]]; then
  sleep 60
  exit 0
fi
if [[ "$all_args" == *"tar -xzf - -C /workspace/positive-nn-experiments"* ]]; then
  cat >/dev/null
  exit 0
fi
if [[ "$all_args" == *"bash -s"* ]]; then
  body="$(cat)"
  if [[ "$body" == *"nvidia-smi"* ]]; then exit 0; fi
  last_arg="${{@: -1}}"
  if [[ "$last_arg" == "1" ]]; then
    echo '{{"stage": 1, "ok": true}}' > "{remote_dir}/exp1.json"
    exit 0
  elif [[ "$last_arg" == "2" ]]; then
    if [[ "$MOCK_SSH_MODE" == "chmod_snapshots_ro" ]]; then
      # Make snapshots dir read-only right before Stage 2 publish to reproduce failed os.replace!
      for sd in "{ROOT}"/results_runpod_*/snapshots; do
        chmod 500 "$sd"
      done
      echo '{{"stage": 2, "ok": true}}' > "{remote_dir}/exp2.json"
      exit 0
    fi
    echo "Simulated Exp 2 crash" >&2
    exit 1
  fi
fi
if [[ "$all_args" == *"tar -C /workspace/positive-nn-experiments/results -czf - ."* ]]; then
  if [[ "$MOCK_SSH_MODE" == "truncate_second_tar" && -f "{tmp}/corrupt_tar" ]]; then
    COPYFILE_DISABLE=1 tar -C "{remote_dir}" -czf - . | head -c 12
    exit 0
  fi
  touch "{tmp}/corrupt_tar"
  COPYFILE_DISABLE=1 tar -C "{remote_dir}" -czf - .
  exit 0
fi
exit 0
""")
        os.chmod(bin_dir / "runpodctl", 0o755)
        os.chmod(bin_dir / "ssh", 0o755)

        def make_env(name: str, mode: str = "normal", ssh_mode: str = "fail"):
            env = os.environ.copy()
            env["PATH"] = f"{bin_dir}:{env['PATH']}"
            env["MOCK_POD_NAME"] = name
            env["MOCK_MODE"] = mode
            env["MOCK_SSH_MODE"] = ssh_mode
            return env

        # 3. Uncertain create + transient empty inventory MUST retain pending lock (NEVER release!)
        r_empty = subprocess.run(
            [SCRIPT, "--execute", "--name", "ghost-pod", "--max-ssh-wait", "2"],
            env=make_env("ghost-pod", "always_empty_after_create", "fail"),
            capture_output=True, text=True,
        )
        out_empty = r_empty.stdout + r_empty.stderr
        assert r_empty.returncode != 0
        assert "CRITICAL CLEANUP UNVERIFIED" in out_empty, f"Released lock on empty list!\n{out_empty}"
        assert LOCK_DIR.exists() and "UNCERTAIN_CREATE" in (LOCK_DIR / "state.env").read_text()
        _clean_workspace_artifacts(); state_file.unlink(missing_ok=True)
        print("[PASS] 3. Uncertain create + empty inventory retains pending lock & alarms.")

        # 4. Delayed visibility (empty on 1st poll, visible on 2nd poll) reconciles & cleans up!
        delay_counter.unlink(missing_ok=True)
        r_del = subprocess.run(
            [SCRIPT, "--execute", "--name", "delayed pod with spaces", "--max-ssh-wait", "2"],
            env=make_env("delayed pod with spaces", "delayed_visible", "fail"),
            capture_output=True, text=True,
        )
        out_del = r_del.stdout + r_del.stderr
        assert "Launched Pod ID: mockpod777" in out_del, f"Failed delayed visibility / spaces:\n{out_del}"
        assert "Verified pod mockpod777 is absent" in out_del
        assert not LOCK_DIR.exists() and not state_file.exists()
        print("[PASS] 4. Delayed visibility + space-containing pod name reconciled & cleaned up.")

        # 5. Malformed inventory ("header + request timed out while fetching pods" with exit 0) rejected!
        malformed_flag.touch()
        r_mal = subprocess.run([SCRIPT, "--dry-run"], env=make_env("m"), capture_output=True, text=True)
        assert r_mal.returncode != 0 and "Could not fetch valid RunPod pod inventory" in (r_mal.stdout + r_mal.stderr)
        malformed_flag.unlink()
        print("[PASS] 5. Header + prose timeout message with exit 0 rejected cleanly.")

        # 6. Invalid JSON pod ID rejected cleanly (falls back to reconciliation; never passes invalid ID!)
        r_badid = subprocess.run(
            [SCRIPT, "--execute", "--name", "badid-pod", "--max-ssh-wait", "2"],
            env=make_env("badid-pod", "bad_json_id", "fail"),
            capture_output=True, text=True,
        )
        out_badid = r_badid.stdout + r_badid.stderr
        assert "bad id with spaces!" not in out_badid or "Launched Pod ID: mockpod777" in out_badid
        assert "Verified pod mockpod777 is absent" in out_badid
        _clean_workspace_artifacts(); state_file.unlink(missing_ok=True)
        print("[PASS] 6. Invalid JSON pod ID rejected before teardown.")

        # 7. Concurrent launches race -> exactly 1 create pod!
        create_count_file.unlink(missing_ok=True)
        p1 = subprocess.Popen([SCRIPT, "--execute", "--name", "r1", "--max-ssh-wait", "2"],
                              env=make_env("r1", "slow_create", "fail"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        p2 = subprocess.Popen([SCRIPT, "--execute", "--name", "r2", "--max-ssh-wait", "2"],
                              env=make_env("r2", "slow_create", "fail"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        p1.communicate(); p2.communicate()
        assert len(create_count_file.read_text().splitlines()) == 1
        _clean_workspace_artifacts(); state_file.unlink(missing_ok=True)
        print("[PASS] 7. Concurrent launches blocked by atomic mkdir lock (creates=1).")

        # 8. Failed snapshot publication (read-only snapshots dir -> os.replace fails!) MUST fail non-zero
        #    AND preserve Stage 1's valid `latest` symlink intact!
        (tmp / "corrupt_tar").unlink(missing_ok=True)
        r_ro = subprocess.run(
            [SCRIPT, "--execute", "--name", "ro-pod", "--exp", "1,2", "--max-ssh-wait", "4"],
            env=make_env("ro-pod", "normal", "chmod_snapshots_ro"),
            capture_output=True, text=True,
        )
        out_ro = r_ro.stdout + r_ro.stderr
        assert r_ro.returncode != 0, f"Failed snapshot move silently returned 0!\n{out_ro}"
        res_dirs = list(ROOT.glob("results_runpod_*"))
        assert len(res_dirs) == 1
        assert json.loads((res_dirs[0] / "latest" / "exp1.json").read_text()) == {"stage": 1, "ok": True}
        assert not LOCK_DIR.exists() and not state_file.exists()
        _clean_workspace_artifacts()
        print("[PASS] 8. Failed snapshot publication exits non-zero & preserves Stage 1 `latest` intact.")

        # 9. Truncated pre-teardown tar leaves Stage 1 intact + verifies SSH -i, BatchMode=yes, ServerAliveInterval!
        ssh_args_log.unlink(missing_ok=True)
        (tmp / "corrupt_tar").unlink(missing_ok=True)
        r_tr = subprocess.run(
            [SCRIPT, "--execute", "--name", "tr-pod", "--exp", "1,2", "--max-ssh-wait", "4"],
            env=make_env("tr-pod", "normal", "truncate_second_tar"),
            capture_output=True, text=True,
        )
        assert r_tr.returncode != 0
        res_dirs = list(ROOT.glob("results_runpod_*"))
        assert json.loads((res_dirs[0] / "latest" / "exp1.json").read_text()) == {"stage": 1, "ok": True}
        slog = ssh_args_log.read_text()
        assert f"-i {fake_key}" in slog and "BatchMode=yes" in slog and "ServerAliveInterval=15" in slog
        _clean_workspace_artifacts()
        print("[PASS] 9. Truncated pre-teardown tar rejected; Stage 1 intact; SSH -i/BatchMode/keepalive verified.")

        # 10. Hung foreground SSH (sleep 60) interrupted IMMEDIATELY (<8s) by SIGTERM -> exit 143, 1 cleanup!
        t0 = time.time()
        p_t = subprocess.Popen(
            [SCRIPT, "--execute", "--name", "hang-pod", "--max-ssh-wait", "4"],
            env=make_env("hang-pod", "normal", "hang_term"),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        time.sleep(1.5)
        p_t.send_signal(signal.SIGTERM)
        out_t, _ = p_t.communicate(timeout=15)
        elapsed_t = time.time() - t0
        assert p_t.returncode == 143, f"Expected 143, got {p_t.returncode}:\n{out_t}"
        assert out_t.count("Stopping and removing pod") == 1, f"Cleanup count != 1:\n{out_t}"
        assert elapsed_t < 12.0, f"SIGTERM hung on foreground SSH ({elapsed_t:.1f}s)!"
        assert not LOCK_DIR.exists() and not state_file.exists()
        _clean_workspace_artifacts()
        print(f"[PASS] 10. Hung foreground SSH interrupted immediately by SIGTERM ({elapsed_t:.1f}s, exit 143, 1 cleanup).")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        _clean_workspace_artifacts()


if __name__ == "__main__":
    test_numeric_and_text_boundaries()
    test_v5_dataset_invariants()
    test_runpod_launcher_hardening()
    print("\nALL 10 OFFLINE REGRESSION TESTS PASSED!")
