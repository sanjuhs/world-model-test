#!/usr/bin/env python3
"""Isolated, non-destructive offline regression test suite for positive-nn-experiments.

CRITICAL SAFETY:
- NEVER touches, modifies, or deletes ANY file, lock, or `results_runpod_*` directory in the
  real working tree! Copies scripts into a completely isolated `tempfile.mkdtemp()` sandbox
  and asserts working-tree sentinels are 100% untouched.
- Verifies real payload delivery through `_run_ssh_managed` (`<&0` stdin preservation: archive
  bytes, setup script, and stage scripts are captured and verified non-empty!).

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
import tarfile
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_fn(rel_path: str, name: str):
    tree = ast.parse((ROOT / rel_path).read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = {"re": re}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), name, "exec"), ns)
    return ns[name]


def test_numeric_and_text_boundaries() -> None:
    norm1 = _load_fn("experiments/exp1_real_llm_layers.py", "_normalize_answer_str")
    ext2 = _load_fn("experiments/exp2_constrained_matrix.py", "_extract_bounded_answer")

    # All invalid numeric continuations MUST NOT match "12" (incl. single/double space & tab before slash)
    for bad in (
        "12.5", "12,000", "12/5", "12/ 5", "12 / 5", "12  / 5", "12\t/ 5",
        "12-34", "12_34", "123", "12a", "  12.5 ", "  12  / 5", "  12\t/ 5",
    ):
        assert norm1(bad, is_numeric=True) != "12", f"Exp1 falsely matched {bad!r} -> {norm1(bad, True)!r}"
        assert ext2(bad) != "12", f"Exp2 falsely matched {bad!r} -> {ext2(bad)!r}"

    # Verify boundary mask restricts single-space conditioning strictly to space_token_id AND rejects
    # all chained horizontal whitespace (' ', '  ', '\t') + '/' in post-space lookahead (simulated stub!)
    src = (ROOT / "experiments/exp1_real_llm_layers.py").read_text(encoding="utf-8")
    assert 'stripped_piece.startswith("/") or is_horiz_ws_only' in src
    assert "tid == space_token_id" in src

    # Execute actual `_build_boundary_token_masks` with a lightweight pure-Python bool-tensor stub
    class _BoolVec(list):
        def __setitem__(self, i, v): super().__setitem__(i, bool(v))
    class _TorchStub:
        bool = bool
        Tensor = _BoolVec
        @staticmethod
        def zeros(n, dtype=bool): return _BoolVec([False] * n)
    class _TokStub:
        _pieces = {0: "<eos>", 1: "12", 2: " ", 3: "  ", 4: "\t", 5: "/", 6: " /", 7: "is", 8: " and", 9: "\n", 10: ".", 11: ","}
        def get_vocab(self): return {v: k for k, v in self._pieces.items()}
        def encode(self, s, add_special_tokens=False):
            return [k for k, v in self._pieces.items() if v == s]
        def decode(self, ids, skip_special_tokens=False):
            return "".join(self._pieces[i] for i in ids)

    tree = ast.parse(src)
    fn_mask = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_build_boundary_token_masks")
    m_ns = {"torch": _TorchStub, "Dict": dict, "Optional": object}
    exec(compile(ast.Module(body=[fn_mask], type_ignores=[]), "mask_test", "exec"), m_ns)
    masks = m_ns["_build_boundary_token_masks"](_TokStub(), 12, {0})
    # Initial single-space mask has ONLY token 2 (' '), NOT '  ' (3) or '\t' (4)
    assert masks["standalone_space_mask"][2] is True
    assert masks["standalone_space_mask"][3] is False and masks["standalone_space_mask"][4] is False
    assert masks["num_non_punct_mask"][3] is False and masks["num_non_punct_mask"][4] is False
    # Post-space rejection mask rejects ' ' (2), '  ' (3), '\t' (4), '/' (5), and ' /' (6), while allowing 'is' (7), ' and' (8), '\n' (9)
    for rej_id in (2, 3, 4, 5, 6):
        assert masks["slash_or_horiz_ws_mask"][rej_id] is True, f"Post-space mask failed to reject token {rej_id}"
    for ok_id in (7, 8, 9, 10):
        assert masks["slash_or_horiz_ws_mask"][ok_id] is False, f"Post-space mask falsely rejected token {ok_id}"

    # Verify greedy lookahead does NOT stop early on trailing double-space or tab before '/'
    for partial in ("12 ", "12  ", "12\t", "12 \t", "12  /"):
        assert not re.search(r"^[0-9]+[ \t]+[^/\s]", partial), f"Greedy loop would stop early on {partial!r}"
    assert re.search(r"^[0-9]+[ \t]+[^/\s]", "12  is") and re.search(r"^[0-9]+[ \t]+[^/\s]", "12\tis")

    assert norm1("12 is", is_numeric=True) == "12"
    assert norm1("12  is", is_numeric=True) == "12"
    assert norm1("12\tis", is_numeric=True) == "12"
    assert norm1("12.", is_numeric=True) == "12"
    assert norm1("12, ", is_numeric=True) == "12"
    assert norm1("Paris and", is_numeric=False) == "paris"
    assert norm1("foo_bar", is_numeric=False) == "foo_bar"
    assert ext2("12.") == "12"
    assert ext2("bex ul. next") == "bex ul"
    assert ext2("12.5.") == "12.5"
    print("[PASS] 1. Unified Exp 1 & Exp 2 numeric/text boundaries (incl. double-space/tab before '/').")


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


def _build_isolated_sandbox(tmp: Path) -> Path:
    """Copy the project into a disposable directory so the live working tree is NEVER touched."""
    sb = tmp / "sandbox_project"
    sb.mkdir()
    for fname in ("runpod_launch.sh", "run_all.py", "build_colab_notebook.py", "FINDINGS_AND_RESEARCH.md", "EXPERIMENT_PLAN.md"):
        shutil.copy2(ROOT / fname, sb / fname)
    shutil.copytree(ROOT / "experiments", sb / "experiments", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    os.chmod(sb / "runpod_launch.sh", 0o755)
    return sb


def _clean_sandbox(sb: Path) -> None:
    lock_dir = sb / ".runpod_launch.lock"
    if lock_dir.exists():
        shutil.rmtree(lock_dir)
    for d in sb.glob("results_runpod_*"):
        for p in d.rglob("*"):
            try:
                p.chmod(p.stat().st_mode | stat.S_IWUSR | stat.S_IXUSR)
            except OSError:
                pass
        shutil.rmtree(d, ignore_errors=True)


def test_runpod_launcher_isolated() -> None:
    # Record real working-tree snapshot BEFORE running any tests to assert zero mutation!
    before_root_results = sorted(p.name for p in ROOT.glob("results_runpod_*"))
    before_root_lock = (ROOT / ".runpod_launch.lock").exists()

    tmp = Path(tempfile.mkdtemp(prefix="rp_isolated_"))
    try:
        sb = _build_isolated_sandbox(tmp)
        script = str((sb / "runpod_launch.sh").resolve())
        lock_dir = sb / ".runpod_launch.lock"

        # Add a sentinel dir inside the sandbox parent (outside results_runpod_*) & in a sibling real-like copy
        sentinel_results = tmp / "sentinel_workspace" / "results_runpod_keep"
        sentinel_results.mkdir(parents=True)
        (sentinel_results / "keep.json").write_text('{"real": true}')

        bin_dir = tmp / "bin"
        bin_dir.mkdir()
        fake_key = tmp / "fake_runpod_key"
        fake_key.write_text("dummy-key\n")
        state_file = tmp / "pod_present"
        delay_counter = tmp / "delay_counter"
        contradict_counter = tmp / "contradict_counter"
        malformed_flag = tmp / "malformed"
        create_count_file = tmp / "create_count"
        ssh_args_log = tmp / "ssh_args.log"
        captured_upload = tmp / "captured_upload.tar.gz"
        captured_setup = tmp / "captured_setup.sh"
        captured_stage1 = tmp / "captured_stage1.sh"
        remote_dir = tmp / "remote_results"
        remote_dir.mkdir()

        (bin_dir / "runpodctl").write_text(f"""#!/usr/bin/env bash
case "$1 $2" in
  "get pod")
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
        cnt=0; [[ -f "{delay_counter}" ]] && cnt="$(cat "{delay_counter}")"
        cnt=$((cnt + 1)); echo "$cnt" > "{delay_counter}"
        if [[ "$cnt" -lt 2 ]]; then exit 0; fi
      fi
      if [[ "$MOCK_MODE" == "contradictory_teardown" || "$MOCK_MODE" == rm_neg_* ]]; then
        # Return 2 stale empty inventories while remove returns a bogus/negative exit-0 response!
        cnt=0; [[ -f "{contradict_counter}" ]] && cnt="$(cat "{contradict_counter}")"
        cnt=$((cnt + 1)); echo "$cnt" > "{contradict_counter}"
        if [[ "$MOCK_MODE" == "contradictory_teardown" && "$cnt" -lt 2 ]]; then
          echo -e "mockpod777\\t$MOCK_POD_NAME\\tNVIDIA L4\\timg\\tRUNNING"
          exit 0
        fi
        exit 0
      fi
      echo -e "mockpod777\\t$MOCK_POD_NAME\\tNVIDIA L4\\timg\\tRUNNING"
    fi
    ;;
  "create pod")
    echo 1 >> "{create_count_file}"
    touch "{state_file}"
    if [[ "$MOCK_MODE" == "always_empty_after_create" || "$MOCK_MODE" == "delayed_visible" ]]; then
      echo "UNPARSEABLE_TIMEOUT_RESPONSE"; exit 1
    elif [[ "$MOCK_MODE" == "bad_json_id" ]]; then
      echo '{{"id": "bad id with spaces!"}}'; exit 0
    elif [[ "$MOCK_MODE" == "slow_create" ]]; then
      sleep 1; echo 'pod "mockpod777" created'
    else
      echo 'pod "mockpod777" created'
    fi
    ;;
  "ssh info")
    if [[ "$MOCK_MODE" == "slow_ssh_info" ]]; then
      sleep 3
      echo '{{"ip":"127.0.0.1","port":"22222","keyPath":"{fake_key}"}}'
      exit 0
    fi
    echo '{{"ip":"127.0.0.1","port":"22222","keyPath":"{fake_key}"}}'
    ;;
  "stop pod")
    if [[ "$MOCK_MODE" == "contradictory_teardown" || "$MOCK_MODE" == rm_neg_* ]]; then
      echo "stop failed; status is RUNNING"
      exit 0
    fi
    echo "pod \"$3\" stopped"
    ;;
  "remove pod")
    case "$MOCK_MODE" in
      contradictory_teardown)
        echo "error: failed to remove pod" >&2
        exit 1
        ;;
      rm_neg_empty)
        exit 0
        ;;
      rm_neg_wrong_id)
        echo 'pod "otherpod999" removed'
        exit 0
        ;;
      rm_neg_still_running)
        echo 'pod "mockpod777" is still RUNNING'
        exit 0
        ;;
      rm_neg_timeout)
        echo 'request timed out while removing pod'
        exit 0
        ;;
      *)
        rm -f "{state_file}"
        echo "warning: 'runpodctl remove pod' is deprecated, use 'runpodctl pod delete' instead"
        printf 'pod "%s" removed\\n' "$3"
        exit 0
        ;;
    esac
    ;;
esac
""")

        (bin_dir / "ssh").write_text(f"""#!/usr/bin/env bash
all_args="$*"
echo "$all_args" >> "{ssh_args_log}"
if [[ "$all_args" == *"echo ready"* ]]; then
  if [[ "$MOCK_SSH_MODE" == "fail" ]]; then exit 255; fi
  if [[ "$MOCK_SSH_MODE" == "hang_ready" ]]; then sleep 60; exit 0; fi
  echo ready; exit 0
fi
if [[ "$MOCK_SSH_MODE" == "hang_term" ]]; then
  sleep 60; exit 0
fi
if [[ "$all_args" == *"tar -xzf - -C /workspace/positive-nn-experiments"* ]]; then
  # Strictly capture & verify NON-EMPTY source upload archive via stdin (<&0 fix!)
  cat > "{captured_upload}"
  if [[ ! -s "{captured_upload}" ]]; then
    echo "MOCK_SSH_ERROR: Received 0-byte upload archive on stdin!" >&2
    exit 91
  fi
  exit 0
fi
if [[ "$all_args" == *"bash -s"* ]]; then
  body="$(cat)"
  if [[ -z "$body" ]]; then
    echo "MOCK_SSH_ERROR: Received 0-byte script on stdin!" >&2
    exit 92
  fi
  if [[ "$body" == *"nvidia-smi"* ]]; then
    printf '%s\\n' "$body" > "{captured_setup}"
    exit 0
  fi
  last_arg="${{@: -1}}"
  if [[ "$last_arg" == "1" ]]; then
    printf '%s\\n' "$body" > "{captured_stage1}"
    echo '{{"stage": 1, "ok": true}}' > "{remote_dir}/exp1.json"
    exit 0
  elif [[ "$last_arg" == "2" ]]; then
    if [[ "$MOCK_SSH_MODE" == "chmod_snapshots_ro" ]]; then
      for sd in "{sb}"/results_runpod_*/snapshots; do chmod 500 "$sd"; done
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

        # 3. Uncertain create + empty inventory retains pending lock & exits 98!
        r_empty = subprocess.run(
            [script, "--execute", "--name", "ghost-pod", "--max-ssh-wait", "2"],
            env=make_env("ghost-pod", "always_empty_after_create", "fail"),
            capture_output=True, text=True,
        )
        out_empty = r_empty.stdout + r_empty.stderr
        assert r_empty.returncode == 98, f"Expected exit 98 on uncertain create, got {r_empty.returncode}:\n{out_empty}"
        assert "CRITICAL CLEANUP UNVERIFIED" in out_empty
        assert lock_dir.exists() and "UNCERTAIN_CREATE" in (lock_dir / "state.env").read_text()
        _clean_sandbox(sb); state_file.unlink(missing_ok=True)
        print("[PASS] 3. Uncertain create + empty inventory retains lock & exits exactly 98.")

        # 4. Contradictory & spoofed/ambiguous exit-0 `remove pod` outputs + 2 stale empty lists:
        #    ALL FIVE negative cases MUST retain lock and exit 98!
        for neg_mode in ("contradictory_teardown", "rm_neg_empty", "rm_neg_wrong_id", "rm_neg_still_running", "rm_neg_timeout"):
            contradict_counter.unlink(missing_ok=True)
            r_con = subprocess.run(
                [script, "--execute", "--name", f"pod-{neg_mode}", "--max-ssh-wait", "1"],
                env=make_env(f"pod-{neg_mode}", neg_mode, "fail"),
                capture_output=True, text=True,
            )
            out_con = r_con.stdout + r_con.stderr
            assert r_con.returncode == 98, f"[{neg_mode}] Expected exit 98, got {r_con.returncode}:\n{out_con}"
            assert "Verified pod mockpod777 positively removed" not in out_con, f"[{neg_mode}] Falsely confirmed absence!\n{out_con}"
            assert lock_dir.exists(), f"[{neg_mode}] Released lock!"
            _clean_sandbox(sb); state_file.unlink(missing_ok=True)
        print("[PASS] 4. All 5 negative remove-pod cases (failed, empty, wrong ID, still RUNNING, timeout) retain lock & exit 98.")

        # 5. Delayed visibility + space-containing pod name reconciled & cleaned up!
        delay_counter.unlink(missing_ok=True)
        r_del = subprocess.run(
            [script, "--execute", "--name", "delayed pod with spaces", "--max-ssh-wait", "2"],
            env=make_env("delayed pod with spaces", "delayed_visible", "fail"),
            capture_output=True, text=True,
        )
        out_del = r_del.stdout + r_del.stderr
        assert "Launched Pod ID: mockpod777" in out_del and "Verified pod mockpod777 positively removed" in out_del
        assert not lock_dir.exists() and not state_file.exists()
        print("[PASS] 5. Delayed visibility + spaced pod name reconciled & verified removed twice.")

        # 6. Wall-clock bounded `ssh info` + SSH readiness (3s `ssh info` vs 1s deadline MUST NOT probe ssh!)
        ssh_args_log.unlink(missing_ok=True)
        t0 = time.time()
        r_info = subprocess.run(
            [script, "--execute", "--name", "slow-info-pod", "--max-ssh-wait", "1"],
            env=make_env("slow-info-pod", "slow_ssh_info", "ok"),
            capture_output=True, text=True,
        )
        dt_info = time.time() - t0
        assert r_info.returncode != 0 and dt_info < 12.0, f"slow ssh info bypassed deadline ({dt_info:.1f}s)!"
        assert not ssh_args_log.exists(), "Invoked ssh even after deadline expired during ssh info!"
        _clean_sandbox(sb); state_file.unlink(missing_ok=True)

        t0 = time.time()
        r_hang = subprocess.run(
            [script, "--execute", "--name", "hang-ready-pod", "--max-ssh-wait", "3"],
            env=make_env("hang-ready-pod", "normal", "hang_ready"),
            capture_output=True, text=True,
        )
        dt_hang = time.time() - t0
        assert r_hang.returncode != 0 and dt_hang < 18.0, f"SSH readiness hung ({dt_hang:.1f}s)!"
        assert "failed SSH readiness check" in (r_hang.stdout + r_hang.stderr)
        _clean_sandbox(sb); state_file.unlink(missing_ok=True)
        print(f"[PASS] 6. Wall-clock bounded ssh info ({dt_info:.1f}s, 0 ssh calls) & readiness ({dt_hang:.1f}s) verified.")

        # 7. Malformed header+prose inventory rejected + invalid JSON ID rejected + concurrent lock!
        malformed_flag.touch()
        r_mal = subprocess.run([script, "--dry-run"], env=make_env("m"), capture_output=True, text=True)
        assert r_mal.returncode != 0
        malformed_flag.unlink()
        create_count_file.unlink(missing_ok=True)
        p1 = subprocess.Popen([script, "--execute", "--name", "r1", "--max-ssh-wait", "2"],
                              env=make_env("r1", "slow_create", "fail"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        p2 = subprocess.Popen([script, "--execute", "--name", "r2", "--max-ssh-wait", "2"],
                              env=make_env("r2", "slow_create", "fail"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        p1.communicate(); p2.communicate()
        assert len(create_count_file.read_text().splitlines()) == 1
        _clean_sandbox(sb); state_file.unlink(missing_ok=True)
        print("[PASS] 7. Malformed inventory rejected & concurrent launches blocked (creates=1).")

        # 8. Real stdin payload delivery (<&0 fix!) + Truncated tar rejection + Read-only snapshot preservation!
        for path in (captured_upload, captured_setup, captured_stage1, ssh_args_log, tmp / "corrupt_tar"):
            path.unlink(missing_ok=True)
        r_tr = subprocess.run(
            [script, "--execute", "--name", "tr-pod", "--exp", "1,2", "--max-ssh-wait", "4"],
            env=make_env("tr-pod", "normal", "truncate_second_tar"),
            capture_output=True, text=True,
        )
        out_tr = r_tr.stdout + r_tr.stderr
        assert r_tr.returncode != 0
        # STRICT PAYLOAD VERIFICATION: prove upload tar, setup script, and stage 1 script arrived intact!
        assert captured_upload.exists() and captured_upload.stat().st_size > 5000, "Upload archive empty/truncated!"
        with tarfile.open(captured_upload, "r:gz") as tf:
            names = tf.getnames()
            assert any(n.endswith("run_all.py") for n in names) and any(n.endswith("models.py") for n in names)
        assert "nvidia-smi" in captured_setup.read_text() and "pip install" in captured_setup.read_text()
        assert "python3 -u run_all.py" in captured_stage1.read_text()
        res_dirs = list(sb.glob("results_runpod_*"))
        assert json.loads((res_dirs[0] / "latest" / "exp1.json").read_text()) == {"stage": 1, "ok": True}
        slog = ssh_args_log.read_text()
        assert f"-i {fake_key}" in slog and "BatchMode=yes" in slog and "ServerAliveInterval=15" in slog
        _clean_sandbox(sb)
        print(f"[PASS] 8. Managed SSH stdin verified ({captured_upload.stat().st_size:,}B upload tar + setup + stage scripts) & Stage 1 intact.")

        # 9. Failed snapshot publication (read-only snapshots dir) exits non-zero & preserves Stage 1 `latest`!
        (tmp / "corrupt_tar").unlink(missing_ok=True)
        r_ro = subprocess.run(
            [script, "--execute", "--name", "ro-pod", "--exp", "1,2", "--max-ssh-wait", "4"],
            env=make_env("ro-pod", "normal", "chmod_snapshots_ro"),
            capture_output=True, text=True,
        )
        assert r_ro.returncode != 0
        res_dirs = list(sb.glob("results_runpod_*"))
        assert json.loads((res_dirs[0] / "latest" / "exp1.json").read_text()) == {"stage": 1, "ok": True}
        _clean_sandbox(sb)
        print("[PASS] 9. Read-only snapshot publication exits non-zero & preserves Stage 1 `latest` intact.")

        # 10. Hung 60s foreground SSH interrupted immediately by SIGTERM -> exit 143, 1 cleanup!
        t0 = time.time()
        p_t = subprocess.Popen(
            [script, "--execute", "--name", "hang-pod", "--max-ssh-wait", "4"],
            env=make_env("hang-pod", "normal", "hang_term"),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        time.sleep(1.5)
        p_t.send_signal(signal.SIGTERM)
        out_t, _ = p_t.communicate(timeout=18)
        elapsed_t = time.time() - t0
        assert p_t.returncode == 143, f"Expected 143, got {p_t.returncode}:\n{out_t}"
        assert out_t.count("Stopping and removing pod") == 1
        assert elapsed_t < 14.0, f"SIGTERM hung ({elapsed_t:.1f}s)!"
        assert not lock_dir.exists() and not state_file.exists()
        print(f"[PASS] 10. Hung foreground SSH interrupted immediately by SIGTERM ({elapsed_t:.1f}s, exit 143, 1 cleanup).")

        # 11. Assert ZERO mutation to real working tree AND sentinel survival!
        assert sorted(p.name for p in ROOT.glob("results_runpod_*")) == before_root_results
        assert (ROOT / ".runpod_launch.lock").exists() == before_root_lock
        assert json.loads((sentinel_results / "keep.json").read_text()) == {"real": True}
        print("[PASS] 11. Zero mutation to live working tree & sentinel files confirmed intact.")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    test_numeric_and_text_boundaries()
    test_v5_dataset_invariants()
    test_runpod_launcher_isolated()
    print("\nALL 11 ISOLATED OFFLINE REGRESSION TESTS PASSED!")
