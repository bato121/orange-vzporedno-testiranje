"""Namestitev vzporednega testiranja modelov v Orange (vsa jedra).

Uporaba (zaženi z Pythonom iz mape Orange):
    python namesti.py              namesti spremembe
    python namesti.py --odstrani   vrne originalne datoteke
    python namesti.py --preveri    samo preveri, ali je nameščeno

Program ne kopira celih datotek, ampak spremembe vnese v datoteke tvoje
namestitve, zato deluje z različnimi jeziki in različicami Orangea (3.40, 3.41).
Originali se shranijo kot *.py.orig-vzporedno.
"""
import ast
import os
import shutil
import sys

VERSION = "vzporedno-3"
MARK = "# --- Parallel evaluation"
CURRENT = "def _register_thread_exit("  # present only in the newest version
BACKUP = ".orig-vzporedno"

HELPERS = '\n\n# --- Parallel evaluation ----------------------------------------------------\n#\n# Folds (and learners) are trained and tested in separate worker processes\n# (joblib / loky), so that resampling methods with many folds, e.g.\n# leave-one-out, use all CPU cores.\n#\n# The number of worker processes is taken from (in this order):\n#   - the `n_jobs` attribute of the validation object (e.g. `cv.n_jobs = 4`),\n#   - the environment variable ORANGE_N_JOBS,\n#   - the module-level default `N_JOBS` below.\n# `None` means all cores, negative values mean "all cores but |n_jobs| - 1"\n# (as in scikit-learn), 1 disables parallel evaluation.\n\nlog = logging.getLogger(__name__)\n\n#: Default number of worker processes (None = all CPU cores)\nN_JOBS = None\n\n#: If the estimated sequential run time (in seconds) is below this value,\n#: the evaluation is run sequentially, because starting worker processes\n#: would take longer than the evaluation itself.\nMIN_PARALLEL_TIME = 2.0\n\n#: Number of chunks per worker; more chunks give a smoother progress bar\n#: and faster cancellation, fewer chunks less overhead\nCHUNKS_PER_JOB = 8\n\n#: Maximal number of (fold, learner) pairs in a chunk; smaller chunks give\n#: smoother progress for long evaluations\nMAX_CHUNK_SIZE = 20\n\n\ndef effective_n_jobs(n_jobs=None):\n    """Return the number of worker processes to use for `n_jobs`."""\n    if n_jobs is None:\n        env = os.environ.get("ORANGE_N_JOBS", "").strip()\n        if env:\n            try:\n                n_jobs = int(env)\n            except ValueError:\n                log.warning("Invalid ORANGE_N_JOBS=%r; using all cores", env)\n        if n_jobs is None:\n            n_jobs = N_JOBS\n    n_cpus = os.cpu_count() or 1\n    if n_jobs is None or n_jobs == 0:\n        n_jobs = n_cpus\n    elif n_jobs < 0:\n        n_jobs = n_cpus + 1 + n_jobs\n    return max(1, int(n_jobs))\n\n\ndef _is_complement(train_i, test_i, n):\n    """True if `train_i` are exactly (and in the same order) the indices\n    from range(n) that are not in `test_i`."""\n    if len(train_i) + len(test_i) != n:\n        return False\n    mask = np.ones(n, dtype=bool)\n    mask[test_i] = False\n    return np.array_equal(np.asarray(train_i), np.flatnonzero(mask))\n\n\ndef _complement(test_i, n):\n    mask = np.ones(n, dtype=bool)\n    mask[test_i] = False\n    return np.flatnonzero(mask)\n\n\ndef _picklable_exception(ex):\n    try:\n        pickle.loads(pickle.dumps(ex))\n        return ex\n    except Exception:  # pylint: disable=broad-except\n        return RuntimeError(f"{type(ex).__name__}: {ex}")\n\n\ndef _mp_chunk_worker(data, preprocessor, chunk, learners, store_models,\n                     suppresses_exceptions):\n    """Train and test learners on a chunk of folds; runs in a worker.\n\n    `chunk` is a list of `(fold_i, train_i, test_i, learner_indices)`;\n    `train_i` is `None` if training data is the complement of `test_i`.\n    """\n    results = []\n    for fold_i, train_i, test_i, learner_indices in chunk:\n        if train_i is None:\n            train_i = _complement(test_i, len(data))\n        train_data = preprocessor(data[train_i])\n        test_data = data[test_i]\n        for learner_i in learner_indices:\n            res = _mp_worker(fold_i, train_data, test_data, learner_i,\n                             learners[learner_i], store_models,\n                             suppresses_exceptions)\n            if res.failed:\n                res = res._replace(failed=_picklable_exception(res.failed))\n            results.append(res)\n    return results\n\n\ndef _make_chunks(data, indices, folds, n_learners, n_chunks):\n    """Split (fold, learner) pairs for `folds` into `n_chunks` contiguous\n    chunks for `_mp_chunk_worker`."""\n    units = [(fold_i, learner_i)\n             for fold_i in folds for learner_i in range(n_learners)]\n    n = len(data)\n    complement = {}\n    chunks = []\n    for part in np.array_split(np.arange(len(units)), n_chunks):\n        if not len(part):\n            continue\n        chunk = []\n        for unit_i in part:\n            fold_i, learner_i = units[unit_i]\n            if chunk and chunk[-1][0] == fold_i:\n                chunk[-1][3].append(learner_i)\n                continue\n            train_i, test_i = indices[fold_i]\n            if fold_i not in complement:\n                complement[fold_i] = _is_complement(train_i, test_i, n)\n            chunk.append((fold_i, None if complement[fold_i] else train_i,\n                          test_i, [learner_i]))\n        chunks.append((chunk, len(part)))\n    return chunks\n\n\ndef _can_pickle(*objs):\n    try:\n        try:\n            import cloudpickle\n        except ImportError:\n            from joblib.externals import cloudpickle\n        cloudpickle.dumps(objs)\n        return True\n    except Exception as ex:  # pylint: disable=broad-except\n        log.info("Learners or preprocessor cannot be pickled (%s); "\n                 "running evaluation in a single process", ex)\n        return False\n\n\ndef _run_parts(data, indices, learners, preprocessor, store_models,\n               callback, suppresses_exceptions, n_jobs):\n    """Train and test all learners on all folds, possibly in parallel.\n\n    Returns a list of `_MpResults`. Calls `callback` with progress (0-0.99)\n    after each finished part; if the callback raises an exception (e.g.\n    the user cancelled the evaluation), the remaining work is cancelled and\n    the exception is propagated.\n    """\n    global _parallel_broken  # pylint: disable=global-statement\n    n_learners, n_folds = len(learners), len(indices)\n    n_total = n_learners * n_folds\n    parts = np.linspace(.0, .99, n_total + 1)[1:]\n    part_results = []\n\n    def run_fold_sequentially(fold_i):\n        train_i, test_i = indices[fold_i]\n        train_data, test_data = preprocessor(data[train_i]), data[test_i]\n        for learner_i, learner in enumerate(learners):\n            part_results.append(\n                _mp_worker(fold_i, train_data, test_data, learner_i, learner,\n                           store_models,\n                           suppresses_exceptions=suppresses_exceptions))\n            callback(parts[len(part_results) - 1])\n\n    if not n_total:\n        return part_results\n\n    # Run the first fold in this process; this also gives an estimate of\n    # the total time, so we don\'t start processes for quick evaluations\n    t0 = time()\n    run_fold_sequentially(0)\n    estimated = (time() - t0) * (n_folds - 1)\n\n    n_jobs_requested = n_jobs\n    n_jobs = min(effective_n_jobs(n_jobs), (n_folds - 1) * n_learners)\n    if n_jobs <= 1 or estimated < MIN_PARALLEL_TIME or _parallel_broken \\\n            or not _can_pickle(learners, preprocessor):\n        for fold_i in range(1, n_folds):\n            run_fold_sequentially(fold_i)\n        return part_results\n\n    from concurrent.futures import wait, FIRST_COMPLETED\n    from concurrent.futures.process import BrokenProcessPool\n\n    n_units = (n_folds - 1) * n_learners\n    n_chunks = min(n_units, max(n_jobs * CHUNKS_PER_JOB,\n                                -(-n_units // MAX_CHUNK_SIZE)))\n    chunks = _make_chunks(data, indices, range(1, n_folds), n_learners,\n                          n_chunks)\n    log.info("Evaluating %i folds x %i learners in %i processes",\n             n_folds, n_learners, n_jobs)\n    executor = _get_executor(effective_n_jobs(n_jobs_requested))\n    futures = [executor.submit(_mp_chunk_worker, data, preprocessor, chunk,\n                               learners, store_models, suppresses_exceptions)\n               for chunk, _ in chunks]\n    _register_thread_exit()\n    with _active_lock:\n        _active[0] += 1\n    finished = crashed = False\n    try:\n        pending = set(futures)\n        while pending:\n            if _quitting:\n                raise RuntimeError("Orange is quitting")\n            done, pending = wait(pending, timeout=0.5,\n                                 return_when=FIRST_COMPLETED)\n            if not done:\n                # no new results; give the caller a chance to cancel\n                callback(parts[len(part_results) - 1])\n                continue\n            for future in done:\n                try:\n                    chunk_results = future.result()\n                except BrokenProcessPool as ex:\n                    if _quitting:\n                        raise\n                    if id(executor) not in _killed_executors:\n                        # A worker crashed (out of memory, crash in a native\n                        # library, ...); don\'t use workers any more\n                        _parallel_broken = True\n                    # finish this evaluation in this process\n                    crashed = True\n                    log.warning("Worker processes failed (%s); continuing "\n                                "evaluation in a single process", ex)\n                    pending = ()\n                    break\n                for res in chunk_results:\n                    part_results.append(res)\n                    callback(parts[len(part_results) - 1])\n        finished = True\n    finally:\n        with _active_lock:\n            _active[0] -= 1\n            others = _active[0]\n        if not finished and not others:\n            # cancelled (or Orange is closing) while chunks are still\n            # running: stop the workers instead of letting them finish\n            # in the background, which would also keep Orange from exiting.\n            # (Futures must not be cancelled before this: loky then fails\n            # to stop the workers.)\n            _kill_executor()\n            if not _quitting:\n                warm_up(n_jobs_requested)  # have fresh workers ready\n        else:\n            # drop the chunks of this evaluation that have not started\n            for future in futures:\n                future.cancel()\n    if not crashed:\n        return part_results\n\n    # fallback after a crash: compute the (fold, learner) pairs that are missing\n    done = {(res.fold_i, res.learner_i) for res in part_results}\n    for fold_i in range(1, n_folds):\n        missing = [learner_i for learner_i in range(n_learners)\n                   if (fold_i, learner_i) not in done]\n        if not missing:\n            continue\n        if _quitting:\n            raise RuntimeError("Orange is quitting")\n        train_i, test_i = indices[fold_i]\n        train_data, test_data = preprocessor(data[train_i]), data[test_i]\n        for learner_i in missing:\n            part_results.append(\n                _mp_worker(fold_i, train_data, test_data, learner_i,\n                           learners[learner_i], store_models,\n                           suppresses_exceptions=suppresses_exceptions))\n            callback(parts[len(part_results) - 1])\n    return part_results\n\n\ndef _watch_parent(parent_pid):\n    """Exit this worker as soon as the Orange process `parent_pid` ends, so\n    that no worker processes are left running after Orange is closed (or\n    crashes or is killed)."""\n    if sys.platform == "win32":\n        import ctypes\n        kernel32 = ctypes.windll.kernel32\n        synchronize = 0x00100000\n        handle = kernel32.OpenProcess(synchronize, False, parent_pid)\n        if handle:\n            kernel32.WaitForSingleObject(handle, 0xFFFFFFFF)  # INFINITE\n    else:\n        import time as time_module\n        while os.getppid() == parent_pid:\n            time_module.sleep(1)\n    os._exit(0)\n\n\ndef _init_worker(parent_pid=None):\n    """Initialize a worker process.\n\n    When Orange runs with pythonw.exe (as the Windows shortcut does), worker\n    processes have no stdout/stderr (`sys.stderr is None`), so loky\'s\n    `faulthandler.enable()` raises and the worker dies immediately\n    (TerminatedWorkerError). Redirect missing streams to os.devnull."""\n    for name in ("stdout", "stderr"):\n        if getattr(sys, name, None) is None:\n            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))\n    # warnings from learners in workers would only flood the console\n    import warnings\n    warnings.simplefilter("ignore")\n    if parent_pid is not None:\n        import threading\n        threading.Thread(target=_watch_parent, args=(parent_pid,),\n                         daemon=True).start()\n\n\n#: Idle worker processes are stopped after this many seconds\nWORKER_TIMEOUT = 1800\n\n\ndef _warm_up_task():\n    return os.getpid()\n\n\ndef warm_up(n_jobs=None):\n    """Start worker processes in the background, so that the first\n    evaluation does not have to wait for them (on Windows, starting a\n    process and importing Orange takes several seconds). Non-blocking."""\n    import threading\n    n_jobs = effective_n_jobs(n_jobs)\n    if n_jobs <= 1 or _parallel_broken:\n        return\n\n    def run():\n        try:\n            executor = _get_executor(n_jobs)\n            for _ in range(n_jobs):\n                executor.submit(_warm_up_task)\n            _register_thread_exit()\n        except Exception:  # pylint: disable=broad-except\n            log.exception("Starting worker processes failed")\n\n    threading.Thread(target=run, daemon=True).start()\n\n\n#: Set to True after worker processes crash; further evaluations in this\n#: session then run in a single process.\n_parallel_broken = False\n\n\ndef _get_executor(n_jobs):\n    """Return a (reusable) pool of `n_jobs` worker processes.\n\n    Workers are kept alive for some time after evaluation, so that\n    consecutive evaluations do not have to start new processes. Numeric\n    libraries in workers are limited to a share of the cores to prevent\n    oversubscription."""\n    from joblib.externals.loky import get_reusable_executor\n    n_threads = str(max(1, (os.cpu_count() or 1) // n_jobs))\n    env = {var: n_threads\n           for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",\n                       "MKL_NUM_THREADS", "BLIS_NUM_THREADS",\n                       "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")}\n    global _executor  # pylint: disable=global-statement\n    _executor = get_reusable_executor(\n        max_workers=n_jobs, timeout=WORKER_TIMEOUT, env=env,\n        initializer=_init_worker, initargs=(os.getpid(),))\n    _register_shutdown()\n    return _executor\n\n\n_executor = None\n_shutdown_registered = False\n\n\n_quitting = False\n_active = [0]  # number of evaluations currently using the workers\n_active_lock = __import__("threading").Lock()\n\n\n_killed_executors = set()\n\n\ndef _kill_executor():\n    global _executor  # pylint: disable=global-statement\n    executor, _executor = _executor, None\n    if executor is not None:\n        _killed_executors.add(id(executor))\n        processes = list(getattr(executor, "_processes", {}).values())\n        try:\n            executor.shutdown(wait=False, kill_workers=True)\n        except Exception:  # pylint: disable=broad-except\n            pass\n        # loky stops the workers from its manager thread, which can fail\n        # while chunks are queued; make sure they are gone\n        for process in processes:\n            try:\n                process.kill()\n            except Exception:  # pylint: disable=broad-except\n                pass\n\n\ndef shutdown_workers():\n    """Stop the worker processes and any running evaluation (called when\n    Orange quits)."""\n    global _quitting  # pylint: disable=global-statement\n    _quitting = True\n    _kill_executor()\n\n\n_thread_exit_registered = False\n\n\ndef _register_thread_exit():\n    """Stop workers before Python waits for non-daemon threads (e.g. a\n    running evaluation) at exit. Must be called after the first task was\n    submitted: loky registers its own hook (which waits for its threads)\n    then, and hooks run in reverse order of registration."""\n    global _thread_exit_registered  # pylint: disable=global-statement\n    if _thread_exit_registered:\n        return\n    _thread_exit_registered = True\n    try:\n        import threading\n        threading._register_atexit(shutdown_workers)  # pylint: disable=protected-access\n    except Exception:  # pylint: disable=broad-except\n        pass\n\n\ndef _install_excepthook_filter():\n    """Ignore the harmless errors that loky\'s manager thread raises when\n    the workers are killed while chunks are queued (otherwise Orange could\n    show them as an error report)."""\n    import threading\n    from concurrent.futures import InvalidStateError\n    previous = threading.excepthook\n\n    def hook(args):\n        if args.thread is not None \\\n                and args.thread.name == "ExecutorManagerThread" \\\n                and isinstance(args.exc_value, (KeyError, InvalidStateError)):\n            return\n        previous(args)\n\n    threading.excepthook = hook\n\n\ndef _register_shutdown():\n    global _shutdown_registered  # pylint: disable=global-statement\n    if _shutdown_registered:\n        return\n    _shutdown_registered = True\n    _install_excepthook_filter()\n    import atexit\n    atexit.register(shutdown_workers)\n    try:\n        from AnyQt.QtCore import QCoreApplication\n        app = QCoreApplication.instance()\n        if app is not None:\n            app.aboutToQuit.connect(shutdown_workers)\n    except Exception:  # pylint: disable=broad-except\n        pass\n'
CALL = '        part_results = _run_parts(\n            data, indices, learners, preprocessor, self.store_models,\n            callback, suppresses_exceptions,\n            getattr(self, "n_jobs", None))\n        callback(1)\n'

OLD_CALL_START = "        data_splits = (\n"
OLD_CALL_END = "        callback(1)\n"

OLD_INIT = ("    def __init__(self, *, store_data=False, store_models=False):\n"
            "        self.store_data = store_data\n"
            "        self.store_models = store_models\n")
NEW_INIT = ("    def __init__(self, *, store_data=False, store_models=False, n_jobs=None):\n"
            "        self.store_data = store_data\n"
            "        self.store_models = store_models\n"
            "        self.n_jobs = n_jobs\n")
N_JOBS_ATTR = ("    #: number of worker processes (None: ORANGE_N_JOBS or all CPU cores;\n"
               "    #: 1: no parallelization); see `effective_n_jobs`\n"
               "    n_jobs = None\n")

OLD_DOMAIN = "        self._hash = None\n        self._eq_cache = {}\n"
NEW_DOMAIN = ("        self._hash = None\n"
              "        # must be the same kind of cache as in __init__; a plain dict\n"
              "        # compares keys by equality, which can recurse infinitely\n"
              "        self._eq_cache = IDWeakrefCache(_LRS10Dict())\n")

OLD_WIDGET = "        self.__executor = ThreadExecutor()\n"
NEW_WIDGET = ("        self.__executor = ThreadExecutor()\n"
              "        # start worker processes for parallel evaluation in advance\n"
              "        try:\n"
              "            Orange.evaluation.testing.warm_up()\n"
              "        except Exception:  # pylint: disable=broad-except\n"
              "            logging.getLogger(__name__).exception(\n"
              "                \"Could not start worker processes\")\n")


class PatchError(Exception):
    pass


def replace_once(text, old, new, what):
    n = text.count(old)
    if n != 1:
        raise PatchError(f"{what}: pričakovano mesto najdeno {n}-krat (namesto 1-krat)")
    return text.replace(old, new)


class OldVersion(Exception):
    pass


def patch_testing(text):
    if CURRENT in text:
        return None
    if MARK in text:
        raise OldVersion()
    text = replace_once(text, "from warnings import warn\n",
                        "import logging\nimport os\nimport pickle\nimport sys\n"
                        "from warnings import warn\n", "uvozi")
    i = text.find("\n\nclass Results:")
    if i < 0:
        raise PatchError("class Results ni najden")
    text = text[:i] + HELPERS + text[i:]
    s = text.find(OLD_CALL_START)
    e = text.find(OLD_CALL_END, s)
    if s < 0 or e < 0 or text.count(OLD_CALL_START) != 1:
        raise PatchError("zanka v Validation.__call__ ni najdena")
    text = text[:s] + CALL + text[e + len(OLD_CALL_END):]
    text = replace_once(text, OLD_INIT, NEW_INIT, "Validation.__init__")
    v = text.find("class Validation:")
    k = text.find("    score_by_folds = False\n", v)
    if v < 0 or k < 0:
        raise PatchError("Validation.score_by_folds ni najden")
    k += len("    score_by_folds = False\n")
    text = text[:k] + N_JOBS_ATTR + text[k:]
    return text


def patch_domain(text):
    if "IDWeakrefCache(_LRS10Dict())\n" in text.split("def __setstate__", 1)[-1].split("def __getstate__", 1)[0]:
        return None
    return replace_once(text, OLD_DOMAIN, NEW_DOMAIN, "Domain.__setstate__")


def patch_widget(text):
    if "warm_up()" in text:
        return None
    if "\nimport logging\n" not in text:
        text = "import logging\n" + text
    return replace_once(text, OLD_WIDGET, NEW_WIDGET, "OWTestAndScore.__init__")


FILES = [
    (os.path.join("evaluation", "testing.py"), patch_testing),
    (os.path.join("data", "domain.py"), patch_domain),
    (os.path.join("widgets", "evaluate", "owtestandscore.py"), patch_widget),
]


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        raw = f.read()
    crlf = "\r\n" in raw
    return raw.replace("\r\n", "\n"), crlf


def write(path, text, crlf):
    if crlf:
        text = text.replace("\n", "\r\n")
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def find_orange(arg=None):
    if arg:
        cands = [arg]
    else:
        cands = []
        try:
            import Orange
            cands.append(os.path.dirname(Orange.__file__))
        except Exception:  # pylint: disable=broad-except
            pass
    for c in cands:
        for p in (c, os.path.join(c, "Orange"),
                  os.path.join(c, "Lib", "site-packages", "Orange")):
            if os.path.isfile(os.path.join(p, "evaluation", "testing.py")):
                return os.path.abspath(p)
    raise SystemExit("Orange ni najden. Zaženi s Pythonom iz mape Orange ali podaj pot:\n"
                     "    python namesti.py --pot C:\\pot\\do\\Orange")


def install(odir):
    plan = []
    for rel, func in FILES:
        path = os.path.join(odir, rel)
        text, crlf = read(path)
        try:
            new = func(text)
        except OldVersion:
            if not os.path.exists(path + BACKUP):
                raise PatchError(f"{rel}: nameščena je starejša različica popravka "
                                 "brez varnostne kopije; najprej vrni original")
            text, crlf = read(path + BACKUP)
            new = func(text)
            print(f"  posodabljam starejšo različico: {rel}")
        if new is None:
            print(f"  že nameščeno: {rel}")
            continue
        ast.parse(new)
        plan.append((path, rel, new, crlf))
    check_writable([p for p, *_ in plan])
    for path, rel, new, crlf in plan:
        if not os.path.exists(path + BACKUP):
            shutil.copy2(path, path + BACKUP)
        write(path, new, crlf)
        print(f"  spremenjeno: {rel}  (original: {os.path.basename(path)}{BACKUP})")


def check_writable(paths):
    """Fail before changing anything if a file or its folder is not writable
    (e.g. Orange installed for all users in Program Files)."""
    for path in paths:
        try:
            with open(path, "a", encoding="utf-8"):
                pass
            probe = path + ".vzporedno-test"
            with open(probe, "w", encoding="utf-8"):
                pass
            os.remove(probe)
        except OSError as ex:
            raise PermissionError(f"{path}: {ex.strerror or ex}") from ex


def uninstall(odir):
    check_writable([os.path.join(odir, rel) for rel, _ in FILES
                    if os.path.exists(os.path.join(odir, rel) + BACKUP)])
    for rel, _ in FILES:
        path = os.path.join(odir, rel)
        if os.path.exists(path + BACKUP):
            shutil.copy2(path + BACKUP, path)
            os.remove(path + BACKUP)
            print(f"  obnovljeno: {rel}")
        else:
            print(f"  ni varnostne kopije (ni bilo spremenjeno): {rel}")


def check(odir):
    ok = True
    for rel, func in FILES:
        text, _ = read(os.path.join(odir, rel))
        try:
            done = func(text) is None
        except OldVersion:
            done = False
        ok &= done
        print(f"  {'nameščeno' if done else 'NI nameščeno'}: {rel}")
    return ok


def main(argv):
    pot = None
    if "--pot" in argv:
        pot = argv[argv.index("--pot") + 1]
    odir = find_orange(pot)
    print(f"Orange: {odir}")
    try:
        if "--odstrani" in argv:
            uninstall(odir)
        elif "--preveri" in argv:
            return 0 if check(odir) else 1
        else:
            install(odir)
            print("Končano. Zapri in ponovno zaženi Orange.")
    except PatchError as ex:
        print(f"NAPAKA: {ex}\nTa različica Orangea ni podprta; nič ni bilo spremenjeno.")
        return 2
    except PermissionError as ex:
        print(f"NAPAKA: ni pravic za pisanje v mapo Orange ({ex}).\n"
              "Nič ni bilo spremenjeno. Orange je verjetno nameščen za vse "
              "uporabnike (Program Files).\n"
              "Zapri Orange, nato desni klik na namesti.bat > "
              "Zaženi kot skrbnik (Run as administrator).")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
