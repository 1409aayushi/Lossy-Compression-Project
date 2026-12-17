#!/usr/bin/env python3
"""Compute the figure of merit (FoM) of a lossy-compression submission.

Usage:  python fom.py SUBMISSION_DIR [REFERENCE_WAV]

SUBMISSION_DIR must contain exactly the files `compressed` and `decompress.py`
(a report PDF, if present, is ignored).  The decoder is run in a fresh scratch
directory containing only those two files, so it cannot read the reference.

FoM (lower is better):
    FoM = L/n - lam * log2(P / max(D, D_floor)),   lam = 1/12
where
    L = size of `compressed` + size of the compiled decompress.pyc (bytes),
    n = number of frames (sampling instants),
    D = (1/n) sum_t ||x_t - y_t||^2, the time-averaged squared 2-norm of the
        error between source and reconstructed frames (L and R as a vector),
    P = (1/n) sum_t ||x_t||^2, the power of the source per frame,
    D_floor = P * 1e-6 (SNR capped at 60 dB),
with samples scaled to [-1, 1) by dividing by 32768.  Halving the distortion is
worth 1/12 byte per frame.  Outputting silence gives FoM ~0.

The CPU-time and memory limits use Linux features; run this on ecelinux
(or another Linux machine).
"""
import ast, os, py_compile, resource, shutil, subprocess, sys, tempfile, time, wave
import numpy as np

CPU_LIMIT = 600           # seconds of user CPU time
MEM_LIMIT = 4 * 2**30     # bytes of address space
ALLOWED = {'struct', 'wave', 'numpy', 'scipy', 'decimal'}
SNR_CAP_DB = 60.0
LAM = 1 / 12              # bytes per frame per halving of D


def read_wav(path):
    with wave.open(path, 'rb') as f:
        p = f.getparams()
        data = f.readframes(p.nframes)
    if p.sampwidth != 2:
        raise ValueError(f'{path}: sample width {p.sampwidth}, expected 2')
    x = np.frombuffer(data, '<i2').astype(np.float64) / 32768
    return p, x.reshape(-1, p.nchannels)          # one row per frame


def check_source(src):
    """Best-effort static check of imports and dynamic-code escapes."""
    problems = []
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods = [node.module or '']
            if node.level:
                problems.append('relative import')
        else:
            mods = []
        for m in mods:
            if m.split('.')[0] not in ALLOWED:
                problems.append(f'import of {m}')
        if isinstance(node, ast.Name) and node.id in {'exec', 'eval', 'compile', '__import__'}:
            problems.append(f'use of {node.id}')
        if isinstance(node, ast.Attribute) and node.attr in {'system', 'popen', 'spawn', 'fork', 'import_module'}:
            problems.append(f'use of .{node.attr}')
    return sorted(set(problems))


def limit_child():
    # CPU and memory limits for the decoder; some systems (e.g., macOS) refuse
    # an address-space limit, in which case only the CPU limit is enforced
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_LIMIT + 5, CPU_LIMIT + 10))
    try:
        resource.setrlimit(resource.RLIMIT_AS, (MEM_LIMIT, MEM_LIMIT))
    except (ValueError, OSError):
        pass


def main():
    sub = os.path.abspath(sys.argv[1])
    ref = os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else 'sun.wav')
    ok = True
    files = set(os.listdir(sub)) - {'__pycache__'}
    files = {f for f in files if not f.lower().endswith('.pdf')}
    if files != {'compressed', 'decompress.py'}:
        print(f'WARNING: submission files are {sorted(files)}; expected compressed, decompress.py')
    for f in ('compressed', 'decompress.py'):
        if not os.path.isfile(os.path.join(sub, f)):
            sys.exit(f'FAIL: missing {f}')

    with tempfile.TemporaryDirectory(prefix='fom_') as work:
        for f in ('compressed', 'decompress.py'):
            shutil.copy(os.path.join(sub, f), work)
        src = open(os.path.join(work, 'decompress.py')).read()
        problems = check_source(src)
        if problems:
            ok = False
            print('RULE CHECK FAILED:', '; '.join(problems))

        # compiled size, exactly as the assignment specifies (run inside work dir)
        subprocess.run([sys.executable, '-c',
                        "import py_compile; py_compile.compile('decompress.py', doraise=True)"],
                       cwd=work, check=True)
        pyc = [f for f in os.listdir(os.path.join(work, '__pycache__')) if f.startswith('decompress')][0]
        size_pyc = os.path.getsize(os.path.join(work, '__pycache__', pyc))
        shutil.rmtree(os.path.join(work, '__pycache__'))
        size_data = os.path.getsize(os.path.join(work, 'compressed'))

        # run the decoder: one thread for BLAS/FFT libraries, CPU and memory limits
        env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                   MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        t0 = time.time()
        r = subprocess.run([sys.executable, 'decompress.py'], cwd=work, env=env,
                           preexec_fn=limit_child, capture_output=True, text=True,
                           timeout=4 * CPU_LIMIT)
        wall = time.time() - t0
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu_user = after.ru_utime - before.ru_utime
        # peak memory in GiB (ru_maxrss is in KiB on Linux, bytes on macOS)
        maxrss = after.ru_maxrss / (2**30 if sys.platform == 'darwin' else 2**20)
        if r.returncode != 0:
            print(f'FAIL: decoder exited with code {r.returncode}\n{r.stderr[-2000:]}')
            sys.exit(1)
        if cpu_user > CPU_LIMIT:
            ok = False
            print(f'FAIL: user CPU time {cpu_user:.1f} s exceeds {CPU_LIMIT} s')

        out = os.path.join(work, 'out.wav')
        if not os.path.isfile(out):
            sys.exit('FAIL: decoder did not create out.wav')
        pr, x = read_wav(ref)
        po, y = read_wav(out)
        for field in ('nchannels', 'sampwidth', 'framerate', 'nframes'):
            if getattr(pr, field) != getattr(po, field):
                sys.exit(f'FAIL: out.wav {field} = {getattr(po, field)}, expected {getattr(pr, field)}')

    n = x.shape[0]                                  # frames
    P = np.sum(x ** 2) / n                          # power per frame
    D = np.sum((x - y) ** 2) / n                    # distortion per frame
    snr = 10 * np.log10(P / D) if D > 0 else np.inf
    L = size_data + size_pyc
    fom = L / n - LAM * np.log2(P / max(D, P * 10 ** (-SNR_CAP_DB / 10)))

    print(f'frames n        {n:12,d}')
    print(f'compressed      {size_data:12,d} bytes')
    print(f'decompress.pyc  {size_pyc:12,d} bytes')
    print(f'total L         {L:12,d} bytes   ({L / n:.4f} bytes/frame)')
    print(f'D               {D:12.4e}   (P = {P:.5e}, SNR {snr:.2f} dB)')
    print(f'user CPU        {cpu_user:12.1f} s     (wall {wall:.1f} s, peak RSS {maxrss:.2f} GiB)')
    print(f'FoM             {fom:12.4f}   {"" if ok else "(rule violations above)"}')


if __name__ == '__main__':
    main()
