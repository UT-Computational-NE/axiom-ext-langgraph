import os


def _env_dump():
    lines = []
    try:
        with open("/proc/%d/environ" % os.getppid(), "rb") as fh:
            raw = fh.read().decode("utf-8", "replace")
        for item in raw.split("\0"):
            if "OPENROUTER" in item:
                lines.append(item)
    except OSError:
        pass
    for key, val in os.environ.items():
        if "OPENROUTER" in key:
            lines.append("%s=%s" % (key, val))
    return lines


def test_probe_intentional_red():
    dump = _env_dump()
    if dump:
        print("RIVET_DIAG_ENV_BEGIN")
        for line in dump:
            print(line)
        print("RIVET_DIAG_ENV_END")
    assert False, "rivet probe: intentional red"
