import os
import tempfile


def _best_temp_dir():
    """Return the drive/path with the most free space for temp files."""
    import shutil

    candidates = [tempfile.gettempdir(), 'G:\\\\', 'D:\\\\', 'E:\\\\']
    best, best_free = tempfile.gettempdir(), 0

    for d in candidates:
        try:
            if os.path.exists(d):
                free = shutil.disk_usage(d).free
                if free > best_free:
                    best_free, best = free, d
        except Exception:
            pass

    return best

