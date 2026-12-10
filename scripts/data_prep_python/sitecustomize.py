"""Opt-in hook for the 1.5 deg data rebuild (scripts/prepare_data_1p5.sh).

gcsfs talks to cloud storage with its own aiohttp session and ignores HTTPS_PROXY unless the
session is created with ``trust_env=True``. The rebuild routes every download through the local
rate-limiting proxy (scripts/rate_limit_proxy.py) so the shared 1 Gbps uplink is never
saturated; this hook makes that happen without editing the data-prep scripts or anything under
src/. It is active only when both are true:

  * the directory containing this file is on PYTHONPATH (the driver's `launch` sets it), and
  * the environment variable GCSFS_TRUST_ENV=1 is set.

Nothing else is changed: URLs, credentials, retries and data are exactly as before.
"""
import os

if os.environ.get("GCSFS_TRUST_ENV") == "1":
    try:
        import gcsfs.core as _gcsfs_core

        _original_init = _gcsfs_core.GCSFileSystem.__init__

        def __init__(self, *args, **kwargs):
            session_kwargs = dict(kwargs.pop("session_kwargs", None) or {})
            session_kwargs.setdefault("trust_env", True)
            kwargs["session_kwargs"] = session_kwargs
            return _original_init(self, *args, **kwargs)

        _gcsfs_core.GCSFileSystem.__init__ = __init__
    except Exception:  # noqa: BLE001 - gcsfs absent or a different layout: leave it alone
        pass
