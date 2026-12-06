"""Launch the built PulseWatcher workspace on a single HTTP port."""

import os

import uvicorn

from pulsewatcher.api import app

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "7860")),
                access_log=False, limit_concurrency=24, timeout_keep_alive=5)
