"""BharatFace-1800 HTTP backend.

Two separate entrypoints:

* ``app_private`` - the local research app (all routers, private data, localhost only).
* ``app_demo``    - the public demo (synthetic data only). It must never import
  anything from ``bharatface_api.routers.private``; a test enforces this.
"""
