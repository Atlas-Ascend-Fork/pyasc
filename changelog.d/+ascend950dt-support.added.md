Add official Ascend 950DT support for the 26 SoC IDs included in CANN 9.3.0.
`config.set_platform(Backend.NPU)` now recognizes these platforms, while the
compiler and launcher select their C310 architecture and on-chip memory limits.
