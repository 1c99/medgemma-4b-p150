"""MedGemma-4B-it on one Tenstorrent Blackhole p150: TTNN backend, fp32 CPU reference, HTTP server."""

__version__ = "0.2.0"
PACKAGE_REPO = "1c99/medgemma-4b-p150"  # the Hub repo of this package; every other file imports it

from tt_medgemma.api import MedGemma, MedGemmaOutput  # noqa: E402

__all__ = ["MedGemma", "MedGemmaOutput", "PACKAGE_REPO", "__version__"]
