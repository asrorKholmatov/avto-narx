# IMPORTANT: xgboost must be imported BEFORE torch. Otherwise, on (Intel) macOS the two libraries
# load different OpenMP runtimes (libomp) and the process crashes with a segfault.
# Any import from `src` (including loading the joblib model) runs this file first.
import xgboost  # noqa: F401
