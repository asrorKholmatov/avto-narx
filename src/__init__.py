# MUHIM: xgboost torch'dan OLDIN import qilinishi kerak. Aks holda macOS (Intel) da ikkala kutubxona
# turli OpenMP (libomp) versiyalarini yuklab, jarayon segfault bilan yiqiladi.
# `src` dan har qanday import (jumladan joblib model yuklash) shu faylni birinchi ishga tushiradi.
import xgboost  # noqa: F401
