// In-browser inference for the car price model exported by export_web_model.py.
// Mirrors the Python pipeline: CarFeatureBuilder -> TargetEncoder -> XGBoost trees -> expm1.
// XGBoost works in float32, so feature values, thresholds and the tree sum are rounded with Math.fround.

export class CarPriceModel {
  constructor(m) {
    this.m = m;
    this.known = new Set(m.known_models);
    this.catIndex = {};
    for (const [col, values] of Object.entries(m.categories)) {
      this.catIndex[col] = new Map(values.map((v, i) => [v, i]));
    }
    // Thresholds/leaf values are stored as the shortest decimal of a float32; turn them back into float32,
    // otherwise a feature equal to a threshold can be compared against a slightly different float64.
    this.trees = m.trees.map((t) => ({
      ...t,
      value: Float32Array.from(t.value),
      cats: new Map(Object.entries(t.cats).map(([node, c]) => [Number(node), new Set(c)])),
    }));
  }

  static async load(url = "model.json") {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`Could not load ${url}: HTTP ${r.status}`);
    return new CarPriceModel(await r.json());
  }

  features(car) {
    const m = this.m;
    const age = Math.max(m.reference_year - Number(car.year), 0);
    const mileage = Math.max(Number(car.mileage_km), 0);
    let brandModel = `${car.brand} ${car.model}`;
    if (!this.known.has(brandModel)) brandModel = `${car.brand} Other`;
    const row = {
      age, mileage_km: mileage, log_mileage: Math.log1p(mileage),
      mileage_per_year: mileage / (age + 1), engine_l: Number(car.engine_l),
      owners: Number(car.owners), condition_score: m.condition_scores[car.condition] ?? 2,
      brand: String(car.brand), brand_model: brandModel,
    };
    for (const c of ["fuel_type", "transmission", "body_type", "color", "region"]) row[c] = String(car[c]);
    for (const [c, table] of Object.entries(m.target_encoding)) {
      row[`${c}_te`] = table[row[c]] ?? m.target_mean;
    }
    return m.features.map((f) => {
      const index = this.catIndex[f];
      if (index) return index.has(row[f]) ? index.get(row[f]) : null; // unknown category -> missing
      return Math.fround(row[f]);
    });
  }

  predict(car) {
    const x = this.features(car);
    let margin = Math.fround(this.m.base_score);
    for (const t of this.trees) {
      let i = 0;
      while (t.left[i] !== -1) {
        const v = x[t.feature[i]];
        let goLeft;
        if (v === null || Number.isNaN(v)) goLeft = t.default_left[i] === 1;
        else if (t.cats.has(i)) goLeft = !t.cats.get(i).has(v); // categories in the set go right
        else goLeft = v < t.value[i];
        i = goLeft ? t.left[i] : t.right[i];
      }
      margin = Math.fround(margin + t.value[i]);
    }
    const price = Math.fround(Math.expm1(margin));
    const r = this.m.serving.interval_ratio;
    return {
      price_usd: Math.round(price),
      range_80: { low: Math.round(price * r.p10), high: Math.round(price * r.p90), coverage: 0.8 },
      range_50: { low: Math.round(price * r.p25), high: Math.round(price * r.p75), coverage: 0.5 },
      warnings: this.warnings(car),
      raw: price,
    };
  }

  warnings(car) {
    const s = this.m.serving;
    const out = [];
    if (!s.categories.brand.includes(car.brand)) {
      out.push(`Brand '${car.brand}' is not in the training data - the prediction may be unreliable`);
    } else if (!(s.brand_models[car.brand] || []).includes(car.model)) {
      out.push(`Model '${car.brand} ${car.model}' is not in the training data - falls back to the brand average`);
    }
    for (const c of ["fuel_type", "transmission", "body_type", "color", "region"]) {
      if (!s.categories[c].includes(car[c])) out.push(`${c}='${car[c]}' is an unknown value`);
    }
    return out;
  }
}
