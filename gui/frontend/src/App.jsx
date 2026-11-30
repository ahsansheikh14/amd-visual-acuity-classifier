import React, { useEffect, useMemo, useState } from "react";

const API_URL = "http://localhost:8000";
const CLASS_ORDER = ["0-35", "36-52", "53-69", "ge70"];
const CLASS_MEANINGS = {
  "0-35": "Severe vision loss",
  "36-52": "Moderate-severe",
  "53-69": "Moderate",
  ge70: "Good vision, near driving standard",
};
const DEFAULTS = {
  Neurosensory: 6248843.6,
  RPE: 543324.0,
  IRF: 94.8,
  SRF: 488.8,
  SHRM: 2900.0,
  Drusenoid_PED: 24730.8,
  Serous_PED: 0.0,
  Fibrovascular_PED: 56538.4,
  DaysSinceBaseline: 465,
  Eye: "Left",
  IsFirstTreatedEye: "Yes",
  Gender: "Female",
  grouped_ethnicity: "White",
  grouped_age: "ge80",
};
const FIELD_SECTIONS = [
  {
    title: "Patient information",
    fields: [
      "Eye",
      "IsFirstTreatedEye",
      "Gender",
      "grouped_ethnicity",
      "grouped_age",
      "DaysSinceBaseline",
    ],
  },
  {
    title: "OCT retinal biomarkers",
    description: "Enter the raw voxel counts from the retinal scan.",
    fields: [
      "Neurosensory",
      "RPE",
      "IRF",
      "SRF",
      "SHRM",
      "Drusenoid_PED",
      "Serous_PED",
      "Fibrovascular_PED",
    ],
  },
];
const FIELD_LABELS = {
  Eye: "Eye",
  IsFirstTreatedEye: "First treated eye",
  Gender: "Gender",
  grouped_ethnicity: "Ethnicity",
  grouped_age: "Age group",
  DaysSinceBaseline: "Days since baseline",
  Neurosensory: "Neurosensory",
  RPE: "RPE",
  IRF: "IRF",
  SRF: "SRF",
  SHRM: "SHRM",
  Drusenoid_PED: "Drusenoid PED",
  Serous_PED: "Serous PED",
  Fibrovascular_PED: "Fibrovascular PED",
};
const OCT_TOOLTIPS = {
  Neurosensory: "Neurosensory retinal tissue volume, in voxels.",
  RPE: "Retinal pigment epithelium volume, in voxels.",
  IRF: "Intraretinal fluid volume, in voxels.",
  SRF: "Subretinal fluid volume, in voxels.",
  SHRM: "Subretinal hyperreflective material volume, in voxels.",
  Drusenoid_PED: "Drusenoid pigment epithelium detachment (PED), in voxels.",
  Serous_PED: "Serous pigment epithelium detachment (PED), in voxels.",
  Fibrovascular_PED: "Fibrovascular pigment epithelium detachment (PED), in voxels.",
};
const CATEGORY_OPTIONS = {
  Eye: ["Left", "Right"],
  IsFirstTreatedEye: ["Yes", "No"],
  Gender: ["Female", "Male"],
  grouped_ethnicity: ["White", "Asian", "Black", "Other or unknown"],
  grouped_age: ["50-59", "60-69", "70-79", "ge80"],
};
const FALLBACK_COLUMNS = Object.entries(DEFAULTS).map(([name, value]) => ({
  name,
  default: value,
  type: CATEGORY_OPTIONS[name] ? "category" : name === "DaysSinceBaseline" ? "int" : "float",
  options: CATEGORY_OPTIONS[name],
  minimum: name === "DaysSinceBaseline" ? -1465 : typeof value === "number" ? 0 : undefined,
  maximum: name === "DaysSinceBaseline" ? 3416 : undefined,
  description: OCT_TOOLTIPS[name],
}));
const EXAMPLES = [
  {
    name: "Healthy-looking scan",
    values: {
      IRF: 0,
      SRF: 0,
      SHRM: 0,
      Drusenoid_PED: 5000,
      Serous_PED: 0,
      Fibrovascular_PED: 8000,
    },
  },
  {
    name: "Active disease",
    values: {
      IRF: 450000,
      SRF: 280000,
      SHRM: 620000,
      Drusenoid_PED: 120000,
      Serous_PED: 95000,
      Fibrovascular_PED: 920000,
    },
  },
  {
    name: "Stable follow-up",
    values: {
      DaysSinceBaseline: 1100,
      IRF: 1200,
      SRF: 2600,
      SHRM: 9000,
      Fibrovascular_PED: 70000,
    },
  },
];

function initialValues(columns) {
  return Object.fromEntries(
    columns.map((column) => [column.name, String(column.default ?? DEFAULTS[column.name])]),
  );
}

function formatFieldError(field, value, metadata) {
  if (value.trim() === "") return "This field is required.";
  if (metadata.type === "category") return "";

  const number = Number(value);
  if (!Number.isFinite(number)) return "Enter a valid number.";
  if (metadata.type === "int" && !Number.isInteger(number)) return "Enter a whole number.";
  if (metadata.minimum !== undefined && number < metadata.minimum) {
    return `Enter a value of at least ${metadata.minimum}.`;
  }
  if (metadata.maximum !== undefined && number > metadata.maximum) {
    return `Enter a value no greater than ${metadata.maximum}.`;
  }
  return "";
}

function App() {
  const [columns, setColumns] = useState(FALLBACK_COLUMNS);
  const [values, setValues] = useState(() => initialValues(FALLBACK_COLUMNS));
  const [errors, setErrors] = useState({});
  const [result, setResult] = useState(null);
  const [apiError, setApiError] = useState("");
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    fetch(`${API_URL}/schema`)
      .then(async (response) => {
        if (!response.ok) throw new Error("The prediction service could not be reached.");
        return response.json();
      })
      .then((schema) => {
        setColumns(schema.columns);
        setValues(initialValues(schema.columns));
        setApiError("");
      })
      .catch(() => {
        setApiError("The prediction service is not running. Start the FastAPI backend and try again.");
      });
  }, []);

  const columnByName = useMemo(
    () => Object.fromEntries(columns.map((column) => [column.name, column])),
    [columns],
  );

  function updateField(name, value) {
    setValues((current) => ({ ...current, [name]: value }));
    setErrors((current) => ({ ...current, [name]: "" }));
    setResult(null);
    setApiError("");
  }

  function applyExample(example) {
    setValues((current) => ({ ...current, ...Object.fromEntries(
      Object.entries(example.values).map(([name, value]) => [name, String(value)]),
    ) }));
    setErrors({});
    setResult(null);
    setApiError("");
  }

  function resetForm() {
    setValues(initialValues(columns));
    setErrors({});
    setResult(null);
    setApiError("");
  }

  async function submitForm(event) {
    event.preventDefault();
    const nextErrors = {};
    for (const [name, value] of Object.entries(values)) {
      const metadata = columnByName[name] ?? { type: typeof DEFAULTS[name] === "number" ? "float" : "category" };
      nextErrors[name] = formatFieldError(name, value, metadata);
    }
    setErrors(nextErrors);
    if (Object.values(nextErrors).some(Boolean)) return;

    const payload = {};
    for (const [name, value] of Object.entries(values)) {
      const metadata = columnByName[name];
      payload[name] = metadata?.type === "category"
        ? value
        : metadata?.type === "int"
          ? Number.parseInt(value, 10)
          : Number(value);
    }

    setLoading(true);
    setApiError("");
    setResult(null);
    try {
      const response = await fetch(`${API_URL}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const body = await response.json();
      if (!response.ok) {
        const detail = Array.isArray(body.detail)
          ? body.detail.map((item) => `${item.loc.at(-1)}: ${item.msg}`).join(" ")
          : body.detail;
        throw new Error(detail || "The prediction could not be completed.");
      }
      setResult(body);
    } catch (error) {
      setApiError(error.message === "Failed to fetch"
        ? "The prediction service is not running. Start the FastAPI backend and try again."
        : error.message);
    } finally {
      setLoading(false);
    }
  }

  function renderField(name) {
    const field = columnByName[name] ?? {
      name,
      type: typeof DEFAULTS[name] === "number" ? "float" : "category",
      options: [],
    };
    const description = field.description ?? OCT_TOOLTIPS[name] ?? "";
    const error = errors[name];
    const controlId = `field-${name}`;
    return (
      <label className="field" htmlFor={controlId} key={name}>
        <span className="field-label">
          {FIELD_LABELS[name]}
          {description && <span className="info-tip" title={description} aria-label={description}>i</span>}
        </span>
        {field.type === "category" ? (
          <select
            id={controlId}
            value={values[name] ?? ""}
            onChange={(event) => updateField(name, event.target.value)}
            aria-invalid={Boolean(error)}
          >
            {(field.options ?? []).map((option) => (
              <option key={option} value={option}>{option}</option>
            ))}
          </select>
        ) : (
          <input
            id={controlId}
            type="number"
            step={field.type === "int" ? "1" : "any"}
            min={field.minimum}
            max={field.maximum}
            value={values[name] ?? ""}
            onChange={(event) => updateField(name, event.target.value)}
            aria-invalid={Boolean(error)}
            required
          />
        )}
        {error && <span className="field-error">{error}</span>}
      </label>
    );
  }

  return (
    <main className="page-shell">
      <header className="hero">
        <div className="brand-mark" aria-hidden="true">A</div>
        <div>
          <p className="eyebrow">RETINAL HEALTH · DECISION SUPPORT</p>
          <h1>AMD Visual Acuity Predictor</h1>
          <p className="intro">
            Explore an estimated visual acuity group from patient information and OCT retinal biomarkers.
          </p>
        </div>
      </header>

      <div className="content-grid">
        <form className="prediction-form" onSubmit={submitForm} noValidate>
          {FIELD_SECTIONS.map((section, index) => (
            <section className="form-section" key={section.title}>
              <div className="section-heading">
                <span className="section-number">0{index + 1}</span>
                <div>
                  <h2>{section.title}</h2>
                  {section.description && <p>{section.description}</p>}
                </div>
              </div>
              <div className={`field-grid ${index === 0 ? "patient-grid" : "biomarker-grid"}`}>
                {section.fields.map(renderField)}
              </div>
            </section>
          ))}

          <section className="examples-section" aria-label="Example patients">
            <p className="examples-title">Try an example patient</p>
            <div className="example-buttons">
              {EXAMPLES.map((example) => (
                <button
                  className="example-button"
                  key={example.name}
                  type="button"
                  onClick={() => applyExample(example)}
                >
                  {example.name}
                </button>
              ))}
            </div>
          </section>

          <div className="form-actions">
            <button className="button button-primary" type="submit" disabled={loading}>
              {loading ? "Predicting…" : "Predict"}
              {!loading && <span aria-hidden="true">→</span>}
            </button>
            <button className="button button-secondary" type="button" onClick={resetForm}>
              Reset to defaults
            </button>
          </div>
        </form>

        <aside className="result-column" aria-live="polite">
          <section className={`result-card ${result ? "has-result" : ""}`}>
            <div className="result-heading">
              <span className="result-icon" aria-hidden="true">↗</span>
              <div>
                <p className="eyebrow">YOUR ESTIMATE</p>
                <h2>Visual acuity group</h2>
              </div>
            </div>
            {result ? (
              <>
                {result.dummy_model && (
                  <p className="placeholder-banner">Using placeholder model</p>
                )}
                <p className="prediction-value">{result.prediction}</p>
                <p className="prediction-meaning">{CLASS_MEANINGS[result.prediction]}</p>
                <div className="probability-divider" />
                <h3>Probability by group</h3>
                <div className="probability-list">
                  {CLASS_ORDER.map((label) => {
                    const probability = result.probabilities[label] ?? 0;
                    return (
                      <div className="probability-row" key={label}>
                        <div className="probability-label">
                          <span>{label}</span>
                          <span>{Math.round(probability * 100)}%</span>
                        </div>
                        <div
                          className="probability-track"
                          role="progressbar"
                          aria-label={`${label} probability`}
                          aria-valuemin="0"
                          aria-valuemax="100"
                          aria-valuenow={Math.round(probability * 100)}
                        >
                          <span style={{ width: `${Math.min(100, Math.max(0, probability * 100))}%` }} />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </>
            ) : (
              <div className="empty-result">
                <div className="chart-placeholder" aria-hidden="true">
                  <span /><span /><span /><span />
                </div>
                <p>Your prediction and class probabilities will appear here.</p>
              </div>
            )}
          </section>
          {apiError && <p className="api-error" role="alert">{apiError}</p>}
          <p className="disclaimer">
            This estimate is for demonstration and research purposes only; it is not a clinical diagnosis.
          </p>
        </aside>
      </div>
      <footer>AMD · VISUAL ACUITY ESTIMATION</footer>
    </main>
  );
}

export default App;
