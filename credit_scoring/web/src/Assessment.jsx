import { useEffect, useState } from "react";
import { assess, whatIf } from "./api.js";
import { HOMES, LABELS, NUMBERS, PURPOSES, chance, numberError } from "./fields.js";
import LoanExplorer from "./LoanExplorer.jsx";
import ScoreRuler from "./ScoreRuler.jsx";

const EXAMPLE = {
  person_income: "38000",
  person_emp_length: "2",
  loan_amnt: "9000",
  person_home_ownership: "RENT",
  loan_intent: "MEDICAL",
};

export default function Assessment({ scale }) {
  const [form, setForm] = useState(EXAMPLE);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const errors = Object.fromEntries(NUMBERS.map((f) => [f.key, numberError(f, form[f.key])]));
  const valid = Object.values(errors).every((e) => e === null);
  const set = (key) => (event) => setForm({ ...form, [key]: event.target.value });

  // Wait for a short pause in typing, and drop answers to older requests.
  useEffect(() => {
    if (!valid) return;
    const request = new AbortController();
    const timer = setTimeout(async () => {
      const borrower = { ...form };
      NUMBERS.forEach((f) => (borrower[f.key] = Number(form[f.key])));
      try {
        const [score, loans] = await Promise.all([
          assess(borrower, request.signal),
          whatIf(borrower, request.signal),
        ]);
        setResult({ ...score, borrower, loans });
        setError(null);
      } catch (e) {
        if (e.name !== "AbortError") setError(e.message);
      }
    }, 250);
    return () => {
      clearTimeout(timer);
      request.abort();
    };
  }, [form, valid]);

  return (
    <div className="assess">
      <form className="borrower" onSubmit={(e) => e.preventDefault()}>
        <h1>Check a borrower</h1>
        <p className="lead">No credit history needed. The score updates as you type.</p>
        {NUMBERS.map((f) => (
          <div className="field" key={f.key}>
            <label htmlFor={f.key}>{f.label}</label>
            <div className="number">
              <input
                id={f.key}
                type="number"
                inputMode="decimal"
                min={f.min}
                max={f.max}
                step="any"
                value={form[f.key]}
                onChange={set(f.key)}
                aria-invalid={errors[f.key] !== null}
                aria-describedby={errors[f.key] ? `${f.key}-error` : undefined}
              />
              <span>{f.unit}</span>
            </div>
            {errors[f.key] && <p className="field-error" id={`${f.key}-error`}>{errors[f.key]}</p>}
          </div>
        ))}
        <Choice id="person_home_ownership" options={HOMES} form={form} set={set} />
        <Choice id="loan_intent" options={PURPOSES} form={form} set={set} />
      </form>

      <section className="result" aria-label="Result" data-stale={!valid}>
        {error && <p className="problem" role="alert">{error}</p>}
        {!valid && <p className="note">Fix the highlighted field to update this score.</p>}
        {result && (
          <>
            <div className="verdict" aria-live="polite">
              <p className="score">{result.score}</p>
              <div>
                <p className={`band-name ${result.band.key}`}>{result.band.name}</p>
                <p>{result.band.action}</p>
                <p className="quiet">
                  Estimated chance of default: {chance(result.default_probability)}
                </p>
              </div>
            </div>
            {result.unusual_values.length > 0 && (
              <p className="note">
                Few borrowers in the training data had a similar{" "}
                {result.unusual_values.map((f) => LABELS[f].toLowerCase()).join(" or ")}, so treat
                this score with extra care.
              </p>
            )}
            <ScoreRuler scale={scale} result={result} />
            <LoanExplorer scale={scale} loans={result.loans} current={result.borrower.loan_amnt} />
          </>
        )}
      </section>
    </div>
  );
}

function Choice({ id, options, form, set }) {
  return (
    <div className="field">
      <label htmlFor={id}>{LABELS[id]}</label>
      <select id={id} value={form[id]} onChange={set(id)}>
        {Object.entries(options).map(([value, name]) => (
          <option key={value} value={value}>{name}</option>
        ))}
      </select>
    </div>
  );
}
