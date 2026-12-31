import { LABELS, describe } from "./fields.js";

// The ruler and every reason share one scale, so each bar shows exactly where
// the borrower gained or lost points on the way to the final score.
export default function ScoreRuler({ scale, result }) {
  const at = (score) => ((score - scale.min) / (scale.max - scale.min)) * 100;
  const bands = [...scale.bands].reverse();

  let running = result.typical_score;
  const steps = result.reasons
    .filter((r) => Math.round(r.points) !== 0)
    .map((r) => {
      const start = running;
      running += r.points;
      return { ...r, start, end: running };
    });
  const unchanged = result.reasons.filter((r) => Math.round(r.points) === 0);

  return (
    <section className="reasons">
      <h2>Why this score</h2>
      <p className="quiet">
        A typical borrower in the data scores {Math.round(result.typical_score)}. Each bar shows how
        this borrower moves away from that.
      </p>

      <div className="line ruler-line">
        <span />
        <div className="ruler" aria-hidden="true">
          {bands.map((b, i) => {
            const end = bands[i + 1]?.from ?? scale.max;
            return (
              <span key={b.key} className={`segment ${b.key}`} style={{ width: `${at(end) - at(b.from)}%` }}>
                <i>{b.from}</i>
              </span>
            );
          })}
          <b className="pin" style={{ left: `${at(result.score)}%` }} />
        </div>
        <span />
      </div>

      <ol className="steps">
        {steps.map((s) => (
          <li className="line" key={s.feature}>
            <span>
              {LABELS[s.feature]}
              <small>{describe(s.feature, result.borrower[s.feature])}</small>
            </span>
            <span className="track" aria-hidden="true">
              <i
                className={s.points > 0 ? "gain" : "loss"}
                style={{
                  left: `${at(Math.min(s.start, s.end))}%`,
                  width: `${Math.abs(at(s.end) - at(s.start))}%`,
                }}
              />
            </span>
            <span className={`points ${s.points > 0 ? "gain-text" : "loss-text"}`}>
              {s.points > 0 ? "+" : "−"}
              {Math.abs(Math.round(s.points))}
            </span>
          </li>
        ))}
      </ol>
      {unchanged.length > 0 && (
        <p className="quiet">No effect here: {unchanged.map((r) => LABELS[r.feature].toLowerCase()).join(", ")}.</p>
      )}
    </section>
  );
}
