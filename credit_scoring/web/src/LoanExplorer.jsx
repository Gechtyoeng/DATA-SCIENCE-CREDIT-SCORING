import { useEffect, useState } from "react";
import { chance, usd } from "./fields.js";

const W = 640;
const H = 190;
const PAD = { left: 48, right: 12, top: 14, bottom: 28 };

export default function LoanExplorer({ scale, loans, current }) {
  const nearest = (amount) =>
    loans.reduce((best, p, i) => (Math.abs(p.loan_amnt - amount) < Math.abs(loans[best].loan_amnt - amount) ? i : best), 0);
  const [index, setIndex] = useState(() => nearest(current));
  useEffect(() => setIndex(nearest(current)), [loans, current]);

  const picked = loans[index];
  const first = loans[0].loan_amnt;
  const last = loans.at(-1).loan_amnt;
  const x = (amount) => PAD.left + ((amount - first) / (last - first)) * (W - PAD.left - PAD.right);
  const y = (score) =>
    PAD.top + ((scale.max - score) / (scale.max - scale.min)) * (H - PAD.top - PAD.bottom);
  const path = loans.map((p, i) => (i ? `H${x(p.loan_amnt)}V${y(p.score)}` : `M${x(p.loan_amnt)},${y(p.score)}`)).join("");

  const drop = loans.find((p, i) => i > 0 && loans[i - 1].score - p.score >= 100);

  return (
    <section className="explorer">
      <h2>Try a different loan amount</h2>
      <p>
        At <strong>{usd(picked.loan_amnt)}</strong> the score is <strong>{picked.score}</strong>{" "}
        <span className={`band-name ${picked.band.key}`}>{picked.band.name}</span>{" "}
        <span className="quiet">(chance of default: {chance(picked.default_probability)})</span>
      </p>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Score for each loan amount. Use the slider below to read the values.">
        {[300, 550, 600, 650, 850].map((s) => (
          <g key={s}>
            <line x1={PAD.left} x2={W - PAD.right} y1={y(s)} y2={y(s)} className="grid" />
            {s !== 600 && s !== 550 && <text x={PAD.left - 8} y={y(s) + 4} textAnchor="end">{s}</text>}
          </g>
        ))}
        {[5000, 15000, 25000, 35000].map((a) => (
          <text key={a} x={x(a)} y={H - 6} textAnchor={a === last ? "end" : "middle"}>{usd(a)}</text>
        ))}
        <path d={path} className="curve" />
        <line x1={x(picked.loan_amnt)} x2={x(picked.loan_amnt)} y1={PAD.top} y2={H - PAD.bottom} className="cursor" />
        <circle cx={x(picked.loan_amnt)} cy={y(picked.score)} r="6" className="dot" />
      </svg>
      <input
        type="range"
        min="0"
        max={loans.length - 1}
        value={index}
        onChange={(e) => setIndex(Number(e.target.value))}
        aria-label="Loan amount to try"
        aria-valuetext={`${usd(picked.loan_amnt)}, score ${picked.score}`}
      />
      {drop && (
        <p className="quiet drop-note">
          The sharp drop near {usd(drop.loan_amnt)} comes from an unusual pattern in the training
          data. See the known limits under "How the model performs".
        </p>
      )}
    </section>
  );
}
