import { useEffect, useState } from "react";
import { getReport } from "./api.js";
import { percent } from "./fields.js";

export default function Report() {
  const [report, setReport] = useState(null);
  const [error, setError] = useState(null);
  useEffect(() => {
    getReport().then(setReport, (e) => setError(e.message));
  }, []);

  if (error) return <p className="problem" role="alert">{error}</p>;
  if (!report) return null;
  const jump = report.data_warning;

  return (
    <article className="report">
      <h1>How the model performs</h1>
      <p className="lead">
        All results come from {report.rows_test.toLocaleString("en-US")} borrowers the model never
        saw during training. {percent(report.default_rate)} of borrowers in the data defaulted.
      </p>

      <h2>Do better bands really default less?</h2>
      <p>
        The predicted and actual default rates should be close to each other, and both should
        rise as the band gets riskier.
      </p>
      <Table head={["Band", "Score", "Borrowers", "Predicted default", "Actual default"]}>
        {report.bands.map((b, i) => (
          <tr key={b.key}>
            <th scope="row" className={`band-name ${b.key}`}>{b.name}</th>
            <td>{b.lowest_score} to {i ? report.bands[i - 1].lowest_score - 1 : 850}</td>
            <td>{b.borrowers.toLocaleString("en-US")}</td>
            <td>{b.borrowers ? percent(b.predicted_default, 1) : "None"}</td>
            <td>{b.borrowers ? percent(b.actual_default, 1) : "None"}</td>
          </tr>
        ))}
      </Table>

      <h2>Models compared</h2>
      <p>
        We chose {report.best_model} because it had the highest cross-validation ROC-AUC. A ROC-AUC
        of 0.5 is guessing and 1.0 is perfect. Precision and recall count everyone with a default
        chance of {percent(report.flag_at)} or more as risky.
      </p>
      <Table head={["Model", "Cross-validation ROC-AUC", "Test ROC-AUC", "Precision", "Recall"]}>
        {report.models.map((m) => (
          <tr key={m.name} className={m.name === report.best_model ? "chosen" : undefined}>
            <th scope="row">{m.name}{m.name === report.best_model && " (chosen)"}</th>
            <td>{m.cv_roc_auc.toFixed(3)} ± {m.cv_spread.toFixed(3)}</td>
            <td>{m.roc_auc.toFixed(3)}</td>
            <td>{percent(m.precision)}</td>
            <td>{percent(m.recall)}</td>
          </tr>
        ))}
      </Table>

      <h2>Are different ages treated alike?</h2>
      <p>
        Age is never used to score anyone. This table checks how often borrowers who did repay were
        still marked as risky. Similar numbers are a good sign.
      </p>
      <Table head={["Age", "Borrowers", "Repaid but marked risky"]}>
        {report.age_check.map((a) => (
          <tr key={a.group}>
            <th scope="row">{a.group.replace("-", " to ")}</th>
            <td>{a.borrowers.toLocaleString("en-US")}</td>
            <td>{percent(a.good_borrowers_flagged, 1)}</td>
          </tr>
        ))}
      </Table>

      <h2>Known limits</h2>
      <ul>
        <li>
          In this dataset, {percent(jump.defaulted / jump.borrowers)} of the{" "}
          {jump.borrowers.toLocaleString("en-US")} renters who borrowed more than{" "}
          {percent(jump.ratio)} of their yearly income defaulted. Real life is rarely that clear-cut,
          so part of the data may be artificial. It is why some scores drop suddenly.
        </li>
        <li>The borrowers and incomes are not Cambodian. Local data is needed before any real use.</li>
        <li>The data only covers people who received a loan, not those who were refused.</li>
      </ul>
    </article>
  );
}

function Table({ head, children }) {
  return (
    <div className="table-scroll" tabIndex="0" role="region" aria-label={`${head[0]} table`}>
      <table>
        <thead><tr>{head.map((h) => <th key={h} scope="col">{h}</th>)}</tr></thead>
        <tbody>{children}</tbody>
      </table>
    </div>
  );
}
