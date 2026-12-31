import { useEffect, useState } from "react";
import { getScale } from "./api.js";
import Assessment from "./Assessment.jsx";
import Report from "./Report.jsx";

const PAGES = { assess: "Check a borrower", report: "How the model performs" };

export default function App() {
  const [page, setPage] = useState("assess");
  const [scale, setScale] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    getScale().then(setScale, (e) => setError(e.message));
  }, []);

  return (
    <>
      <header className="top">
        <div className="wrap top-row">
          <p className="brand">Alternative Credit Scoring</p>
          <nav aria-label="Pages">
            {Object.entries(PAGES).map(([key, name]) => (
              <button
                key={key}
                className="tab"
                aria-current={page === key ? "page" : undefined}
                onClick={() => setPage(key)}
              >
                {name}
              </button>
            ))}
          </nav>
        </div>
      </header>
      <main className="wrap">
        {error && <p className="problem" role="alert">{error}</p>}
        {scale && (page === "assess" ? <Assessment scale={scale} /> : <Report />)}
      </main>
      <footer className="wrap foot">
        Student project trained on a public Kaggle dataset, not on real Cambodian borrowers. Do not
        use it for real lending decisions.
      </footer>
    </>
  );
}
