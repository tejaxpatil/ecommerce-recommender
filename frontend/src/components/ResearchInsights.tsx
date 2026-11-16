
import { useEffect, useState } from "react";
import {
  Activity,
  Database,
  Users,
  Package,
  Award,
  AlertCircle,
  LoaderCircle,
} from "lucide-react";

import { getEvaluation, type EvaluationResult } from "../services/api";
import "./ResearchInsights.css";

const datasetStats = [
  { label: "Training users", value: "91,562", icon: Users },
  { label: "Products", value: "22,976", icon: Package },
  { label: "Training interactions", value: "736,827", icon: Activity },
  { label: "Matrix sparsity", value: "99.965%", icon: Database },
];

type Split = "valid" | "test";

export default function ResearchInsights() {
  const [split, setSplit] = useState<Split>("test");
  const [results, setResults] = useState<EvaluationResult[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;

    const loadResults = async () => {
      try {
        setLoading(true);
        setError("");

        const response = await getEvaluation(split);

        if (active) {
          setResults(response.results);
        }
      } catch {
        if (active) {
          setError("Unable to load research results. Check the API connection.");
          setResults([]);
        }
      } finally {
        if (active) setLoading(false);
      }
    };

    loadResults();

    return () => {
      active = false;
    };
  }, [split]);

  const bestPrecision = results.reduce<EvaluationResult | null>(
    (best, current) =>
      !best || current.precision_at_10 > best.precision_at_10
        ? current
        : best,
    null
  );

  const bestNdcg = results.reduce<EvaluationResult | null>(
    (best, current) =>
      !best || current.ndcg_at_10 > best.ndcg_at_10
        ? current
        : best,
    null
  );

  const metricRows = [
    { key: "precision_at_10", label: "Precision@10", description: "Relevant recommendations among the top 10" },
    { key: "recall_at_10", label: "Recall@10", description: "Relevant products successfully retrieved" },
    { key: "f1_at_10", label: "F1@10", description: "Harmonic mean of precision and recall" },
    { key: "ndcg_at_10", label: "NDCG@10", description: "Ranking quality with position-based discounts" },
  ] as const;

  return (
    <section className="research-section">
      <div className="research-heading">
        <div>
          <span className="eyebrow">
            <Activity size={14} /> EXPERIMENTAL FINDINGS
          </span>
          <h2>Research Insights</h2>
          <p>
            Dataset characteristics and measured recommendation performance.
          </p>
        </div>

        <label className="research-selector">
          Evaluation dataset
          <select
            value={split}
            onChange={(event) => setSplit(event.target.value as Split)}
          >
            <option value="test">Test set</option>
            <option value="valid">Validation set</option>
          </select>
        </label>
      </div>

      <div className="research-stats">
        {datasetStats.map((stat) => {
          const Icon = stat.icon;

          return (
            <article className="research-stat" key={stat.label}>
              <span className="research-stat-icon">
                <Icon size={18} />
              </span>
              <strong>{stat.value}</strong>
              <span>{stat.label}</span>
            </article>
          );
        })}
      </div>

      {loading ? (
        <div className="research-message">
          <LoaderCircle className="research-spin" size={22} />
          Loading experimental results...
        </div>
      ) : error ? (
        <div className="research-error">
          <AlertCircle size={18} />
          {error}
        </div>
      ) : (
        <>
          <div className="research-highlights">
            <article className="research-highlight">
              <span><Award size={17} /> Best Precision@10</span>
              <strong>{bestPrecision?.method ?? "—"}</strong>
              <small>
                {bestPrecision
                  ? bestPrecision.precision_at_10.toFixed(4)
                  : "No result"}
              </small>
            </article>

            <article className="research-highlight">
              <span><Award size={17} /> Best NDCG@10</span>
              <strong>{bestNdcg?.method ?? "—"}</strong>
              <small>
                {bestNdcg ? bestNdcg.ndcg_at_10.toFixed(4) : "No result"}
              </small>
            </article>
          </div>

          <article className="research-results-card">
            <div className="research-card-heading">
              <div>
                <h3>Algorithm Performance</h3>
                <p>
                  {split === "test" ? "Held-out test results" : "Validation results"}
                </p>
              </div>
              <span>{split.toUpperCase()} RESULTS</span>
            </div>

            <div className="research-table-wrap">
              <table className="research-table">
                <thead>
                  <tr>
                    <th>Metric</th>
                    {results.map((result) => (
                      <th key={result.method}>{result.method}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {metricRows.map((metric) => (
                    <tr key={metric.key}>
                      <td>
                        <strong>{metric.label}</strong>
                        <small>{metric.description}</small>
                      </td>
                      {results.map((result) => (
                        <td key={result.method}>
                          {result[metric.key].toFixed(4)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </article>

          <article className="research-interpretation">
            <h3>Experimental Interpretation</h3>
            <p>
              {bestPrecision && bestNdcg
                ? `${bestPrecision.method} achieved the highest Precision@10 and ${bestNdcg.method} achieved the highest NDCG@10 on the ${split === "test" ? "test" : "validation"} set.`
                : "Experimental results are not available."}
            </p>
            <p>
              The evaluation uses warm-start interactions only: users and
              products must both be present in the training data. Products
              rated 4 or 5 are treated as relevant. Therefore, these results
              measure ranking performance on eligible known users and items,
              not cold-start recommendation performance.
            </p>
          </article>
        </>
      )}
    </section>
  );
}
