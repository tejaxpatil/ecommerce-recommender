
import { useEffect, useState } from "react";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
} from "recharts";

import {
  Activity,
  BarChart3,
  Clock,
  Target,
  RefreshCw,
  AlertCircle,
} from "lucide-react";

import {
  getEvaluation,
  type EvaluationResponse,
  type EvaluationResult,
} from "../services/api";

import "./EvaluationDashboard.css";

const metricDefinitions = [
  {
    key: "precision_at_10",
    title: "Precision@10",
    description: "Accuracy of the top 10 recommendations",
  },
  {
    key: "recall_at_10",
    title: "Recall@10",
    description: "Relevant products successfully retrieved",
  },
  {
    key: "f1_at_10",
    title: "F1@10",
    description: "Balance between precision and recall",
  },
  {
    key: "ndcg_at_10",
    title: "NDCG@10",
    description: "Ranking quality of recommendations",
  },
] as const;

type MetricKey = (typeof metricDefinitions)[number]["key"];

function formatMethod(method: string) {
  if (method === "Cosine") return "Cosine";
  if (method === "Adjusted Cosine") return "Adjusted Cosine";
  return method;
}

export default function EvaluationDashboard() {
  const [split, setSplit] = useState<"valid" | "test">("test");
  const [data, setData] = useState<EvaluationResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const loadEvaluation = async () => {
    try {
      setLoading(true);
      setError("");

      const result = await getEvaluation(split);
      setData(result);
    } catch {
      setData(null);
      setError("Unable to load evaluation results. Check that the API is running.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadEvaluation();
  }, [split]);

  const getBestMethod = (key: MetricKey, results: EvaluationResult[]) => {
    return [...results].sort((a, b) => b[key] - a[key])[0];
  };

  if (loading) {
    return (
      <section className="analytics-panel">
        <div className="analytics-loading">
          <RefreshCw className="analytics-spin" size={24} />
          <p>Loading evaluation results...</p>
        </div>
      </section>
    );
  }

  if (error || !data) {
    return (
      <section className="analytics-panel">
        <div className="analytics-error">
          <AlertCircle size={25} />
          <p>{error || "No evaluation data available."}</p>
          <button onClick={loadEvaluation}>Retry</button>
        </div>
      </section>
    );
  }

  const results = data.results;
  const bestNdcg = getBestMethod("ndcg_at_10", results);
  const bestPrecision = getBestMethod("precision_at_10", results);

  const getChartData = (key: MetricKey) =>
    results.map((result) => ({
      method: formatMethod(result.method),
      score: result[key],
    }));

  return (
    <section className="analytics-section">
      <div className="analytics-heading">
        <div>
          <span className="eyebrow">
            <BarChart3 size={15} /> MODEL PERFORMANCE
          </span>
          <h2>Evaluation Analytics</h2>
          <p>
            Compare recommendation algorithms using our experimental
            evaluation metrics.
          </p>
        </div>

        <div className="split-selector">
          <label htmlFor="evaluation-split">Evaluation dataset</label>
          <select
            id="evaluation-split"
            value={split}
            onChange={(e) =>
              setSplit(e.target.value as "valid" | "test")
            }
          >
            <option value="test">Test Set</option>
            <option value="valid">Validation Set</option>
          </select>
        </div>
      </div>

      <div className="analytics-summary">
        <div className="summary-card">
          <div className="summary-icon">
            <Target size={20} />
          </div>
          <span>Best Precision@10</span>
          <strong>{bestPrecision.precision_at_10.toFixed(4)}</strong>
          <small>{bestPrecision.method}</small>
        </div>

        <div className="summary-card">
          <div className="summary-icon">
            <Activity size={20} />
          </div>
          <span>Best NDCG@10</span>
          <strong>{bestNdcg.ndcg_at_10.toFixed(4)}</strong>
          <small>{bestNdcg.method}</small>
        </div>

        <div className="summary-card">
          <div className="summary-icon">
            <Clock size={20} />
          </div>
          <span>Evaluation methods</span>
          <strong>{results.length}</strong>
          <small>Algorithms compared</small>
        </div>
      </div>

      <div className="metric-grid">
        {metricDefinitions.map((metric) => (
          <article className="metric-card" key={metric.key}>
            <div className="metric-card-heading">
              <div>
                <h3>{metric.title}</h3>
                <p>{metric.description}</p>
              </div>
            </div>

            <ResponsiveContainer width="100%" height={245}>
              <BarChart
                data={getChartData(metric.key)}
                margin={{ top: 20, right: 10, left: 0, bottom: 10 }}
              >
                <CartesianGrid
                  strokeDasharray="3 3"
                  vertical={false}
                  stroke="#e9ebf2"
                />

                <XAxis
                  dataKey="method"
                  tick={{ fontSize: 10, fill: "#777f92" }}
                  axisLine={false}
                  tickLine={false}
                />

                <YAxis
                  domain={[0, "auto"]}
                  tick={{ fontSize: 10, fill: "#777f92" }}
                  axisLine={false}
                  tickLine={false}
                  width={48}
                  tickFormatter={(value: number) =>
                    value.toFixed(4)
                  }
                />

                <Tooltip
                  formatter={(value) => [
                    Number(value).toFixed(4),
                    metric.title,
                  ]}
                  contentStyle={{
                    borderRadius: 10,
                    border: "1px solid #e9ebf2",
                    fontSize: 12,
                  }}
                />

                <Bar
                  dataKey="score"
                  fill="#6868e8"
                  radius={[6, 6, 0, 0]}
                  maxBarSize={52}
                />
              </BarChart>
            </ResponsiveContainer>
          </article>
        ))}
      </div>

      <div className="analytics-table-card">
        <div className="analytics-table-heading">
          <h3>Detailed Performance Comparison</h3>
          <span>{split.toUpperCase()} RESULTS</span>
        </div>

        <div className="table-scroll">
          <table className="analytics-table">
            <thead>
              <tr>
                <th>Algorithm</th>
                <th>Precision@10</th>
                <th>Recall@10</th>
                <th>F1@10</th>
                <th>NDCG@10</th>
                <th>Catalog Coverage</th>
              </tr>
            </thead>

            <tbody>
              {results.map((result) => (
                <tr key={result.method}>
                  <td>{result.method}</td>
                  <td>{result.precision_at_10.toFixed(4)}</td>
                  <td>{result.recall_at_10.toFixed(4)}</td>
                  <td>{result.f1_at_10.toFixed(4)}</td>
                  <td>{result.ndcg_at_10.toFixed(4)}</td>
                  <td>
                    {(result.catalog_coverage * 100).toFixed(2)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <p className="analytics-note">
        Metrics are calculated from the saved evaluation results.
        Select Validation or Test to switch between experimental splits.
      </p>
    </section>
  );
}
