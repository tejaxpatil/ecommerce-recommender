import ResearchInsights from "./components/ResearchInsights";
import ModelComparison from "./components/ModelComparison";
import EvaluationDashboard from "./components/EvaluationDashboard";
import { useState } from "react";
import {
  Search,
  Sparkles,
  SlidersHorizontal,
  Users,
  Package,
  Activity,
  AlertCircle,
  LoaderCircle,
} from "lucide-react";

import Header from "./components/Header";
import RecommendationGrid from "./components/RecommendationGrid";

import {
  getRecommendations,
  type RecommendationResponse,
} from "./services/api";

import "./App.css";

function App() {
  const [userId, setUserId] = useState(
    "AE2252DKW4XJIZP5QPFMQVJBVRTA"
  );

  const [method, setMethod] = useState("cosine");
  const [count, setCount] = useState(10);

  const [data, setData] = useState<RecommendationResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleRecommend = async () => {
    if (!userId.trim()) {
      setError("Please enter a valid dataset user ID.");
      return;
    }

    try {
      setLoading(true);
      setError("");

      const result = await getRecommendations(
        userId.trim(),
        method,
        count
      );

      setData(result);
    } catch (err: unknown) {
      setData(null);

      const message =
        typeof err === "object" &&
        err !== null &&
        "response" in err
          ? String(
              (err as { response?: { data?: { detail?: string } } })
                .response?.data?.detail ?? "Unable to fetch recommendations."
            )
          : "Unable to connect to the recommendation API.";

      setError(message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app-shell">
      <Header />

      <main className="dashboard">
        <section className="welcome-section">
          <div>
            <span className="eyebrow">
              <Sparkles size={15} /> INTELLIGENT RECOMMENDATIONS
            </span>

            <h2>
              Discover what
              <br />
              <span>users might love.</span>
            </h2>

            <p>
              Explore personalized product recommendations powered by
              item-based collaborative filtering.
            </p>
          </div>

          <div className="welcome-decoration">
            <div className="decoration-circle">
              <Sparkles size={52} />
            </div>
          </div>
        </section>

        <section className="control-panel">
          <div className="section-heading">
            <div>
              <h3>Recommendation Explorer</h3>
              <p>Configure your recommendation experiment.</p>
            </div>
            <span className="live-label">
              <span className="status-dot" /> LIVE API
            </span>
          </div>

          <div className="form-grid">
            <label className="field">
              <span><Users size={15} /> DATASET USER ID</span>
              <input
                value={userId}
                onChange={(e) => setUserId(e.target.value)}
                placeholder="Enter Amazon user ID"
              />
            </label>

            <label className="field">
              <span><SlidersHorizontal size={15} /> ALGORITHM</span>
              <select
                value={method}
                onChange={(e) => setMethod(e.target.value)}
              >
                <option value="cosine">Cosine Similarity</option>
                <option value="adjusted_cosine">Adjusted Cosine</option>
                <option value="popularity">Popularity Based</option>
              </select>
            </label>

            <label className="field">
              <span><Package size={15} /> PRODUCTS TO RETURN</span>
              <select
                value={count}
                onChange={(e) => setCount(Number(e.target.value))}
              >
                <option value={5}>5 products</option>
                <option value={10}>10 products</option>
                <option value={20}>20 products</option>
                <option value={50}>50 products</option>
              </select>
            </label>

            <button
              className="recommend-button"
              onClick={handleRecommend}
              disabled={loading}
            >
              {loading ? (
                <LoaderCircle className="spin" size={18} />
              ) : (
                <Search size={18} />
              )}
              {loading ? "Generating..." : "Get Recommendations"}
            </button>
          </div>

          {error && (
            <div className="error-message">
              <AlertCircle size={17} />
              {error}
            </div>
          )}
        </section>

        <section className="results-section">
          <div className="results-heading">
            <div>
              <span className="eyebrow">YOUR RESULTS</span>
              <h3>Recommended Products</h3>
              <p>
                {data
                  ? `Recommendations generated for ${data.user_id}`
                  : "Your personalized product recommendations will appear here."}
              </p>
            </div>

            {data && (
              <span className="result-count">
                {data.total_recommendations} PRODUCTS
              </span>
            )}
          </div>

          {data ? (
            <>
              <div className="result-summary">
                <div>
                  <Activity size={17} />
                  <span>Method: <strong>{data.method.replace("_", " ")}</strong></span>
                </div>
                <div>
                  <Package size={17} />
                  <span><strong>{data.total_recommendations}</strong> recommendations</span>
                </div>
              </div>

              <RecommendationGrid
                recommendations={data.recommendations}
                method={data.method}
              />
            </>
          ) : (
            <div className="placeholder-state">
              <div className="placeholder-icon">
                <Sparkles size={32} />
              </div>
              <h4>Ready to discover?</h4>
              <p>
                Enter a user ID and select an algorithm to generate
                personalized recommendations.
              </p>
            </div>
          )}
        </section>
        <ModelComparison
          userId={userId}
          count={count}
        />

        <ResearchInsights />
        
        <EvaluationDashboard />

        <footer className="footer">
          <span>RecoLab · Research Prototype</span>
          <span>Powered by Item-Based Collaborative Filtering</span>
        </footer>
      </main>
    </div>
  );
}

export default App;
